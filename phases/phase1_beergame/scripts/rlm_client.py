"""
RLM (Recursive Language Model) client adapter for the MIT Beer Game.

Wraps the `rlms` package to provide the same chat_completion() interface
as other LLM clients (OpenAI, Anthropic, Bedrock, etc.).

RLM lets the LLM write and execute Python code during inference,
enabling recursive decomposition and programmatic analysis of decisions.

Bedrock support: Use backend="openai" with proxy_url pointing to a LiteLLM
proxy that routes to Bedrock. Or use backend="anthropic" directly.
"""

import asyncio
import json
import logging
import re
import threading
import time
from typing import Optional

from rlm import RLM, BudgetExceededError, TimeoutExceededError

logger = logging.getLogger(__name__)


class RLMClient:
    """
    Adapter that routes LLM calls through RLM's REPL-based recursive reasoning.

    Supports two modes:
    1. Direct backend (anthropic, openai, gemini) -- uses API key from env
    2. Proxy backend (openai with base_url) -- routes through LiteLLM to Bedrock
    """

    def __init__(
        self,
        backend: str = "openai",
        model_name: str = "gpt-4o",
        max_depth: int = 1,
        max_iterations: int = 30,
        max_budget: float = 5.0,
        proxy_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.backend = backend
        self.model_name = model_name
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.max_budget = max_budget
        self.proxy_url = proxy_url
        self.api_key = api_key

        # Serialize RLM calls — each call spawns a REPL environment
        # and concurrent environments can conflict or exhaust resources
        self._lock = threading.Lock()

        # Accounting (compatible with other clients)
        self.total_calls = 0
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0

        # Build backend_kwargs
        self.backend_kwargs = {"model_name": model_name}

        if proxy_url:
            self.backend_kwargs["base_url"] = proxy_url
            self.backend_kwargs["api_key"] = api_key or "sk-litellm"
        elif api_key:
            self.backend_kwargs["api_key"] = api_key

        logger.info(
            f"RLMClient initialized: backend={backend}, model={model_name}, "
            f"max_depth={max_depth}, max_iterations={max_iterations}, "
            f"max_budget=${max_budget}"
        )

    # Custom system prompt appended to RLM's REPL instructions.
    # Guides the model to always return structured JSON via submit().
    # NOTE: Curly braces MUST be doubled ({{ }}) because RLM's internals
    # call .format() on the system prompt string.
    _CUSTOM_SYSTEM_PROMPT = (
        "\n\nADDITIONAL RULES FOR THIS TASK:\n"
        "- Your task is to make a DECISION, not summarize or analyze the context.\n"
        "- Your final answer MUST be a valid JSON object with an 'order_quantity' integer key.\n"
        "- Use submit() to return your answer as a JSON string with double-quoted keys.\n"
        '- Example code:\n'
        '  import json\n'
        '  answer = {{"order_quantity": 10, "rationale": "stable demand", "confidence": 0.8}}\n'
        '  submit(json.dumps(answer))\n'
        "- Do NOT use FINAL_VAR. Do NOT return plain text. Do NOT return Python dicts as strings.\n"
        "- If you write analysis code, always end by calling submit(json.dumps(your_dict)).\n"
    )

    def _create_rlm(self) -> RLM:
        """Create a fresh RLM instance for a single call."""
        return RLM(
            backend=self.backend,
            backend_kwargs=dict(self.backend_kwargs),
            max_depth=self.max_depth,
            max_iterations=self.max_iterations,
            max_budget=self.max_budget,
            max_timeout=60.0,
            verbose=False,
            custom_system_prompt=self._CUSTOM_SYSTEM_PROMPT if self.max_depth > 0 else None,
        )

    @staticmethod
    def _clean_response(response: str) -> str:
        """Strip REPL artifacts and extract valid JSON from RLM response.

        RLM's REPL can return various formats:
        - Clean JSON: {"order_quantity": 10, ...}
        - Code-block wrapped: ```json {...} ```
        - FINAL_VAR wrapper: FINAL_VAR("...") or FINAL_VAR(\n\"\"\"...\"\"\")
        - Python dict syntax: {'key': 'value'} (single quotes)
        - Mixed text with embedded JSON
        """
        if not response:
            return response

        stripped = response.strip()

        # If response is already clean JSON, return as-is
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                json.loads(stripped)
                return stripped
            except json.JSONDecodeError:
                pass

        # Handle FINAL_VAR(...) wrapper from RLM REPL
        final_var_match = re.search(
            r'FINAL_VAR\s*\(\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')?\s*\)',
            response, re.DOTALL
        )
        if final_var_match:
            candidate = final_var_match.group(1).strip()
            if candidate.startswith("{"):
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    pass

        # Try to extract JSON from markdown code blocks
        code_block_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
        matches = re.findall(code_block_pattern, response, re.DOTALL)
        for match in reversed(matches):
            candidate = match.strip()
            if candidate.startswith("{"):
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue

        # Try to find any JSON object in the response
        # Use a greedy pattern that matches nested braces
        brace_depth = 0
        json_start = None
        for i, ch in enumerate(response):
            if ch == '{':
                if brace_depth == 0:
                    json_start = i
                brace_depth += 1
            elif ch == '}':
                brace_depth -= 1
                if brace_depth == 0 and json_start is not None:
                    candidate = response[json_start:i+1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        json_start = None

        # Try fixing Python dict syntax (single quotes → double quotes)
        # Use ast.literal_eval for robust parsing of Python dicts
        if "'" in response and "{" in response:
            import ast
            # Find the largest dict-like substring
            brace_depth2 = 0
            dict_start = None
            for i2, ch2 in enumerate(response):
                if ch2 == '{':
                    if brace_depth2 == 0:
                        dict_start = i2
                    brace_depth2 += 1
                elif ch2 == '}':
                    brace_depth2 -= 1
                    if brace_depth2 == 0 and dict_start is not None:
                        candidate = response[dict_start:i2+1]
                        try:
                            parsed = ast.literal_eval(candidate)
                            if isinstance(parsed, dict):
                                return json.dumps(parsed)
                        except (ValueError, SyntaxError):
                            pass
                        dict_start = None

        return response

    async def chat_completion(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0,
        agent_role: str = "",
        decision_type: str = "",
        **kwargs,
    ) -> str:
        """
        RLM-wrapped completion matching the interface of other clients.

        Combines system_prompt and user_prompt into a single RLM prompt,
        runs the REPL loop, and returns the final response string.
        """
        combined_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"USER REQUEST:\n{user_prompt}\n\n"
            f"CRITICAL INSTRUCTIONS FOR YOUR RESPONSE:\n"
            f"1. You MUST produce a valid JSON object as your final answer.\n"
            f"2. The JSON MUST contain an 'order_quantity' key with an integer value.\n"
            f"3. Use submit(json_string) to return your answer.\n"
            f"4. Write code like: import json; answer = dict(order_quantity=10, rationale='reason', confidence=0.8); submit(json.dumps(answer))\n"
            f"5. Do NOT just summarize or analyze the instructions — you must DECIDE and return JSON.\n"
            f"6. Do NOT use FINAL_VAR — use submit() instead.\n"
            f"7. Use double quotes for JSON keys and string values, not single quotes."
        )

        rlm = self._create_rlm()
        start_time = time.time()

        def _run_rlm():
            with self._lock:
                return rlm.completion(combined_prompt)

        try:
            result = await asyncio.to_thread(_run_rlm)
            elapsed = time.time() - start_time

            # RLM.completion() returns RLMChatCompletion normally, but returns
            # a plain str when at max_depth (fallback to regular LM call).
            if result is None:
                raise ValueError("RLM returned None")
            elif isinstance(result, str):
                response_text = result
                self.total_calls += 1
                self.total_inference_time += elapsed
                logger.info(
                    f"RLM fallback call completed: agent={agent_role}, "
                    f"type={decision_type}, time={elapsed:.1f}s"
                )
            else:
                response_text = result.response or ""
                self.total_calls += 1
                self.total_inference_time += elapsed
                if hasattr(result, 'usage_summary') and result.usage_summary:
                    us = result.usage_summary
                    # Usage summary may have model_usage_summaries dict
                    if hasattr(us, 'model_usage_summaries') and us.model_usage_summaries:
                        for model_summary in us.model_usage_summaries.values():
                            if hasattr(model_summary, 'total_cost') and model_summary.total_cost:
                                self.total_cost += model_summary.total_cost
                            if hasattr(model_summary, 'total_input_tokens') and model_summary.total_input_tokens:
                                self.total_input_tokens += model_summary.total_input_tokens
                            if hasattr(model_summary, 'total_output_tokens') and model_summary.total_output_tokens:
                                self.total_output_tokens += model_summary.total_output_tokens
                    else:
                        if hasattr(us, 'total_cost') and us.total_cost:
                            self.total_cost += us.total_cost
                        if hasattr(us, 'total_input_tokens') and us.total_input_tokens:
                            self.total_input_tokens += us.total_input_tokens
                        if hasattr(us, 'total_output_tokens') and us.total_output_tokens:
                            self.total_output_tokens += us.total_output_tokens
                logger.info(
                    f"RLM call completed: agent={agent_role}, type={decision_type}, "
                    f"time={elapsed:.1f}s, usage={result.usage_summary}"
                )

            cleaned = self._clean_response(response_text)
            if not cleaned or not cleaned.strip():
                raise ValueError(
                    f"RLM returned empty response for {agent_role}/{decision_type}"
                )
            return cleaned

        except BudgetExceededError:
            logger.error(f"RLM budget exceeded for {agent_role}/{decision_type}")
            raise
        except TimeoutExceededError:
            logger.error(f"RLM timeout for {agent_role}/{decision_type}")
            raise
        except Exception as e:
            logger.error(f"RLM error for {agent_role}/{decision_type}: {e}")
            raise

    def get_session_summary(self) -> dict:
        """Return a session summary compatible with other clients."""
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0,
                "rlm_config": {
                    "max_depth": self.max_depth,
                    "max_iterations": self.max_iterations,
                    "max_budget": self.max_budget,
                },
            }

        avg_inference = self.total_inference_time / self.total_calls
        avg_cost = self.total_cost / self.total_calls

        return {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference, 3),
            "average_cost_per_call_usd": round(avg_cost, 6),
            "rlm_config": {
                "max_depth": self.max_depth,
                "max_iterations": self.max_iterations,
                "max_budget": self.max_budget,
            },
        }
