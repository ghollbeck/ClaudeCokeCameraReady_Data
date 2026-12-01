from typing import List, Dict, Any
import json
import re
import asyncio
import sys
import os

from models_mitb_game import BeerGameAgent, BeerGameLogger
from llm_calls_mitb_game import lite_client, MODEL_NAME, safe_parse_json, get_default_client, TruncatedResponseError
from prompts_mitb_game import BeerGamePrompts


def _parse_partial_json_array(text: str) -> list:
    """Extract complete JSON objects from a potentially truncated JSON array.

    Gemini (and other models) sometimes return finish_reason=length with the
    response cut mid-JSON.  This function finds every complete {...} object in
    the text via brace-depth tracking and returns them as parsed dicts.
    """
    objects: list = []
    depth = 0
    start = None
    in_string = False
    escape_next = False

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                    objects.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None
    return objects

# Try to import OpenCode context preambles
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'opencode'))
    from opencode_context import get_orchestrator_opencode_preamble
except ImportError:
    def get_orchestrator_opencode_preamble(*args, **kwargs):
        return ""


class BeerGameOrchestrator:
    """LLM-based orchestrator that recommends order quantities for each role each round."""

    def __init__(self, history_window: int = 3, model_name: str = MODEL_NAME,
                 logger: BeerGameLogger = None):
        self.history_window = max(0, history_window)
        self.model_name = model_name
        self.logger = logger

    def _is_opencode_client(self) -> bool:
        """Check if the current LLM client is OpenCode."""
        client = lite_client or get_default_client()
        return client.__class__.__name__ == "OpenCodeClient"

    # ------------------------------------------------------------------
    # Prompt construction helpers
    # ------------------------------------------------------------------
    def _build_prompt(self, agents: List[BeerGameAgent], external_demand: int,
                      round_index: int, history: List[Dict[str, Any]]) -> str:
        state_lines = [
            f"- {ag.role_name}: inv={ag.inventory}, backlog={ag.backlog}, balance={ag.balance:.2f}, last_order={ag.last_order_placed}"
            for ag in agents
        ]
        state_block = "\n".join(state_lines)
        # History summary (optional)
        hist_str = (
            json.dumps(history[-self.history_window:], indent=2)[:1500]
            if history else "No prior history provided."
        )
        from prompts_mitb_game import PromptEngine
        base_prompt = PromptEngine.get_orchestrator_prompt(state_block, external_demand, round_index, hist_str, self.history_window)
        
        # Add OpenCode preamble if using OpenCode client
        if self._is_opencode_client():
            opencode_preamble = get_orchestrator_opencode_preamble(
                agents_summary=state_block,
                round_index=round_index,
                external_demand=external_demand,
                history_preview=hist_str[:500] if hist_str != "No prior history provided." else None
            )
            return opencode_preamble + "\n\n" + base_prompt
        
        return base_prompt

    async def get_recommendations(self, agents: List[BeerGameAgent], external_demand: int,
                                  round_index: int, history: List[Dict[str, Any]] = None,
                                  temperature: float = 0.3) -> Dict[str, Dict[str, Any]]:
        """Call the LLM and return a dictionary keyed by role."""
        if history is None:
            history = []
        prompt = self._build_prompt(agents, external_demand, round_index, history)
        sys_prompt = "You are a top-tier operations research expert coordinating a supply chain."

        # Log system and user prompts (reduced verbosity - only to file)
        if self.logger:
            # self.logger.log("\n🧠 [Orchestrator] SYSTEM PROMPT:\n" + sys_prompt)
            # self.logger.log("👤 [Orchestrator] USER PROMPT:\n" + prompt)
            if getattr(self.logger, 'file_handle', None):
                fh = self.logger.file_handle
                fh.write("\n🧠 ORCHESTRATOR SYSTEM PROMPT\n")
                fh.write(sys_prompt + "\n")
                fh.write("👤 ORCHESTRATOR USER PROMPT\n")
                fh.write(prompt + "\n")

        import time as _time
        client = lite_client or get_default_client()
        from llm_calls_mitb_game import MODEL_NAME as current_model

        # Retry loop — orchestrator recommendations must come from the LLM.
        # Retries on BOTH LLM call failures AND JSON parse failures (truncated responses).
        _RETRIES = 3
        _BACKOFF = [5, 15, 45]
        last_error = None
        last_resp = None          # keep last raw response for partial-parse fallback
        all_role_names = [ag.role_name for ag in agents]

        for attempt in range(_RETRIES):
            resp = None
            try:
                resp = await client.chat_completion(
                    model=current_model,
                    system_prompt=sys_prompt,
                    user_prompt=prompt,
                    temperature=temperature,
                    max_tokens=8192,
                    agent_role="Orchestrator",
                    decision_type="orchestrator_recommendation",
                    # No JSON-object mode: the prompt asks for a JSON list of four
                    # role objects, which json_object mode forbids (OpenAI models
                    # then answer with an error object). The parser accepts lists.
                )
                last_resp = resp

                recs = self._parse_orchestrator_response(resp)

                # Full parse succeeded — check completeness
                if set(recs.keys()) >= set(all_role_names):
                    return recs

                # Partial success from a valid JSON array (e.g. model returned 3 of 4 roles).
                # Fall through to fill missing roles below.
                if recs:
                    if self.logger:
                        self.logger.log(
                            f"⚠️ [Orchestrator] Got {len(recs)}/{len(all_role_names)} roles on "
                            f"attempt {attempt+1}. Will fill missing roles with fallbacks."
                        )
                    return self._fill_missing_roles(recs, agents)

                raise ValueError("Parsed response contained no valid role entries")

            except TruncatedResponseError as e:
                last_error = e
                # Capture the actual truncated content for partial recovery
                if e.partial_content:
                    last_resp = e.partial_content
                if self.logger:
                    self.logger.log(
                        f"❌ [Orchestrator] Attempt {attempt+1}/{_RETRIES} truncated: {e}. "
                    )
                if attempt < _RETRIES - 1:
                    wait = _BACKOFF[attempt]
                    if self.logger:
                        self.logger.log(f"⏳ [Orchestrator] Retrying in {wait}s...")
                    await asyncio.sleep(wait)

            except Exception as e:
                last_error = e
                if self.logger:
                    raw_preview = resp[:200] if resp else "None"
                    self.logger.log(
                        f"❌ [Orchestrator] Attempt {attempt+1}/{_RETRIES} failed: {e}. "
                        f"Raw: {raw_preview}"
                    )
                if attempt < _RETRIES - 1:
                    wait = _BACKOFF[attempt]
                    if self.logger:
                        self.logger.log(f"⏳ [Orchestrator] Retrying in {wait}s...")
                    await asyncio.sleep(wait)

        # ------------------------------------------------------------------
        # All retries exhausted — attempt partial JSON recovery
        # ------------------------------------------------------------------
        if last_resp:
            partial_recs = self._try_partial_parse(last_resp, agents)
            if partial_recs:
                if self.logger:
                    self.logger.log(
                        f"🩹 [Orchestrator] Recovered {len(partial_recs)}/{len(all_role_names)} "
                        f"roles from truncated response. Filling missing roles with fallbacks."
                    )
                return self._fill_missing_roles(partial_recs, agents)

        # Truly unrecoverable
        msg = f"[Orchestrator] Failed after {_RETRIES} retries. Last error: {last_error}"
        if self.logger:
            self.logger.log(f"🚨 FATAL: {msg}")
        raise RuntimeError(msg)

    # ------------------------------------------------------------------
    # Response parsing helpers
    # ------------------------------------------------------------------
    def _parse_orchestrator_response(self, resp: str) -> Dict[str, Dict[str, Any]]:
        """Parse a full orchestrator response. Raises on invalid JSON."""
        clean = resp.strip()
        if clean.startswith("```"):
            lines = clean.splitlines()
            lines = lines[1:]  # remove ```json
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean = "\n".join(lines).strip()
        clean = re.sub(r'<reasoning>.*?</reasoning>\s*', '', clean, flags=re.DOTALL)
        clean = re.sub(r'<thinking>.*?</thinking>\s*', '', clean, flags=re.DOTALL)
        # Find first JSON array or object
        json_start = -1
        for i, ch in enumerate(clean):
            if ch in ('[', '{'):
                json_start = i
                break
        if json_start > 0:
            clean = clean[json_start:]
        parsed_json = json.loads(clean)

        if isinstance(parsed_json, list):
            parsed = parsed_json
        elif isinstance(parsed_json, dict):
            parsed = [parsed_json]
        else:
            raise ValueError("Unexpected JSON format")

        return self._extract_roles(parsed)

    def _try_partial_parse(self, resp: str, agents: List["BeerGameAgent"]) -> Dict[str, Dict[str, Any]]:
        """Attempt to extract complete JSON objects from a truncated response."""
        try:
            objects = _parse_partial_json_array(resp)
            if not objects:
                return {}
            return self._extract_roles(objects)
        except Exception:
            return {}

    @staticmethod
    def _extract_roles(parsed: list) -> Dict[str, Dict[str, Any]]:
        """Pull role_name → {order_quantity, rationale} from a list of dicts."""
        recs: Dict[str, Dict[str, Any]] = {}
        for item in parsed:
            if not isinstance(item, dict):
                continue
            role = item.get("role_name")
            if role and "order_quantity" in item:
                recs[role] = {
                    "order_quantity": int(item["order_quantity"]),
                    "rationale": item.get("rationale", "")
                }
        return recs

    @staticmethod
    def _fill_missing_roles(
        recs: Dict[str, Dict[str, Any]],
        agents: List["BeerGameAgent"],
    ) -> Dict[str, Dict[str, Any]]:
        """Fill any missing roles with the agent's last order as a sensible default."""
        for ag in agents:
            if ag.role_name not in recs:
                fallback_qty = ag.last_order_placed if ag.last_order_placed is not None else 0
                recs[ag.role_name] = {
                    "order_quantity": fallback_qty,
                    "rationale": f"(auto-filled: repeated last order {fallback_qty} — orchestrator response was truncated)"
                }
        return recs