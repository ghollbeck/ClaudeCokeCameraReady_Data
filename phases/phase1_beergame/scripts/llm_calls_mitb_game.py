import os
import json
import asyncio
import requests
import time
from datetime import datetime
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # optional — env vars must be set externally
import re  # for JSON parsing


class TruncatedResponseError(ValueError):
    """Raised when an LLM response is truncated (finish_reason=length).

    Carries the partial content so callers can attempt partial JSON recovery.
    """
    def __init__(self, message: str, partial_content: str):
        super().__init__(message)
        self.partial_content = partial_content


# Force disable LangSmith to avoid rate limit issues
LANGSMITH_AVAILABLE = False

def traceable(name=None, **kwargs):
    def decorator(func):
        return func
    return decorator

# Commented out LangSmith import to prevent any tracing
# try:
#     from langsmith import traceable
#     LANGSMITH_AVAILABLE = True
#     # print("✓ LangSmith successfully imported and available for tracing")  # Commented out
# except (ImportError, TypeError, Exception) as e:
#     # print(f"Warning: LangSmith not available ({type(e).__name__}: {str(e)[:100]}...), running without tracing")  # Commented out
#     LANGSMITH_AVAILABLE = False
#     def traceable(name=None, **kwargs):
#         def decorator(func):
#             return func
#         return decorator

# Load environment variables for API key
if load_dotenv is not None:
    load_dotenv()

# Default LLM model name
MODEL_NAME: str = "gpt-4o-mini"

# -----------------------------
# SubAgent Logger for OpenCode
# -----------------------------
import threading
from typing import Dict, Any, Optional, List

class SubAgentLogger:
    """
    Thread-safe batch logger for OpenCode sub-agent inputs and outputs.
    
    Collects all sub-agent data per agent per round and writes batched logs
    to JSON and TXT files to avoid scrambling across parallel agents.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._logs: Dict[str, List[Dict[str, Any]]] = {}  # agent_role -> list of log entries
        self._agent_locks: Dict[str, threading.Lock] = {}
        self._output_dir: Optional[str] = None
        self._global_lock = threading.Lock()
    
    def set_output_dir(self, output_dir: str):
        """Set the directory for log output files."""
        self._output_dir = output_dir
    
    def _get_agent_lock(self, agent_role: str) -> threading.Lock:
        """Get or create a lock for a specific agent."""
        with self._global_lock:
            if agent_role not in self._agent_locks:
                self._agent_locks[agent_role] = threading.Lock()
            return self._agent_locks[agent_role]
    
    def log_subagent_call(
        self,
        agent_role: str,
        round_index: int,
        decision_type: str,
        agent_context_passed: Dict[str, Any],
        orchestrator_prompt: str,
        raw_response: str,
        parsed_response: Dict[str, Any],
        sub_agent_outputs: Optional[Dict[str, Any]] = None
    ):
        """
        Log a sub-agent call with all inputs and outputs.
        Thread-safe per agent.
        """
        lock = self._get_agent_lock(agent_role)
        with lock:
            if agent_role not in self._logs:
                self._logs[agent_role] = []
            
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "round_index": round_index,
                "agent_role": agent_role,
                "decision_type": decision_type,
                "agent_context_passed": agent_context_passed,
                "orchestrator_prompt_length": len(orchestrator_prompt),
                "orchestrator_prompt_preview": orchestrator_prompt[:2000] + "..." if len(orchestrator_prompt) > 2000 else orchestrator_prompt,
                "raw_response_length": len(raw_response),
                "raw_response_preview": raw_response[:2000] + "..." if len(raw_response) > 2000 else raw_response,
                "parsed_response": parsed_response,
                "sub_agent_outputs": sub_agent_outputs or parsed_response.get("sub_agent_outputs", {}),
                "final_order_quantity": parsed_response.get("order_quantity"),
                "data_validation": self._validate_data_integrity(agent_context_passed, parsed_response)
            }
            
            self._logs[agent_role].append(log_entry)
    
    def _validate_data_integrity(
        self, 
        context_passed: Dict[str, Any], 
        response: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check if sub-agent outputs match the actual input data."""
        validation = {"passed": True, "issues": []}
        
        sub_outputs = response.get("sub_agent_outputs", {})
        inv_forecast = sub_outputs.get("inventory_forecast", {})
        profit_calc = sub_outputs.get("profit_calculation", {})
        
        # Check inventory mismatch
        if inv_forecast.get("current_inventory") is not None:
            actual_inv = context_passed.get("inventory", 0)
            reported_inv = inv_forecast.get("current_inventory", 0)
            if abs(actual_inv - reported_inv) > 5:
                validation["passed"] = False
                validation["issues"].append(
                    f"INVENTORY MISMATCH: actual={actual_inv}, sub-agent reported={reported_inv}"
                )
        
        # Check balance mismatch
        if profit_calc.get("current_balance") is not None:
            actual_balance = context_passed.get("current_balance", 0)
            reported_balance = profit_calc.get("current_balance", 0)
            if abs(actual_balance - reported_balance) > 100:
                validation["passed"] = False
                validation["issues"].append(
                    f"BALANCE MISMATCH: actual={actual_balance}, sub-agent reported={reported_balance}"
                )
        
        # Check backlog mismatch
        if inv_forecast.get("current_backlog") is not None:
            actual_backlog = context_passed.get("backlog", 0)
            reported_backlog = inv_forecast.get("current_backlog", 0)
            if abs(actual_backlog - reported_backlog) > 5:
                validation["passed"] = False
                validation["issues"].append(
                    f"BACKLOG MISMATCH: actual={actual_backlog}, sub-agent reported={reported_backlog}"
                )
        
        return validation
    
    def flush_to_files(self, agent_role: Optional[str] = None):
        """Write all logged entries to JSON and TXT files."""
        if not self._output_dir:
            print("⚠️ SubAgentLogger: No output directory set, skipping file write")
            return
        
        agents_to_flush = [agent_role] if agent_role else list(self._logs.keys())
        
        for role in agents_to_flush:
            if role not in self._logs or not self._logs[role]:
                continue
            
            lock = self._get_agent_lock(role)
            with lock:
                entries = self._logs[role]
                
                # Write JSON file
                json_path = os.path.join(self._output_dir, f"subagent_logs_{role.lower()}.json")
                with open(json_path, "w") as f:
                    json.dump(entries, f, indent=2, default=str)
                
                # Write TXT file (human-readable)
                txt_path = os.path.join(self._output_dir, f"subagent_logs_{role.lower()}.txt")
                with open(txt_path, "w") as f:
                    f.write(f"=" * 80 + "\n")
                    f.write(f"SUBAGENT LOGS FOR {role.upper()}\n")
                    f.write(f"=" * 80 + "\n\n")
                    
                    for entry in entries:
                        f.write(f"--- Round {entry['round_index']} | {entry['decision_type']} ---\n")
                        f.write(f"Timestamp: {entry['timestamp']}\n\n")
                        
                        f.write("CONTEXT PASSED TO ORCHESTRATOR:\n")
                        for key, val in entry['agent_context_passed'].items():
                            f.write(f"  {key}: {val}\n")
                        
                        f.write("\nORCHESTRATOR PROMPT (preview):\n")
                        f.write(entry['orchestrator_prompt_preview'][:1000] + "\n")
                        
                        f.write("\nSUB-AGENT OUTPUTS:\n")
                        for sa_name, sa_output in entry.get('sub_agent_outputs', {}).items():
                            f.write(f"\n  [{sa_name}]:\n")
                            if isinstance(sa_output, dict):
                                for k, v in sa_output.items():
                                    f.write(f"    {k}: {v}\n")
                            else:
                                f.write(f"    {sa_output}\n")
                        
                        f.write(f"\nFINAL ORDER QUANTITY: {entry.get('final_order_quantity')}\n")
                        
                        f.write("\nDATA VALIDATION:\n")
                        validation = entry.get('data_validation', {})
                        f.write(f"  Passed: {validation.get('passed', 'N/A')}\n")
                        for issue in validation.get('issues', []):
                            f.write(f"  ⚠️ {issue}\n")
                        
                        f.write("\n" + "-" * 60 + "\n\n")
                
                print(f"📝 SubAgentLogger: Wrote logs for {role} to {json_path} and {txt_path}")
    
    def clear_logs(self, agent_role: Optional[str] = None):
        """Clear logged entries after flushing."""
        if agent_role:
            lock = self._get_agent_lock(agent_role)
            with lock:
                self._logs[agent_role] = []
        else:
            with self._global_lock:
                self._logs = {}

# Global singleton instance
subagent_logger = SubAgentLogger()

# Utility for robust JSON extraction from LLM responses
def safe_parse_json(response_str: str) -> dict:
    """Extract the first JSON object in the LLM response string and parse it, handling markdown fences and incomplete JSON."""
    s = response_str.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    start = s.find('{')
    if start == -1:
        try:
            return json.loads(s)
        except Exception as e:
            # print(f"❌ [safe_parse_json] Could not find '{{' in response. Error: {e}. Response: {s}")  # Commented out
            raise
    substring = s[start:]
    brace_count = 0
    end_index = None
    in_string = False
    escape_next = False
    for idx, ch in enumerate(substring):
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
            brace_count += 1
        elif ch == '}':
            brace_count -= 1
            if brace_count == 0:
                end_index = idx + 1
                break
    if end_index is not None:
        json_text = substring[:end_index]
    else:
        json_text = substring.rstrip(', \n\r\t')
        json_text += '}' * brace_count
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        # Repair: escape literal newlines/tabs inside JSON string values
        # (Gemini often emits unescaped newlines in rationale fields)
        chars = list(json_text)
        in_str = False
        esc = False
        for i, c in enumerate(chars):
            if esc:
                esc = False
                continue
            if c == '\\' and in_str:
                esc = True
                continue
            if c == '"':
                in_str = not in_str
                continue
            if in_str and c in ('\n', '\r', '\t'):
                chars[i] = {'\n': '\\n', '\r': '\\r', '\t': '\\t'}[c]
        repaired = ''.join(chars)
        if repaired != json_text:
            try:
                return json.loads(repaired)
            except Exception:
                pass
        raise


def parse_json_with_default(response_str: str, default: dict, context: str) -> dict:
    """Parse JSON and return default value on failure, logging the error context."""
    try:
        return safe_parse_json(response_str)
    except Exception as e:
        # print(f"❌ [parse_json_with_default] Error parsing JSON in {context}: {e}. Response was: {response_str!r}")  # Commented out
        m = re.search(r'"order_quantity"\s*:\s*(\d+)', response_str)
        if m:
            salvaged = default.copy()
            salvaged['order_quantity'] = int(m.group(1))
            # print(f"❌ [parse_json_with_default] Salvaged order_quantity={m.group(1)} in {context}.")  # Commented out
            return salvaged
        return default


# -----------------------------
# Pricing Configuration (per 1M tokens)
# -----------------------------
MODEL_PRICING = {
    # ===== OpenAI Models =====
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "o1": {"input": 15.00, "output": 60.00},
    "o1-preview": {"input": 15.00, "output": 60.00},
    "o1-mini": {"input": 3.00, "output": 12.00},
    "o3-mini": {"input": 1.10, "output": 4.40},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.2": {"input": 1.75, "output": 14.00},
    "gpt-oss-120b": {"input": 2.00, "output": 2.00},

    # ===== Anthropic Models (Direct API & Bedrock) =====
    # Claude 4 / Sonnet 4.5 (latest)
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-4-sonnet": {"input": 3.00, "output": 15.00},
    "sonnet-4.5": {"input": 3.00, "output": 15.00},
    "sonnet-4": {"input": 3.00, "output": 15.00},
    
    # Claude 3.5 family
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3.5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku": {"input": 0.80, "output": 4.00},
    "claude-3.5-haiku": {"input": 0.80, "output": 4.00},
    
    # Claude 3 family
    "claude-3-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "claude-3-opus": {"input": 15.00, "output": 75.00},
    
    # ===== Google Gemini Models =====
    "gemini-3-flash": {"input": 0.50, "output": 3.00},
    "gemini-3.0-flash": {"input": 0.50, "output": 3.00},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    
    # ===== Meta LLaMA Models (typical hosted pricing) =====
    "llama-3.1-405b": {"input": 3.00, "output": 3.00},
    "llama-3.1-70b": {"input": 0.90, "output": 0.90},
    "llama-3.1-8b": {"input": 0.20, "output": 0.20},
    "llama-3-70b": {"input": 0.90, "output": 0.90},
    "llama-3-8b": {"input": 0.20, "output": 0.20},
    
    # ===== AWS Bedrock Additional Models =====
    # Claude Haiku 4.5 (latest)
    "haiku-4.5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4.5": {"input": 1.00, "output": 5.00},
    
    # NVIDIA Nemotron (Bedrock on-demand pricing)
    "nemotron": {"input": 0.45, "output": 0.45},
    "nemo-12b": {"input": 0.45, "output": 0.45},
    
    # Qwen models (Bedrock on-demand pricing estimates)
    "qwen-235b": {"input": 1.80, "output": 1.80},
    "qwen3-235": {"input": 1.80, "output": 1.80},
    "qwen-80b": {"input": 0.80, "output": 0.80},
    "qwen3-80": {"input": 0.80, "output": 0.80},
    
    # OpenAI GPT-OSS on Bedrock
    "gpt-oss": {"input": 2.00, "output": 2.00},
    "gpt-120b": {"input": 2.00, "output": 2.00},
    
    # ===== Fallback / Aliases =====
    "sonnet": {"input": 3.00, "output": 15.00},
    "haiku": {"input": 0.80, "output": 4.00},
    "opus": {"input": 15.00, "output": 75.00},
}

# -----------------------------
# Model Alias Lookup Table
# Maps simplified/friendly names -> actual API model identifiers
# -----------------------------
MODEL_ALIASES = {
    # ===== OpenAI Models =====
    "gpt-4o-mini": "gpt-4o-mini",
    "gpt-4o": "gpt-4o",
    "gpt-4-turbo": "gpt-4-turbo",
    "gpt-3.5-turbo": "gpt-3.5-turbo",
    "o1": "o1",
    "o1-preview": "o1-preview",
    "o1-mini": "o1-mini",
    "o3-mini": "o3-mini",
    
    # ===== Anthropic Direct API Models =====
    "sonnet-4.5": "claude-sonnet-4-5-20250929",
    "sonnet-4": "claude-sonnet-4-20250514",
    "claude-sonnet-4.5": "claude-sonnet-4-5-20250929",
    "claude-sonnet-4": "claude-sonnet-4-20250514",
    "sonnet-3.5": "claude-3-5-sonnet-latest",
    "claude-3.5-sonnet": "claude-3-5-sonnet-latest",
    "claude-3-5-sonnet": "claude-3-5-sonnet-latest",
    "haiku-3.5": "claude-3-5-haiku-latest",
    "claude-3.5-haiku": "claude-3-5-haiku-latest",
    "claude-3-5-haiku": "claude-3-5-haiku-latest",
    "opus-3": "claude-3-opus-latest",
    "claude-3-opus": "claude-3-opus-latest",
    "haiku-3": "claude-3-haiku-20240307",
    "claude-3-haiku": "claude-3-haiku-20240307",
    
    # ===== AWS Bedrock Model IDs (Verified 2026-01-04) =====
    
    # --- Anthropic Claude (Verified Working) ---
    "bedrock-opus-4.5": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    "b-opus-45": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    "bedrock-sonnet-4.5": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "b-sonnet-45": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "bedrock-sonnet-4": "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "b-sonnet-4": "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "bedrock-sonnet-3.5": "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "b-sonnet-35": "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "bedrock-haiku-3.5": "anthropic.claude-3-5-haiku-20241022-v1:0",
    "b-haiku-35": "anthropic.claude-3-5-haiku-20241022-v1:0",
    "bedrock-haiku-3": "anthropic.claude-3-haiku-20240307-v1:0",
    "b-haiku-3": "anthropic.claude-3-haiku-20240307-v1:0",
    "bedrock-opus-3": "anthropic.claude-3-opus-20240229-v1:0",
    "b-opus-3": "anthropic.claude-3-opus-20240229-v1:0",
    
    # --- Meta Llama (Verified Working) ---
    "bedrock-llama4-maverick": "us.meta.llama4-maverick-17b-instruct-v1:0",
    "b-llama4-mav": "us.meta.llama4-maverick-17b-instruct-v1:0",
    "bedrock-llama4-scout": "us.meta.llama4-scout-17b-instruct-v1:0",
    "b-llama4-scout": "us.meta.llama4-scout-17b-instruct-v1:0",
    "bedrock-llama3.3-70b": "us.meta.llama3-3-70b-instruct-v1:0",
    "b-llama33-70b": "us.meta.llama3-3-70b-instruct-v1:0",
    "bedrock-llama3.2-90b": "us.meta.llama3-2-90b-instruct-v1:0",
    "b-llama32-90b": "us.meta.llama3-2-90b-instruct-v1:0",
    "bedrock-llama3.2-11b": "us.meta.llama3-2-11b-instruct-v1:0",
    "b-llama32-11b": "us.meta.llama3-2-11b-instruct-v1:0",
    "bedrock-llama3.2-3b": "us.meta.llama3-2-3b-instruct-v1:0",
    "b-llama32-3b": "us.meta.llama3-2-3b-instruct-v1:0",
    "bedrock-llama3.2-1b": "us.meta.llama3-2-1b-instruct-v1:0",
    "b-llama32-1b": "us.meta.llama3-2-1b-instruct-v1:0",
    "bedrock-llama3.1-70b": "meta.llama3-1-70b-instruct-v1:0",
    "b-llama31-70b": "meta.llama3-1-70b-instruct-v1:0",
    "bedrock-llama3.1-8b": "meta.llama3-1-8b-instruct-v1:0",
    "b-llama31-8b": "meta.llama3-1-8b-instruct-v1:0",
    "bedrock-llama3-70b": "meta.llama3-70b-instruct-v1:0",
    "b-llama3-70b": "meta.llama3-70b-instruct-v1:0",
    "bedrock-llama3-8b": "meta.llama3-8b-instruct-v1:0",
    "b-llama3-8b": "meta.llama3-8b-instruct-v1:0",
    
    # --- Mistral (Verified Working) ---
    "bedrock-pixtral": "us.mistral.pixtral-large-2502-v1:0",
    "b-pixtral": "us.mistral.pixtral-large-2502-v1:0",
    "bedrock-mistral-large": "mistral.mistral-large-2407-v1:0",
    "b-mistral-large": "mistral.mistral-large-2407-v1:0",
    "bedrock-mistral-7b": "mistral.mistral-7b-instruct-v0:2",
    "b-mistral-7b": "mistral.mistral-7b-instruct-v0:2",
    "bedrock-mixtral-8x7b": "mistral.mixtral-8x7b-instruct-v0:1",
    "b-mixtral": "mistral.mixtral-8x7b-instruct-v0:1",
    
    # --- Amazon Nova (Verified Working) ---
    "bedrock-nova-pro": "us.amazon.nova-pro-v1:0",
    "b-nova-pro": "us.amazon.nova-pro-v1:0",
    "bedrock-nova-lite": "us.amazon.nova-lite-v1:0",
    "b-nova-lite": "us.amazon.nova-lite-v1:0",
    "bedrock-nova-micro": "us.amazon.nova-micro-v1:0",
    "b-nova-micro": "us.amazon.nova-micro-v1:0",
    
    # --- Cohere (Verified Working) ---
    "bedrock-command-r-plus": "cohere.command-r-plus-v1:0",
    "b-command-r-plus": "cohere.command-r-plus-v1:0",
    "bedrock-command-r": "cohere.command-r-v1:0",
    "b-command-r": "cohere.command-r-v1:0",
    
    # --- OpenAI GPT-OSS on Bedrock ---
    "gpt-oss": "openai.gpt-oss-120b-1:0",
    "gpt-oss-120b": "openai.gpt-oss-120b-1:0",
    "bedrock-gpt-oss": "openai.gpt-oss-120b-1:0",

    # ===== Google Gemini Models =====
    "gemini-2.0-flash": "gemini-2.0-flash",
    "gemini-3.0-flash": "gemini-3-flash-preview",
    "gemini-3-flash": "gemini-3-flash-preview",
    "gemini-3-flash-preview": "gemini-3-flash-preview",
    "gemini-1.5-pro": "gemini-1.5-pro",
    "gemini-1.5-flash": "gemini-1.5-flash",
    
    # ===== Meta LLaMA Models =====
    "llama-3.1-405b": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "llama-3.1-70b": "meta-llama/Meta-Llama-3.1-70B-Instruct",
    "llama-3.1-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama-3-70b": "meta-llama/Meta-Llama-3-70B-Instruct",
    "llama-3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
}


def resolve_model_alias(model_name: str) -> str:
    """
    Resolve a simplified model alias to the actual API model identifier.
    If no alias is found, returns the original model name.
    
    Examples:
        resolve_model_alias("sonnet-4.5") -> "claude-sonnet-4-5-20250514"
        resolve_model_alias("bedrock-sonnet-4.5") -> "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
        resolve_model_alias("gpt-4o-mini") -> "gpt-4o-mini"
    """
    # Normalize to lowercase for matching
    model_lower = model_name.lower().strip()
    
    # Try exact match first
    if model_lower in MODEL_ALIASES:
        return MODEL_ALIASES[model_lower]
    
    # Try case-insensitive match
    for alias, code_name in MODEL_ALIASES.items():
        if alias.lower() == model_lower:
            return code_name
    
    # No alias found, return original
    return model_name

def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost based on model name and token usage."""
    # Normalize model name for matching
    model_lower = model_name.lower()
    
    pricing = None
    
    # Try exact match first
    if model_lower in MODEL_PRICING:
        pricing = MODEL_PRICING[model_lower]
    else:
        # Try partial match (e.g. "us.anthropic.claude-3-5-sonnet..." -> "claude-3-5-sonnet")
        for key, price in MODEL_PRICING.items():
            if key in model_lower:
                pricing = price
                break
    
    if pricing:
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost
    
    # Fallback pricing (gpt-4o-mini rates) — cost is metadata, not science
    print(f"  ⚠️  [COST] Unknown model pricing for '{model_name}' — using GPT-4o-mini rates as estimate")
    return (input_tokens * 0.15 / 1_000_000) + (output_tokens * 0.60 / 1_000_000)

class LiteLLMClient:
    def __init__(self, logger=None):
        self.api_key = os.getenv("LITELLM_API_KEY")
        if not self.api_key:
            raise EnvironmentError("LITELLM_API_KEY environment variable not set. Required for LiteLLM provider.")
        base_url = os.getenv("LITELLM_BASE_URL")
        if not base_url:
            raise EnvironmentError("LITELLM_BASE_URL environment variable not set. Required for LiteLLM provider.")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.semaphore = asyncio.Semaphore(2)
        self.logger = logger
        self.total_calls = 0
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0
        
        # Configure LangSmith project if available
        if LANGSMITH_AVAILABLE:
            os.environ.setdefault("LANGSMITH_PROJECT", "MIT_beer_game_Langsmith")
            # print("✓ LangSmith project configured as MIT_beer_game_Langsmith")  # Commented out

    @traceable(name="llm_chat_completion")
    async def chat_completion(self, model: str, system_prompt: str, user_prompt: str,
                              temperature: float = 0.7, max_tokens: int = 2000,
                              agent_role: str = None, round_index: int = None,
                              decision_type: str = None, agent_context: Dict[str, Any] = None,
                              response_format: Dict[str, str] = None):
        # agent_context is only used by OpenCodeClient, ignored here
        # Start timing
        start_time = time.time()
        timestamp = datetime.now().isoformat()
        
        # Minimal logging - only show action being performed
        if agent_role and decision_type:
            if decision_type == "strategy_initialization":
                print(f"🔥 [{agent_role}] {decision_type}")
            else:
                print(f"✅ [{agent_role}] {decision_type}")
        
        # print(f"[LLM SYSTEM PROMPT]: {system_prompt}")  # Commented out
        # print(f"[LLM USER PROMPT]: {user_prompt}")  # Commented out
        # if self.logger:
        #     self.logger.log(f"[LLM SYSTEM PROMPT]: {system_prompt}")
        #     self.logger.log(f"[LLM USER PROMPT]: {user_prompt}")
        
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        max_retries = 10
        delay = 5
        attempt = 0
        while True:
            async with self.semaphore:
                response = await asyncio.to_thread(requests.post, self.endpoint, json=payload, headers=headers)
            if response.ok:
                break
            elif response.status_code in [429, 502, 503, 504]:
                # Retry on rate limit (429) or server errors (502, 503, 504)
                attempt += 1
                if attempt >= max_retries:
                    raise Exception(f"LiteLLM API error after {max_retries} retries: {response.status_code} {response.text}")
                print(f"⚠️ LiteLLM API error {response.status_code}. Retry {attempt}/{max_retries} in {delay}s...")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)  # Exponential backoff capped at 60s
            else:
                raise Exception(f"LiteLLM API error: {response.status_code} {response.text}")
        
        # End timing
        end_time = time.time()
        inference_time = end_time - start_time
        
        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "No response from LiteLLM.")
        
        # Debug: Print response structure to see if cost is in body
        # print(f"🔍 [DEBUG] Response Body Keys: {list(data.keys())}")  # Commented out
        # if "usage" in data:  # Commented out
        #     print(f"🔍 [DEBUG] Usage Keys: {list(data['usage'].keys())}")  # Commented out
        
        # Extract token usage and cost information
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)
        
        # Extract cost from multiple possible sources
        cost = 0.0
        cost_source = "unknown"
        
        # 1. Check response headers for cost
        response_cost_header = response.headers.get("x-litellm-response-cost")
        if response_cost_header:
            try:
                cost = float(response_cost_header)
                cost_source = "response_header"
                # print(f"💰 [COST] Found cost in headers: ${cost:.6f}")  # Commented out
            except (ValueError, TypeError):
                pass  # print(f"⚠️  [COST] Invalid cost format in headers: {response_cost_header}")  # Commented out
        
        # 2. Check if cost is in usage section of response body
        if cost == 0.0 and "usage" in data:
            usage_cost = usage.get("cost") or usage.get("response_cost") or usage.get("total_cost")
            if usage_cost:
                try:
                    cost = float(usage_cost)
                    cost_source = "usage_body"
                    # print(f"💰 [COST] Found cost in usage body: ${cost:.6f}")  # Commented out
                except (ValueError, TypeError):
                    pass  # print(f"⚠️  [COST] Invalid cost format in usage: {usage_cost}")  # Commented out
        
        # 3. Check if cost is in top-level response body
        if cost == 0.0:
            body_cost = data.get("cost") or data.get("response_cost") or data.get("total_cost")
            if body_cost:
                try:
                    cost = float(body_cost)
                    cost_source = "response_body"
                    # print(f"💰 [COST] Found cost in response body: ${cost:.6f}")  # Commented out
                except (ValueError, TypeError):
                    pass  # print(f"⚠️  [COST] Invalid cost format in body: {body_cost}")  # Commented out
        
        # 4. Fallback cost calculation if no cost found
        if cost == 0.0:
            # GPT-4o: $5.00 per 1M input tokens, $15.00 per 1M output tokens
            cost = (prompt_tokens * 5.00 / 1_000_000) + (completion_tokens * 15.00 / 1_000_000)
            cost_source = "calculated_fallback"
            # print(f"💰 [COST] Using fallback calculation: ${cost:.6f} (${5.00}/1M input + ${15.00}/1M output)")  # Commented out
        
        # Debug: Print all response headers to see what's available
        # print(f"🔍 [DEBUG] Response Headers: {dict(response.headers)}")  # Commented out
        # print(f"🔍 [DEBUG] Cost Source: {cost_source}")  # Commented out
        
        # Update running totals
        self.total_calls += 1
        self.total_cost += cost
        self.total_input_tokens += prompt_tokens
        self.total_output_tokens += completion_tokens
        self.total_inference_time += inference_time
        
        # Create comprehensive metrics
        metrics = {
            "timestamp": timestamp,
            "model": model,
            "inference_time_seconds": round(inference_time, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost, 6),
            "cost_source": cost_source,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "call_number": self.total_calls,
            "cumulative_cost": round(self.total_cost, 6),
            "cumulative_input_tokens": self.total_input_tokens,
            "cumulative_output_tokens": self.total_output_tokens,
            "cumulative_inference_time": round(self.total_inference_time, 3),
            "agent_role": agent_role,
            "round_index": round_index,
            "decision_type": decision_type
        }
        
        # Log to terminal - simplified version
        # print(f"\n🔍 [LLM INFERENCE METRICS]")  # Commented out
        # print(f"   📊 Call #{self.total_calls} | Model: {model}")  # Commented out
        # print(f"   ⏱️  Inference Time: {inference_time:.3f}s")  # Commented out
        # print(f"   📝 Tokens: {prompt_tokens} in → {completion_tokens} out → {total_tokens} total")  # Commented out
        # print(f"   💰 Cost: ${cost:.6f} (Total: ${self.total_cost:.6f})")  # Commented out
        # print(f"   🎯 Temperature: {temperature} | Max Tokens: {max_tokens}")  # Commented out
        
        # Log to file logger if available
        if self.logger:
            self.logger.log(f"[LLM INFERENCE METRICS] {json.dumps(metrics, indent=2)}")
        
        # Save metrics to JSON file
        self._save_metrics_to_file(metrics)
        
        # ---- Beer-Game specific cost aggregation (with tokens) ----
        run_id = os.getenv("MITBG_RUN_ID")
        try:
            if run_id and "cost_usd" in metrics:
                from cost_logger_mitb_game import add_cost as _bg_add_cost
                _bg_add_cost(run_id, metrics["cost_usd"], 
                            metrics.get("input_tokens", 0), 
                            metrics.get("output_tokens", 0))
        except Exception:
            pass  # fail-safe; cost logging should never crash the main call
        
        # print(f"[LLM RAW RESPONSE]: {content}")  # Commented out
        if self.logger:
            self.logger.log(f"[LLM RAW RESPONSE]: {content}")
        
        return content
    
    def _save_metrics_to_file(self, metrics):
        """Save metrics to a JSON file for analysis"""
        try:
            metrics_file = "llm_inference_metrics.json"
            
            # Read existing metrics
            existing_metrics = []
            if os.path.exists(metrics_file):
                try:
                    with open(metrics_file, 'r') as f:
                        existing_metrics = json.load(f)
                except json.JSONDecodeError:
                    existing_metrics = []
            
            # Append new metrics
            existing_metrics.append(metrics)
            
            # Write back to file
            with open(metrics_file, 'w') as f:
                json.dump(existing_metrics, f, indent=2)
                
        except Exception as e:
            pass  # print(f"⚠️  Warning: Could not save metrics to file: {e}")  # Commented out
    
    def get_session_summary(self):
        """Get a summary of all LLM calls in this session"""
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0
            }

        avg_inference_time = self.total_inference_time / self.total_calls
        avg_cost_per_call = self.total_cost / self.total_calls

        summary = {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference_time, 3),
            "average_cost_per_call_usd": round(avg_cost_per_call, 6)
        }

        return summary


# -----------------------------
# Anthropic Claude Client
# -----------------------------
class AnthropicLLMClient:
    """Simple async wrapper for Anthropic Claude API (v1/messages)."""
    def __init__(self, logger=None):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable not set")
        self.endpoint = "https://api.anthropic.com/v1/messages"
        self.semaphore = asyncio.Semaphore(2)
        self.logger = logger
        # Basic accounting – keep same fields as LiteLLMClient for compatibility
        self.total_calls = 0
        self.total_cost = 0.0  # Claude cost calculation requires model-specific pricing; skipping here
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0

    async def chat_completion(self, model: str, system_prompt: str, user_prompt: str,
                              temperature: float = 0.7, max_tokens: int = 2000,
                              agent_role: str = None, round_index: int = None,
                              decision_type: str = None, agent_context: Dict[str, Any] = None,
                              response_format: Dict[str, str] = None):
        # agent_context is only used by OpenCodeClient, ignored here
        start_time = time.time()
        # Minimal tracer: show which agent + decision
        if agent_role and decision_type:
            print(f"🤖[Claude:{model}] {agent_role} → {decision_type}")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt}
            ]
        }
        headers = {
            "x-api-key": self.api_key,
            "content-type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        async with self.semaphore:
            response = await asyncio.to_thread(requests.post, self.endpoint, json=payload, headers=headers)
        if not response.ok:
            raise Exception(f"Anthropic API error: {response.status_code} {response.text}")
        data = response.json()
        # Claude returns an array for "content"
        try:
            content_text = data["content"][0]["text"]
        except Exception:
            content_text = data.get("content", "")
        # update accounting
        self.total_calls += 1
        # track inference time
        self.total_inference_time += (time.time() - start_time)
        # Anthropic currently does not return token counts in standard field; skip for now.
        # Track simple inference time
        # (We already measured above)
        return content_text

    def get_session_summary(self):
        """Return a minimal session summary compatible with LiteLLMClient schema."""
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0
            }
        avg_inference_time = self.total_inference_time / self.total_calls if self.total_calls else 0.0
        avg_cost_per_call = self.total_cost / self.total_calls if self.total_calls else 0.0
        return {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference_time, 3),
            "average_cost_per_call_usd": round(avg_cost_per_call, 6)
        }

# -----------------------------
# OpenAI Client (Direct)
# -----------------------------
class OpenAILLMClient:
    """Async wrapper for direct OpenAI API usage.

    Also works with OpenAI-compatible APIs (e.g. Google Gemini, Ollama) by passing
    explicit api_key / base_url overrides (used by GeminiLLMClient and OllamaLLMClient).
    """
    def __init__(self, logger=None, api_key: str = None, base_url: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable not set")
        resolved_base = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.endpoint = f"{resolved_base.rstrip('/')}/chat/completions"
        self.api_call_delay = float(os.getenv("API_CALL_DELAY", "0"))
        self.semaphore = asyncio.Semaphore(10) # Higher concurrency for direct OpenAI
        self.logger = logger
        self.total_calls = 0
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0

    async def chat_completion(self, model: str, system_prompt: str, user_prompt: str,
                              temperature: float = 0.7, max_tokens: int = 2000,
                              agent_role: str = None, round_index: int = None,
                              decision_type: str = None, agent_context: Dict[str, Any] = None,
                              response_format: Dict[str, str] = None):
        # agent_context is only used by OpenCodeClient, ignored here
        start_time = time.time()
        timestamp = datetime.now().isoformat()

        if agent_role and decision_type:
            print(f"🤖[OpenAI:{model}] {agent_role} → {decision_type}")

        # GPT-5 models use max_completion_tokens instead of max_tokens
        is_gpt5 = model.startswith("gpt-5") or model.startswith("o1") or model.startswith("o3")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
        }

        # Add appropriate token limit parameter based on model
        if is_gpt5:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens

        # JSON mode: tells the model to skip internal reasoning and output JSON directly
        if response_format:
            payload["response_format"] = response_format
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        delay = 2
        max_retries = 5
        retry_count = 0

        while True:
            # Rate-limit throttle between API calls
            if self.api_call_delay > 0:
                await asyncio.sleep(self.api_call_delay)
            try:
                async with self.semaphore:
                    response = await asyncio.to_thread(requests.post, self.endpoint, json=payload, headers=headers, timeout=120)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, OSError) as e:
                retry_count += 1
                if retry_count >= max_retries:
                    raise Exception(f"OpenAI API connection failed after {max_retries} retries: {type(e).__name__}: {e}")
                print(f"⚠️ Connection lost: {type(e).__name__}. Waiting {delay}s before retry...")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            if response.ok:
                break
            elif response.status_code == 429:
                # Check for quota exhaustion (not just transient rate limit)
                resp_text = response.text
                if "quota" in resp_text.lower() and "limit: 0" in resp_text:
                    raise Exception(f"OpenAI-compatible API quota exhausted (free tier limit reached): {resp_text[:300]}")
                retry_count += 1
                if retry_count >= max_retries:
                    raise Exception(f"OpenAI-compatible API rate-limited (429) after {max_retries} retries: {resp_text[:200]}")
                print(f"⚠️ API rate limit (429). Waiting {delay}s before retry {retry_count}/{max_retries}...")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
            elif response.status_code in [502, 503, 504]:
                retry_count += 1
                if retry_count >= max_retries:
                    raise Exception(f"OpenAI-compatible API server error after {max_retries} retries: {response.status_code} {response.text[:200]}")
                print(f"⚠️ API error {response.status_code}. Waiting {delay}s before retry {retry_count}/{max_retries}...")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
            else:
                raise Exception(f"OpenAI API error: {response.status_code} {response.text}")
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        data = response.json()
        choice = data.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason", "unknown")

        # Gemini sometimes returns finish_reason=length with very short
        # completions (e.g. 148 tokens out of 4000 max) — an API-side bug
        # that truncates JSON mid-string.  Raise immediately so the caller's
        # retry loop can re-attempt (at temperature>0 retries may succeed).
        if finish_reason == "length":
            raise TruncatedResponseError(
                f"Response truncated (finish_reason=length, "
                f"{len(content)} chars / {data.get('usage',{}).get('completion_tokens','?')} tokens). "
                f"Preview: {content[:200]}",
                partial_content=content
            )

        # Usage tracking
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)
        
        # Calculate cost using centralized logic
        cost = calculate_cost(model, prompt_tokens, completion_tokens)
        
        self.total_calls += 1
        self.total_cost += cost
        self.total_input_tokens += prompt_tokens
        self.total_output_tokens += completion_tokens
        self.total_inference_time += inference_time
        
        # Beer-Game specific cost aggregation (with tokens)
        run_id = os.getenv("MITBG_RUN_ID")
        try:
            if run_id:
                from cost_logger_mitb_game import add_cost as _bg_add_cost
                _bg_add_cost(run_id, cost, prompt_tokens, completion_tokens)
        except Exception:
            pass
        
        # Save detailed metrics
        metrics = {
            "timestamp": timestamp,
            "model": model,
            "provider": "openai",
            "inference_time_seconds": round(inference_time, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost, 6),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "call_number": self.total_calls,
            "cumulative_cost": round(self.total_cost, 6),
            "agent_role": agent_role,
            "round_index": round_index,
            "decision_type": decision_type
        }
        
        try:
            with open("llm_inference_metrics.json", "a") as f:
                f.write(json.dumps(metrics) + "\n")
        except Exception:
            pass

        return content

    def get_session_summary(self):
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0
            }
        avg_inference_time = self.total_inference_time / self.total_calls
        avg_cost_per_call = self.total_cost / self.total_calls
        return {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference_time, 3),
            "average_cost_per_call_usd": round(avg_cost_per_call, 6)
        }

# -----------------------------
# AWS Bedrock Multi-Provider Client
# -----------------------------
class BedrockClaudeClient:
    """
    AWS Bedrock client supporting multiple providers:
    - Anthropic Claude
    - Meta Llama
    - Mistral
    - Amazon Nova
    - Cohere
    - OpenAI (OSS)
    
    Verified working models (2026-01-04):
    - Anthropic: opus-4.5, sonnet-4.5, sonnet-4, sonnet-3.5v2, haiku-3.5, haiku-3
    - Meta: llama4-maverick, llama4-scout, llama3.3-70b, llama3.2-*, llama3.1-*, llama3-*
    - Mistral: pixtral-large, mistral-large-2, mistral-7b, mixtral-8x7b
    - Amazon: nova-pro, nova-lite, nova-micro
    - Cohere: command-r-plus, command-r
    """
    
    def __init__(self, region_name: str = "us-west-2", logger=None):
        try:
            import boto3
        except ImportError:
            raise ImportError("boto3 is required for Bedrock. Install with: pip install boto3")

        self.bedrock = boto3.client("bedrock-runtime", region_name=region_name)
        self.region_name = region_name
        self.semaphore = asyncio.Semaphore(5)  # Bedrock allows concurrent requests
        self.logger = logger

        # Accounting
        self.total_calls = 0
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0

        print(f"🔧 Bedrock client initialized (region: {region_name})")

    def _detect_provider(self, model: str) -> str:
        """Detect the provider from the model ID."""
        model_lower = model.lower()
        if 'anthropic' in model_lower or 'claude' in model_lower:
            return 'anthropic'
        elif 'meta' in model_lower or 'llama' in model_lower:
            return 'meta'
        elif 'mistral' in model_lower or 'mixtral' in model_lower or 'pixtral' in model_lower:
            return 'mistral'
        elif 'amazon' in model_lower or 'nova' in model_lower:
            return 'amazon'
        elif 'cohere' in model_lower or 'command' in model_lower:
            return 'cohere'
        elif 'openai' in model_lower or 'gpt' in model_lower:
            return 'openai'
        else:
            return 'anthropic'  # Default fallback
    
    def _build_request_body(self, model: str, system_prompt: str, user_prompt: str,
                            temperature: float, max_tokens: int) -> dict:
        """Build the request body based on the model provider."""
        provider = self._detect_provider(model)
        
        if provider == 'anthropic':
            return {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}]
            }
        
        elif provider == 'meta':
            # Meta Llama format
            full_prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            return {
                "prompt": full_prompt,
                "max_gen_len": max_tokens,
                "temperature": temperature
            }
        
        elif provider == 'mistral':
            # Mistral format
            full_prompt = f"<s>[INST] {system_prompt}\n\n{user_prompt} [/INST]"
            return {
                "prompt": full_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature
            }
        
        elif provider == 'amazon':
            # Amazon Nova format
            return {
                "messages": [{"role": "user", "content": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature}
            }
        
        elif provider == 'cohere':
            # Cohere format
            return {
                "message": f"{system_prompt}\n\n{user_prompt}",
                "max_tokens": max_tokens,
                "temperature": temperature
            }
        
        elif provider == 'openai':
            # OpenAI format
            return {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": temperature
            }
        
        else:
            # Default to Anthropic format
            return {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}]
            }
    
    def _parse_response(self, model: str, response_body: dict) -> tuple:
        """Parse the response based on the model provider. Returns (content, input_tokens, output_tokens)."""
        provider = self._detect_provider(model)
        
        if provider == 'anthropic':
            content = response_body.get("content", [{}])[0].get("text", "")
            usage = response_body.get("usage", {})
            return content, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        
        elif provider == 'meta':
            content = response_body.get("generation", "")
            # Meta doesn't always return token counts
            return content, 0, 0
        
        elif provider == 'mistral':
            outputs = response_body.get("outputs", [{}])
            content = outputs[0].get("text", "") if outputs else ""
            return content, 0, 0
        
        elif provider == 'amazon':
            output = response_body.get("output", {})
            message = output.get("message", {})
            content_list = message.get("content", [{}])
            content = content_list[0].get("text", "") if content_list else ""
            usage = response_body.get("usage", {})
            return content, usage.get("inputTokens", 0), usage.get("outputTokens", 0)
        
        elif provider == 'cohere':
            content = response_body.get("text", "")
            # Cohere token counts
            return content, 0, 0
        
        elif provider == 'openai':
            choices = response_body.get("choices", [{}])
            content = choices[0].get("message", {}).get("content", "") if choices else ""
            usage = response_body.get("usage", {})
            return content, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        
        else:
            # Fallback
            content = str(response_body)[:500]
            return content, 0, 0

    async def chat_completion(self, model: str, system_prompt: str, user_prompt: str,
                              temperature: float = 0.7, max_tokens: int = 2000,
                              agent_role: str = None, round_index: int = None,
                              decision_type: str = None, agent_context: Dict[str, Any] = None,
                              response_format: Dict[str, str] = None):
        # agent_context is only used by OpenCodeClient, ignored here
        start_time = time.time()
        timestamp = datetime.now().isoformat()

        # Detect provider and model type for logging
        provider = self._detect_provider(model)
        model_short = model.split('.')[-1] if '.' in model else model.split('/')[-1]
        model_short = model_short.split('-v1')[0] if '-v1' in model_short else model_short
        
        # Minimal logging
        if agent_role and decision_type:
            print(f"☁️ [Bedrock:{provider}/{model_short}] [{agent_role}] {decision_type}")

        # Build request body
        body = self._build_request_body(model, system_prompt, user_prompt, temperature, max_tokens)

        async with self.semaphore:
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    # Bedrock invoke_model is synchronous, run in thread pool
                    response = await asyncio.to_thread(
                        self.bedrock.invoke_model,
                        modelId=model,
                        body=json.dumps(body)
                    )

                    # Parse response
                    response_body = json.loads(response["body"].read())

                    # Extract content and usage using provider-specific parsing
                    content, input_tokens, output_tokens = self._parse_response(model, response_body)

                    # Calculate cost using centralized logic
                    cost = calculate_cost(model, input_tokens, output_tokens)

                    inference_time = time.time() - start_time

                    # Update totals
                    self.total_calls += 1
                    self.total_cost += cost
                    self.total_input_tokens += input_tokens
                    self.total_output_tokens += output_tokens
                    self.total_inference_time += inference_time

                    # Save metrics
                    metrics = {
                        "timestamp": timestamp,
                        "model": model,
                        "provider": "bedrock",
                        "region": self.region_name,
                        "inference_time_seconds": round(inference_time, 3),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "cost_usd": round(cost, 6),
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "call_number": self.total_calls,
                        "cumulative_cost": round(self.total_cost, 6),
                        "agent_role": agent_role,
                        "round_index": round_index,
                        "decision_type": decision_type
                    }

                    # Log metrics to file
                    with open("llm_inference_metrics.json", "a") as f:
                        f.write(json.dumps(metrics) + "\n")

                    if self.logger:
                        self.logger.log(f"[BEDROCK INFERENCE] {json.dumps(metrics, indent=2)}")

                    # Beer-Game specific cost aggregation (with tokens)
                    run_id = os.getenv("MITBG_RUN_ID")
                    try:
                        if run_id and "cost_usd" in metrics:
                            from cost_logger_mitb_game import add_cost as _bg_add_cost
                            _bg_add_cost(run_id, metrics["cost_usd"], 
                                        metrics.get("input_tokens", 0), 
                                        metrics.get("output_tokens", 0))
                    except Exception:
                        pass  # fail-safe; cost logging should never crash the main call

                    return content

                except Exception as e:
                    if "ThrottlingException" in str(e) or "TooManyRequestsException" in str(e):
                        if attempt < max_retries - 1:
                            wait_time = (2 ** attempt) + 1
                            print(f"⏳ Bedrock throttled, waiting {wait_time}s (attempt {attempt+1}/{max_retries})")
                            await asyncio.sleep(wait_time)
                            continue
                    if attempt < max_retries - 1:
                        wait_time = (2 ** attempt) + 1
                        print(f"⚠️ Bedrock error: {e}, retrying in {wait_time}s (attempt {attempt+1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                    else:
                        raise Exception(f"Bedrock API error after {max_retries} retries: {e}")

            raise Exception(f"Bedrock failed after {max_retries} retries")

    def get_session_summary(self):
        """Return session summary compatible with other clients."""
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0
            }

        avg_inference_time = self.total_inference_time / self.total_calls
        avg_cost_per_call = self.total_cost / self.total_calls

        return {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference_time, 3),
            "average_cost_per_call_usd": round(avg_cost_per_call, 6),
            "provider": "bedrock",
            "region": self.region_name
        }

# -----------------------------
# OpenCode Client (CLI-based with sub-agents)
# -----------------------------

def transform_model_id_for_opencode(model_id: str) -> str:
    """
    Transform Bedrock model ID to OpenCode format.

    OpenCode expects: amazon-bedrock/anthropic.claude-...
    Direct Bedrock API uses: us.anthropic.claude-...

    This function:
    1. Removes "us." prefix (OpenCode doesn't use region prefixes)
    2. Adds "amazon-bedrock/" prefix if not present
    3. Handles both Anthropic and Meta models

    Examples:
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
          -> "amazon-bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0"
        "us.meta.llama3-3-70b-instruct-v1:0"
          -> "amazon-bedrock/meta.llama3-3-70b-instruct-v1:0"
        "amazon-bedrock/anthropic.claude-3-5-haiku-20241022-v1:0"
          -> "amazon-bedrock/anthropic.claude-3-5-haiku-20241022-v1:0" (unchanged)
        "amazon-bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
          -> "amazon-bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0" (us. stripped)
    """
    # If already has amazon-bedrock/ prefix, still strip "us." from the model part
    if model_id.startswith("amazon-bedrock/"):
        core = model_id[len("amazon-bedrock/"):]
        if core.startswith("us."):
            core = core[3:]
        return f"amazon-bedrock/{core}"

    # If it's a non-Bedrock model (e.g., openai/gpt-4), return as-is
    if "/" in model_id and not model_id.startswith("us."):
        return model_id

    # Remove "us." prefix if present
    if model_id.startswith("us."):
        model_id = model_id[3:]  # Remove "us."

    # Add amazon-bedrock/ prefix
    return f"amazon-bedrock/{model_id}"

class OpenCodeClient:
    """
    Async wrapper for OpenCode CLI with Beer Game sub-agents.
    
    This client uses OpenCode's sub-agent system for decision decomposition:
    - order-behavior-analyzer: Analyzes past order patterns
    - inventory-forecaster: Forecasts demand and inventory needs  
    - profit-calculator: Calculates optimal order quantity
    - communication-handler: Generates communication messages
    
    Token and Cost Tracking:
    ----------------------
    This client extracts ACTUAL token counts and costs from OpenCode's NDJSON API response,
    not estimates. When using --format json, OpenCode returns newline-delimited JSON events:
    
    Event types:
    - step_start: {"type": "step_start", "sessionID": "...", ...}
    - text: {"type": "text", "part": {"text": "..."}, ...}
    - step_finish: {
        "type": "step_finish",
        "sessionID": "...",
        "part": {
          "tokens": {
            "input": 1234,      # Actual input tokens
            "output": 567,      # Actual output tokens
            "reasoning": 89,    # Reasoning tokens (o1/o3 models)
            "cache": {
              "read": 100,      # Cache read tokens
              "write": 50       # Cache write tokens
            }
          },
          "cost": 123.45        # Cost in CENTS (divide by 100 for USD)
        }
      }
    
    The cost is calculated by OpenCode using the actual model pricing and includes:
    - Input tokens × model's input price
    - Output tokens × model's output price  
    - Reasoning tokens × model's output price (for reasoning models)
    - Cache read tokens × cache read price (if applicable)
    
    Fallback: If NDJSON parsing fails, falls back to word-count estimation (words × 1.3).
    """
    
    def __init__(self, logger=None, model: str = "openai/gpt-4o-mini"):
        # Transform model ID for OpenCode format (removes "us." prefix, adds "amazon-bedrock/" prefix)
        self.model = transform_model_id_for_opencode(model)
        self.logger = logger

        # Detect provider from model prefix
        # NOTE: check openrouter first — an "openrouter/anthropic/claude-..." id also
        # contains no bedrock/gemini marker, but be explicit and order it before the others.
        self.is_openrouter = self.model.startswith("openrouter/")
        self.is_bedrock = (not self.is_openrouter) and (
            self.model.startswith("amazon-bedrock/") or "bedrock" in self.model.lower())
        self.is_gemini = (not self.is_openrouter) and (
            self.model.startswith("google/") or "gemini" in self.model.lower())

        if self.is_openrouter:
            # OpenRouter provider (OpenCode has built-in support via models.dev).
            # Model id form: openrouter/<vendor>/<model>, e.g.
            #   openrouter/anthropic/claude-sonnet-4.5
            self.api_key = os.getenv("OPENROUTER_API_KEY")
            if not self.api_key:
                raise EnvironmentError("OPENROUTER_API_KEY environment variable not set for OpenCode+OpenRouter")
            # Export for the OpenCode subprocess (it reads OPENROUTER_API_KEY from env).
            if "OPENROUTER_API_KEY" not in os.environ:
                os.environ["OPENROUTER_API_KEY"] = self.api_key
            print(f"   ✅ OpenRouter API key available ({self.api_key[:12]}***)")
            print(f"🔧 OpenCode using OpenRouter provider")
        elif self.is_bedrock:
            # For Bedrock, verify AWS credentials exist using boto3 (same as BedrockClaudeClient)
            # boto3 automatically checks ~/.aws/credentials, ~/.aws/config, SSO, env vars, etc.
            try:
                import boto3
                from botocore.exceptions import NoCredentialsError, ClientError
                # Try to get credentials - this checks all credential sources
                session = boto3.Session()
                credentials = session.get_credentials()
                if credentials is None:
                    raise EnvironmentError(
                        "No AWS credentials found for Bedrock. Configure via:\n"
                        "  - AWS CLI: aws configure\n"
                        "  - SSO: aws sso login\n"
                        "  - Environment: AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY\n"
                        "  - Or: AWS_PROFILE"
                    )
                region = session.region_name or os.getenv("AWS_REGION", "us-east-1")

                # CRITICAL: Export boto3 credentials to environment for OpenCode subprocess
                # OpenCode runs as subprocess and needs AWS_* env vars
                if credentials:
                    os.environ["AWS_ACCESS_KEY_ID"] = credentials.access_key
                    os.environ["AWS_SECRET_ACCESS_KEY"] = credentials.secret_key
                    if credentials.token:  # For temporary credentials (SSO, etc.)
                        os.environ["AWS_SESSION_TOKEN"] = credentials.token
                    print(f"   ✅ AWS credentials exported to environment ({credentials.access_key[:8]}***)")

                # Ensure AWS_REGION is set
                if "AWS_REGION" not in os.environ:
                    os.environ["AWS_REGION"] = region

                print(f"🔧 OpenCode using AWS Bedrock (region: {region})")
            except ImportError:
                print("⚠️ boto3 not available - trusting OpenCode to handle AWS credentials")
            self.api_key = None  # Not needed for Bedrock
        elif self.is_gemini:
            # For Gemini/Google provider, require GEMINI_API_KEY
            self.api_key = os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise EnvironmentError("GEMINI_API_KEY environment variable not set for OpenCode+Gemini")
            if "GEMINI_API_KEY" not in os.environ:
                os.environ["GEMINI_API_KEY"] = self.api_key
            # OpenCode needs both: config uses GOOGLE_API_KEY, SDK uses GOOGLE_GENERATIVE_AI_API_KEY
            os.environ["GOOGLE_GENERATIVE_AI_API_KEY"] = self.api_key
            os.environ["GOOGLE_API_KEY"] = self.api_key
            print(f"   ✅ Gemini API key available ({self.api_key[:10]}***)")
            print(f"🔧 OpenCode using Google Gemini provider")
        else:
            # For OpenAI/other providers, require API key
            self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise EnvironmentError("OPENAI_API_KEY environment variable not set for OpenCode")

            # CRITICAL: Ensure OPENAI_API_KEY is in os.environ for subprocess
            if "OPENAI_API_KEY" not in os.environ:
                os.environ["OPENAI_API_KEY"] = self.api_key
            print(f"   ✅ OpenAI API key available ({self.api_key[:10]}***)")
            print(f"🔧 OpenCode using OpenAI provider")
        
        # Find opencode binary
        self.opencode_bin = os.path.expanduser("~/.opencode/bin/opencode")
        if not os.path.exists(self.opencode_bin):
            import subprocess
            result = subprocess.run(["which", "opencode"], capture_output=True, text=True)
            if result.returncode == 0:
                self.opencode_bin = result.stdout.strip()
            else:
                raise FileNotFoundError(
                    "OpenCode not found. Install it with: curl -fsSL https://opencode.ai/install | bash"
                )
        
        self.semaphore = asyncio.Semaphore(1)  # Serialize OpenCode calls (prevents race conditions)

        # Accounting
        self.total_calls = 0
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_inference_time = 0.0

        # Success/Failure tracking for diagnostics
        self.successful_api_calls = 0  # Calls with real token data
        self.estimated_calls = 0  # Calls that fell back to estimation
        self.fatal_errors = 0  # Non-zero return codes
        self.recoverable_errors = 0  # Zero return code but no token data

        print(f"🔧 OpenCode client initialized (model: {self.model})")

        # Warn if using Llama model (known incompatibility)
        if "llama" in self.model.lower():
            print(f"⚠️  WARNING: Llama models don't support tool use in streaming mode")
            print(f"⚠️  OpenCode requires tool use - Llama models will likely fail")
            print(f"⚠️  Recommend using Claude models (Sonnet/Haiku) for OpenCode")
    
    async def chat_completion(self, model: str, system_prompt: str, user_prompt: str,
                              temperature: float = 0.7, max_tokens: int = 2000,
                              agent_role: str = None, round_index: int = None,
                              decision_type: str = None, agent_context: Dict[str, Any] = None,
                              response_format: Dict[str, str] = None):
        """
        Execute a chat completion via OpenCode CLI.
        
        Routes to appropriate sub-agents based on decision_type:
        - order_decision / decision_prompt: Uses orchestrated 3-agent pipeline
        - communication: Uses communication-handler sub-agent
        - Other: Direct OpenCode call
        
        Args:
            agent_context: Optional dict with actual agent data to pass to sub-agents.
                           If provided, bypasses unreliable regex extraction.
                           Should contain: inventory, backlog, current_balance, 
                           downstream_orders_history, profit_history, balance_history, etc.
        """
        import subprocess
        import tempfile

        # Transform model parameter if provided (ensure OpenCode format)
        if model:
            model = transform_model_id_for_opencode(model)

        start_time = time.time()

        # Detailed logging for OpenCode calls
        if agent_role and decision_type:
            print(f"🔧 [OpenCode] {agent_role} → {decision_type} (model: {model or self.model})")
        
        # Store context for logging
        context_used = agent_context or {}
        
        # Build the prompt based on decision type and log sub-agents being used
        # Check for communication history in context
        has_comm = agent_context and len(agent_context.get('communication_history', [])) > 0
        
        # SIMPLIFIED: Use direct prompts instead of sub-agent orchestration
        # Sub-agents (@order-behavior-analyzer, etc.) aren't registered in OpenCode
        # OpenCode tries to invoke them as Task agents and fails/times out
        print(f"   🤖 OpenCode: Direct reasoning (no custom sub-agents)")

        if agent_context:
            print(f"   ✅ Using actual agent data: inv={agent_context.get('inventory')}, backlog={agent_context.get('backlog')}, balance=${agent_context.get('current_balance')}")

        # Use simple prompt combination (like working opencode_integration.py)
        orchestrator_prompt = f"{system_prompt}\n\n{user_prompt}"
        
        # Create temp directory for OpenCode
        with tempfile.TemporaryDirectory(prefix="opencode_beer_") as tmpdir:
            # Build command - use stdin for prompt to avoid command-line length/encoding issues
            # Use --format json to get structured output with token/cost metadata
            final_model = model or self.model
            command = [
                self.opencode_bin,
                "run",
                "-m", final_model,
                "--format", "json",  # Get JSON output with cost/token data
                "-"  # Read from stdin
            ]

            # DEBUG: Log exact command and model
            print(f"   🔍 DEBUG: OpenCode binary: {self.opencode_bin}")
            print(f"   🔍 DEBUG: Model to use: {final_model}")
            print(f"   🔍 DEBUG: Full command: {' '.join(command)}")
            print(f"   🔍 DEBUG: Working dir: {tmpdir}")
            print(f"   🔍 DEBUG: Prompt length: {len(orchestrator_prompt)} chars")

            # Save prompt to temp file for inspection
            prompt_debug_file = f"/tmp/opencode_prompt_{agent_role}_{round_index}.txt"
            with open(prompt_debug_file, 'w') as f:
                f.write(orchestrator_prompt)
            print(f"   🔍 DEBUG: Prompt saved to: {prompt_debug_file}")

            # Retry configuration (matching OpenAI/Bedrock pattern)
            max_retries = 3
            retry_delays = [5, 10, 20]  # Exponential backoff in seconds
            last_error = None

            for attempt in range(max_retries):
                try:
                    async with self.semaphore:
                        # Run OpenCode CLI with prompt piped via stdin
                        # Based on working opencode_integration.py approach
                        # NOTE: Use os.environ directly (not .copy()), no cwd parameter
                        result = await asyncio.to_thread(
                            subprocess.run,
                            command,
                            capture_output=True,
                            text=True,
                            timeout=90,  # Fail fast on hangs; retries recover in ~25s
                            env=os.environ,  # Direct reference (like working implementation)
                            input=orchestrator_prompt
                        )

                    raw_output = result.stdout.strip() if result.stdout else ""

                    inference_time = time.time() - start_time

                    # Extract actual token and cost data from OpenCode's NDJSON response
                    content = ""
                    call_input_tokens = 0
                    call_output_tokens = 0
                    call_cost = 0.0
                    session_id = None

                    # OpenCode with --format json returns newline-delimited JSON (NDJSON)
                    # Parse each line to extract: text content, tokens, cost, session_id
                    # Enhanced logging for diagnostics
                    events_found = []
                    parsing_errors = []
                    error_message = None

                    try:
                        text_parts = []
                        for line_num, line in enumerate(raw_output.split('\n'), 1):
                            if not line.strip():
                                continue
                            try:
                                event = json.loads(line)
                                event_type = event.get("type", "")
                                events_found.append(event_type)

                                # Extract session ID from any event
                                if not session_id:
                                    session_id = event.get("sessionID")

                                # Extract text content from "text" events
                                if event_type == "text":
                                    part = event.get("part", {})
                                    text_parts.append(part.get("text", ""))

                                # Extract ERROR details from "error" events
                                elif event_type == "error":
                                    error_data = event.get("error", {})
                                    error_name = error_data.get("name", "Unknown")
                                    error_details = error_data.get("data", {})
                                    error_message = error_details.get("message", str(error_data))
                                    print(f"   🔴 OpenCode returned ERROR event:")
                                    print(f"       Error name: {error_name}")
                                    print(f"       Error message: {error_message}")
                                    print(f"       Full error data: {json.dumps(error_data, indent=2)}")

                                # Extract tokens and cost from "step_finish" event
                                elif event_type == "step_finish":
                                    part = event.get("part", {})
                                    tokens_info = part.get("tokens", {})

                                    call_input_tokens = tokens_info.get("input", 0)
                                    call_output_tokens = tokens_info.get("output", 0)
                                    reasoning_tokens = tokens_info.get("reasoning", 0)
                                    cache_tokens = tokens_info.get("cache", {})
                                    cache_read = cache_tokens.get("read", 0) if isinstance(cache_tokens, dict) else 0

                                    # Add reasoning tokens to output count
                                    call_output_tokens += reasoning_tokens
                                    # Note: cache_read tokens are already included in input by OpenCode

                                    # Cost is in cents, convert to dollars
                                    call_cost = part.get("cost", 0) / 100.0

                            except json.JSONDecodeError as jde:
                                # Not valid JSON, might be raw text
                                parsing_errors.append(f"Line {line_num}: {str(jde)[:50]}")
                                text_parts.append(line)

                        # Combine all text parts
                        content = "".join(text_parts)

                        # Check if we got an error event
                        if error_message:
                            raise RuntimeError(f"OpenCode API error: {error_message}")

                        # Enhanced logging for successful token extraction
                        if call_input_tokens > 0 or call_output_tokens > 0:
                            print(f"   💰 Actual usage: {call_input_tokens:,} in, {call_output_tokens:,} out, ${call_cost:.6f}")
                            print(f"   ✅ Token data source: OpenCode API (session: {session_id[:20] if session_id else 'None'}...)")
                            self.successful_api_calls += 1  # Track success
                        else:
                            # No token data found - provide detailed diagnostics
                            error_details = {
                                "return_code": result.returncode,
                                "events_received": events_found,
                                "events_count": len(events_found),
                                "has_step_finish": "step_finish" in events_found,
                                "has_session_id": bool(session_id),
                                "stderr_preview": result.stderr[:200] if result.stderr else None,
                                "stdout_length": len(raw_output),
                                "parsing_errors": len(parsing_errors)
                            }

                            print(f"   ⚠️  DIAGNOSTIC: No token data found in OpenCode response")
                            print(f"       Return code: {error_details['return_code']}")
                            print(f"       Events received: {error_details['events_count']} ({', '.join(set(events_found)) if events_found else 'none'})")
                            print(f"       Has step_finish: {error_details['has_step_finish']}")
                            print(f"       Has session_id: {error_details['has_session_id']}")
                            print(f"       Output length: {error_details['stdout_length']} chars")
                            if parsing_errors:
                                print(f"       Parsing errors: {len(parsing_errors)}")
                            if result.stderr:
                                print(f"       stderr (FULL):\n{result.stderr}")
                                # Save full stderr to file
                                stderr_file = f"/tmp/opencode_stderr_{agent_role}_{round_index}.txt"
                                with open(stderr_file, 'w') as f:
                                    f.write(result.stderr)
                                print(f"       Full stderr saved to: {stderr_file}")

                            raise ValueError(f"No token data in response (events: {', '.join(set(events_found)) if events_found else 'none'})")

                    except Exception as e:
                        # On parsing error, raise exception to trigger retry
                        is_fatal = result.returncode != 0
                        error_severity = "FATAL" if is_fatal else "NON-FATAL"

                        error_msg = f"OpenCode parsing error - {error_severity} ({type(e).__name__}): {str(e)}"
                        print(f"   ⚠️  {error_msg}")

                        # Track error type
                        self.estimated_calls += 1
                        if is_fatal:
                            self.fatal_errors += 1
                        else:
                            self.recoverable_errors += 1

                        # Raise error to trigger retry
                        raise RuntimeError(error_msg) from e

                    # Check for non-zero return codes
                    if result.returncode != 0:
                        error_msg = result.stderr.strip() if result.stderr else "Unknown error"
                        error_text = f"OpenCode CLI error (return code {result.returncode}): {error_msg[:200]}"
                        print(f"   ⚠️  {error_text}")

                        # Raise error to trigger retry
                        raise RuntimeError(error_text)

                    # Log successful completion with timing
                    print(f"   ✅ {agent_role} completed in {inference_time:.1f}s")

                    # --- SubAgent Logging ---
                    # Parse response and log to SubAgentLogger for decision types
                    if decision_type in ["order_decision", "decision_prompt", "micro_step_action"]:
                        try:
                            parsed_response = safe_parse_json(content)
                            subagent_logger.log_subagent_call(
                                agent_role=agent_role or "Unknown",
                                round_index=round_index or 0,
                                decision_type=decision_type,
                                agent_context_passed=context_used,
                                orchestrator_prompt=orchestrator_prompt,
                                raw_response=content,
                                parsed_response=parsed_response,
                                sub_agent_outputs=parsed_response.get("sub_agent_outputs")
                            )

                            # Print validation results immediately
                            validation = subagent_logger._validate_data_integrity(context_used, parsed_response)
                            if not validation.get("passed", True):
                                print(f"   ⚠️ DATA INTEGRITY ISSUES DETECTED:")
                                for issue in validation.get("issues", []):
                                    print(f"      • {issue}")
                        except Exception as log_err:
                            print(f"   ⚠️ Failed to log sub-agent call: {log_err}")

                    # Update accounting with actual token counts and cost
                    self.total_calls += 1
                    self.total_input_tokens += call_input_tokens
                    self.total_output_tokens += call_output_tokens
                    self.total_inference_time += inference_time
                    self.total_cost += call_cost

                    # Log metrics with actual token counts and cost
                    metrics = {
                        "timestamp": datetime.now().isoformat(),
                        "model": model or self.model,
                        "provider": "opencode",
                        "inference_time_seconds": round(inference_time, 3),
                        "input_tokens": call_input_tokens,
                        "output_tokens": call_output_tokens,
                        "total_tokens": call_input_tokens + call_output_tokens,
                        "cost_usd": round(call_cost, 6),
                        "cost_source": "opencode_api" if session_id else "estimated",
                        "session_id": session_id,
                        "agent_role": agent_role,
                        "round_index": round_index,
                        "decision_type": decision_type
                    }

                    with open("llm_inference_metrics.json", "a") as f:
                        f.write(json.dumps(metrics) + "\n")

                    # Beer-Game cost aggregation (with actual token tracking)
                    run_id = os.getenv("MITBG_RUN_ID")
                    try:
                        if run_id:
                            from cost_logger_mitb_game import add_cost as _bg_add_cost
                            _bg_add_cost(run_id, call_cost, call_input_tokens, call_output_tokens)
                    except Exception:
                        pass

                    # Success! Return the content
                    return content

                except subprocess.TimeoutExpired as e:
                    last_error = e
                    error_msg = f"OpenCode timed out (90s) for {agent_role}"
                    print(f"   ❌ {error_msg}")

                    if attempt < max_retries - 1:
                        delay = retry_delays[attempt]
                        print(f"   🔄 Retry {attempt + 1}/{max_retries} in {delay}s...")
                        await asyncio.sleep(delay)
                        start_time = time.time()  # Reset timer for next attempt
                        continue
                    else:
                        print(f"   ❌ All {max_retries} retries exhausted")

                except RuntimeError as e:
                    last_error = e
                    error_msg = str(e)
                    print(f"   ❌ {error_msg}")

                    if attempt < max_retries - 1:
                        delay = retry_delays[attempt]
                        print(f"   🔄 Retry {attempt + 1}/{max_retries} in {delay}s...")
                        await asyncio.sleep(delay)
                        start_time = time.time()  # Reset timer for next attempt
                        continue
                    else:
                        print(f"   ❌ All {max_retries} retries exhausted")

                except Exception as e:
                    last_error = e
                    error_msg = f"Unexpected OpenCode error: {type(e).__name__}: {str(e)}"
                    print(f"   ❌ {error_msg}")

                    if attempt < max_retries - 1:
                        delay = retry_delays[attempt]
                        print(f"   🔄 Retry {attempt + 1}/{max_retries} in {delay}s...")
                        await asyncio.sleep(delay)
                        start_time = time.time()  # Reset timer for next attempt
                        continue
                    else:
                        print(f"   ❌ All {max_retries} retries exhausted")

            # If we get here, all retries failed - raise exception to terminate simulation
            error_context = f"Agent: {agent_role}, Round: {round_index}, Decision: {decision_type}"
            raise RuntimeError(
                f"OpenCode API failed after {max_retries} retries. {error_context}. "
                f"Last error: {last_error}"
            )
    
    def _build_decision_prompt(self, system_prompt: str, user_prompt: str, 
                               agent_role: str, round_index: int,
                               agent_context: Dict[str, Any] = None) -> str:
        """
        Build an orchestrated decision prompt using sub-agents.
        
        Args:
            agent_context: If provided, uses actual agent data instead of regex extraction.
                           This is the preferred approach to avoid hallucination issues.
        """
        # Import the orchestrator builder
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'opencode'))
            from beer_game_orchestrator import extract_agent_context_from_prompt, build_decision_orchestrator_prompt
            
            # PRIORITY: Use passed agent_context if available
            if agent_context:
                context = agent_context.copy()
                print(f"   📋 Using passed agent_context with {len(context)} fields")
            else:
                # Fallback to regex extraction (unreliable!)
                print(f"   ⚠️ Falling back to regex extraction - this may cause data issues!")
                context = extract_agent_context_from_prompt(system_prompt, user_prompt)
            
            # Set defaults for missing values (these should rarely be needed if agent_context is passed)
            context.setdefault('role_name', agent_role or 'Agent')
            context.setdefault('inventory', 100)
            context.setdefault('backlog', 0)
            context.setdefault('pipeline_inventory', 0)
            context.setdefault('current_balance', 1000.0)
            context.setdefault('downstream_orders_history', [0])
            context.setdefault('profit_history', [])
            context.setdefault('balance_history', [])
            context.setdefault('shipments_in_transit', {0: 0, 1: 0})
            context.setdefault('orders_in_transit', {0: 0, 1: 0})
            context.setdefault('last_order_placed', 0)
            context.setdefault('selling_price', 5.0)
            context.setdefault('unit_cost', 2.5)
            context.setdefault('holding_cost', 0.0)  # Fixed: actual default is 0.0
            context.setdefault('backlog_cost', 2.5)  # Fixed: actual default is 2.5
            context.setdefault('round_index', round_index or 0)
            
            return build_decision_orchestrator_prompt(**context)
        except Exception as e:
            # Fallback: use the original prompts directly
            print(f"⚠️ Could not build orchestrator prompt: {e}")
            return f"{system_prompt}\n\n{user_prompt}"
    
    def _build_communication_prompt(self, system_prompt: str, user_prompt: str,
                                    agent_role: str, round_index: int,
                                    agent_context: Dict[str, Any] = None) -> str:
        """Build a communication prompt using the communication-handler sub-agent."""
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'opencode'))
            from beer_game_orchestrator import extract_agent_context_from_prompt, build_communication_orchestrator_prompt
            
            # PRIORITY: Use passed agent_context if available
            if agent_context:
                context = agent_context.copy()
            else:
                context = extract_agent_context_from_prompt(system_prompt, user_prompt)
            
            # Set defaults
            context.setdefault('role_name', agent_role or 'Agent')
            context.setdefault('inventory', 100)
            context.setdefault('backlog', 0)
            context.setdefault('pipeline_inventory', 0)
            context.setdefault('current_balance', 1000.0)
            context.setdefault('profit_history', [])
            context.setdefault('last_order_placed', 0)
            context.setdefault('last_profit', 0.0)
            context.setdefault('message_history', [])
            context.setdefault('other_agent_roles', ['Retailer', 'Wholesaler', 'Distributor', 'Factory'])
            context.setdefault('round_index', round_index or 0)
            context.setdefault('selling_price', 5.0)
            context.setdefault('unit_cost', 2.5)
            context.setdefault('holding_cost', 0.5)
            context.setdefault('backlog_cost', 1.0)
            
            return build_communication_orchestrator_prompt(**context)
        except Exception as e:
            print(f"⚠️ Could not build communication prompt: {e}")
            return f"{system_prompt}\n\n{user_prompt}"
    
    # _generate_fallback_response REMOVED — scientific integrity requires
    # all LLM failures to crash the run, never silently substitute fake data.
    
    def get_session_summary(self):
        """Return session summary compatible with other clients."""
        if self.total_calls == 0:
            return {
                "total_calls": 0,
                "total_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_inference_time_seconds": 0.0,
                "average_inference_time_seconds": 0.0,
                "average_cost_per_call_usd": 0.0
            }
        
        avg_inference_time = self.total_inference_time / self.total_calls
        avg_cost_per_call = self.total_cost / self.total_calls

        # Calculate success rate
        success_rate = (self.successful_api_calls / self.total_calls * 100) if self.total_calls > 0 else 0

        return {
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_inference_time_seconds": round(self.total_inference_time, 3),
            "average_inference_time_seconds": round(avg_inference_time, 3),
            "average_cost_per_call_usd": round(avg_cost_per_call, 6),
            "provider": "opencode",
            # Enhanced diagnostics
            "successful_api_calls": self.successful_api_calls,
            "estimated_calls": self.estimated_calls,
            "fatal_errors": self.fatal_errors,
            "recoverable_errors": self.recoverable_errors,
            "success_rate_percent": round(success_rate, 1)
        }


# -----------------------------
# Gemini Client (OpenAI-compatible)
# -----------------------------
class GeminiLLMClient(OpenAILLMClient):
    """
    Google Gemini via its OpenAI-compatible REST endpoint.

    Requires: GEMINI_API_KEY environment variable.
    Endpoint:  https://generativelanguage.googleapis.com/v1beta/openai
    Typical models: gemini-2.0-flash, gemini-1.5-flash, gemini-1.5-pro

    The Gemini OpenAI-compatible API accepts the same request/response format
    as the OpenAI chat-completions endpoint, so OpenAILLMClient's logic is
    reused without any modification.
    """
    def __init__(self, logger=None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable not set. "
                "Get a key at https://aistudio.google.com/app/apikey"
            )
        base_url = os.getenv(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai"
        )
        super().__init__(logger=logger, api_key=api_key, base_url=base_url)
        print(f"🔷 Gemini client initialized (endpoint: {self.endpoint})")


# -----------------------------
# Ollama Client (OpenAI-compatible)
# -----------------------------
class OllamaLLMClient(OpenAILLMClient):
    """
    Local Ollama via its OpenAI-compatible REST endpoint.

    No API key required (uses placeholder "ollama").
    Default endpoint: http://localhost:11434/v1
    In Docker set OLLAMA_BASE_URL=http://host.docker.internal:11434/v1

    Typical models: llama3.2:3b, llama3.2, mistral:7b, phi3:mini
    Note: small models (<7B) may produce malformed JSON — retry logic helps.
    """
    def __init__(self, logger=None):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        # Ollama accepts any non-empty Bearer token
        super().__init__(logger=logger, api_key="ollama", base_url=base_url)
        print(f"🦙 Ollama client initialized (endpoint: {self.endpoint})")


# -----------------------------
# OpenRouter Client (OpenAI-compatible)
# -----------------------------
class OpenRouterLLMClient(OpenAILLMClient):
    """
    OpenRouter via its OpenAI-compatible REST endpoint.

    OpenRouter aggregates many providers behind one OpenAI-style chat-completions
    API, so OpenAILLMClient's request/response logic is reused unchanged.

    Requires: OPENROUTER_API_KEY environment variable.
    Endpoint:  https://openrouter.ai/api/v1
    Model ids use the "vendor/model" form, e.g.:
        openai/gpt-4.1-mini
        openai/gpt-5.2
        google/gemini-3-flash-preview
        anthropic/claude-sonnet-4.5
    Pass the full id via --model_name (it is NOT run through resolve_model_alias).

    Optional attribution headers (OpenRouter ranking, harmless if unset):
        OPENROUTER_REFERRER, OPENROUTER_TITLE
    """
    def __init__(self, logger=None):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY environment variable not set. "
                "Get a key at https://openrouter.ai/keys"
            )
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        super().__init__(logger=logger, api_key=api_key, base_url=base_url)
        # Optional OpenRouter attribution headers, merged into every request.
        self.extra_headers = {}
        ref = os.getenv("OPENROUTER_REFERRER")
        title = os.getenv("OPENROUTER_TITLE")
        if ref:
            self.extra_headers["HTTP-Referer"] = ref
        if title:
            self.extra_headers["X-Title"] = title
        print(f"🌐 OpenRouter client initialized (endpoint: {self.endpoint})")


# Map provider name to client constructor for easy switching
CLIENT_MAP = {
    "litellm": LiteLLMClient,
    "anthropic": AnthropicLLMClient,
    "bedrock": BedrockClaudeClient,
    "openai": OpenAILLMClient,
    "opencode": OpenCodeClient,
    "gemini": GeminiLLMClient,
    "ollama": OllamaLLMClient,
    "openrouter": OpenRouterLLMClient,
}

# Default client instance (LiteLLMClient). Can be overridden at runtime by execute script.
# Initialize as None to allow proper override
lite_client = None

def get_default_client():
    """Get the default client, initializing if needed."""
    global lite_client
    if lite_client is None:
        lite_client = LiteLLMClient()
    return lite_client           