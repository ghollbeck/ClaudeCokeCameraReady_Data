#!/usr/bin/env python3
"""
MIT Beer Game - Automated Configuration Runner
==============================================

Runs multiple configurations with different models:
- 5 models (Anthropic Claude Suite)
- 4 configurations (Standard, Communication, Orchestrator, OpenCode)
- 3 runs per configuration by default

Usage:
    python run_all_configurations.py
    python run_all_configurations.py --yes --models "Claude Sonnet 4.5,Claude Haiku 3" --configs "Standard,Orchestrator"
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from batch_group_readme import generate_batch_group_readme
import terminal_ui as tui

# Load .env so parent process has API keys for credential checks
try:
    from dotenv import load_dotenv
    for _env_path in [
        os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env"),
        os.path.join(os.path.dirname(__file__), "..", "deployment", ".env.beergame"),
        os.path.join(os.path.dirname(__file__), ".env"),
    ]:
        if os.path.exists(_env_path):
            load_dotenv(_env_path)
            break
except ImportError:
    pass  # dotenv not required — children load it themselves

# Propagate GEMINI_API_KEY → GOOGLE_API_KEY so OpenCode children inherit it
_gemini_key = os.environ.get("GEMINI_API_KEY", "")
if _gemini_key:
    os.environ.setdefault("GOOGLE_API_KEY", _gemini_key)
    os.environ.setdefault("GOOGLE_GENERATIVE_AI_API_KEY", _gemini_key)

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Models to test (Multi-provider suite)
MODELS = [
    {
        "name": "Claude Opus 4.5",
        "provider": "bedrock",
        "bedrock_alias": "bedrock-opus-4.5",
        "bedrock_id": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    },
    {
        "name": "Claude Sonnet 4.5",
        "provider": "bedrock",
        "bedrock_alias": "bedrock-sonnet-4.5",
        "bedrock_id": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    },
    {
        "name": "Claude Sonnet 4",
        "provider": "bedrock",
        "bedrock_alias": "bedrock-sonnet-4",
        "bedrock_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
    },
    {
        "name": "Claude Haiku 3.5",
        "provider": "bedrock",
        "bedrock_alias": "bedrock-haiku-3.5",
        "bedrock_id": "anthropic.claude-3-5-haiku-20241022-v1:0",
    },
    {
        "name": "Claude Haiku 3",
        "provider": "bedrock",
        "bedrock_alias": "bedrock-haiku-3",
        "bedrock_id": "anthropic.claude-3-haiku-20240307-v1:0",
    },
    {
        "name": "GPT-4o-mini",
        "provider": "openai",
        "openai_model": "gpt-4o-mini",
    },
    {
        "name": "GPT-4.1-mini",
        "provider": "openai",
        "openai_model": "gpt-4.1-mini",
    },
    {
        "name": "GPT-5.2",
        "provider": "openai",
        "openai_model": "gpt-5.2",
    },
    # Llama 3.3 70B removed: OpenCode incompatible (no tool-use protocol),
    # Bedrock Converse API requires inference profile ARN, raw invoke_model
    # works but OpenCode hangs. Not worth the complexity for the paper.
    {
        "name": "GPT-OSS-120B",
        "provider": "bedrock",
        "bedrock_alias": "gpt-oss",
        "bedrock_id": "openai.gpt-oss-120b-1:0",
    },
    {
        "name": "Gemini 3.0 Flash",
        "provider": "gemini",
        "gemini_model": "gemini-3-flash-preview",
    },
]

# Configurations
CONFIGURATIONS = [
    {
        "name": "Standard",
        "description": "No comms, no orchestrator, no decomp",
        "params": [
            "--holding_cost_per_unit", "1",
        ],
        "provider": "bedrock",
    },
    {
        "name": "Communication",
        "description": "Comms round=1, no orchestrator, no decomp",
        "params": [
            "--enable_communication",
            "--communication_rounds", "1",
            "--holding_cost_per_unit", "1",
        ],
        "provider": "bedrock",
    },
    {
        "name": "Orchestrator",
        "description": "Comms round=1, orchestrator (advice mode), no decomp",
        "params": [
            "--enable_communication",
            "--communication_rounds", "1",
            "--enable_orchestrator",
            "--holding_cost_per_unit", "1",
        ],
        "provider": "bedrock",
    },
    {
        "name": "OpenCode",
        "description": "Comms round=1, no orchestrator, decomp with OpenCode",
        "params": [
            "--enable_communication",
            "--communication_rounds", "1",
            "--holding_cost_per_unit", "1",
        ],
        "provider": "opencode",
    },
]

DEFAULT_NUM_ROUNDS = 50
DEFAULT_TEMPERATURE = 0.0
DEFAULT_RUNS_PER_CONFIG = 3
RUNNER_STATUS_PATH = Path(__file__).resolve().parent.parent / "deployment" / "runtime" / "runner_status.json"
OPENCODE_HAIKU3_UNSUPPORTED_CORE = "anthropic.claude-3-haiku-20240307-v1:0"
OPENCODE_HAIKU35_FALLBACK_CORE = "anthropic.claude-3-5-haiku-20241022-v1:0"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def print_separator(char="=", length=80):
    """Print a visual separator."""
    print("\n" + char * length)


def print_header(text):
    """Print a formatted header."""
    print_separator("=")
    print(f"  {text}")
    print_separator("=")


def now_iso() -> str:
    """Return current timestamp in ISO format with seconds precision."""
    return datetime.datetime.now().isoformat(timespec="seconds")


def classify_error_text(text: str) -> str:
    """Map raw error output to high-level category for dashboard UX."""
    lowered = (text or "").lower()
    if any(token in lowered for token in ["rate limit", "throttl", "too many requests", "429"]):
        return "rate_limit"
    if any(
        token in lowered
        for token in [
            "access key",
            "secret access key",
            "credential",
            "unable to locate credentials",
            "invalidsignatureexception",
            "accessdenied",
            "permission denied",
            "unauthorized",
            "forbidden",
            "no .env file found",
        ]
    ):
        return "env_auth"
    if any(token in lowered for token in ["sigsegv", "segfault", "segmentation fault", "signal 11", "process_crash"]):
        return "process_crash"
    return "other"


def write_runner_status(payload: dict) -> None:
    RUNNER_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNNER_STATUS_PATH.write_text(json.dumps(payload, indent=2))


def slot_status_path(slot_id: int) -> Path:
    """Return path for a per-slot status file."""
    return RUNNER_STATUS_PATH.parent / f"runner_status_{slot_id}.json"


def init_slot_status(slot_id: int, model_name: str, config_name: str, num_rounds: int) -> Path:
    """Pre-create a per-slot status file so the child process can update it."""
    path = slot_status_path(slot_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "slot_id": slot_id,
        "status": "running",
        "model": model_name,
        "config": config_name,
        "current_round": 0,
        "total_rounds": num_rounds,
        "round_cost": 0.0,
        "started_at": now_iso(),
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def update_slot_status(slot_id: int, **updates) -> None:
    """Update fields in a per-slot status file."""
    path = slot_status_path(slot_id)
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text())
        data.update(updates)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.rename(path)
    except (json.JSONDecodeError, OSError):
        pass


def cleanup_slot_files(num_slots: int) -> None:
    """Remove per-slot status files after batch completion."""
    for i in range(num_slots):
        path = slot_status_path(i)
        if path.exists():
            path.unlink(missing_ok=True)


def parse_csv_arg(raw):
    """Parse comma-separated values into a normalized list."""
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_json_input(raw_json: str, file_path: str):
    """Parse JSON from inline string or file path."""
    if raw_json and file_path:
        raise ValueError("Provide either JSON string or file path, not both.")
    if file_path:
        path = Path(file_path)
        if not path.exists():
            raise ValueError(f"JSON file not found: {file_path}")
        return json.loads(path.read_text())
    if raw_json:
        return json.loads(raw_json)
    return None


def to_cli_value(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    return str(value)


def append_overrides_to_cmd(cmd: list[str], overrides: dict):
    """Append executeMITBeerGame flags from a plain dict."""
    for key, value in overrides.items():
        if key in {
            "provider",
            "model",
            "model_name",
            "anthropic_model",
            "bedrock_model",
            "opencode_model",
            "num_rounds",
            "temperature",
        }:
            continue
        flag = f"--{key}"
        cast_value = to_cli_value(value)
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
            continue
        if cast_value is None:
            continue
        if cast_value == "":
            continue
        cmd.extend([flag, cast_value])


def validate_matrix_row(row: dict, global_overrides: dict):
    provider = row.get("provider")
    model = row.get("model")
    if not provider or not model:
        return "Each matrix row must include provider and model."
    merged_overrides = {}
    merged_overrides.update(global_overrides or {})
    merged_overrides.update(row.get("overrides", {}) or {})
    agent_type = merged_overrides.get("agent_type")
    if provider == "opencode" and agent_type == "enhanced_decomposed":
        return "provider=opencode cannot be used with agent_type=enhanced_decomposed."
    return None


def resolve_opencode_model(model_value: str):
    """
    Guardrail for OpenCode+Bedrock model compatibility.

    Some Bedrock models (notably Claude Haiku 3 / 20240307) can fail in OpenCode
    with AccessDenied/unsupported prompt caching errors. We remap that model to
    Claude Haiku 3.5 to avoid a hard batch failure.
    """
    original = (model_value or "").strip()
    if not original:
        return original, None

    has_prefix = original.startswith("amazon-bedrock/")
    core = original[len("amazon-bedrock/"):] if has_prefix else original
    normalized_core = core[3:] if core.startswith("us.") else core

    if normalized_core == OPENCODE_HAIKU3_UNSUPPORTED_CORE:
        remapped_core = OPENCODE_HAIKU35_FALLBACK_CORE
        remapped = f"amazon-bedrock/{remapped_core}" if has_prefix else remapped_core
        warning = (
            f"OpenCode model guardrail: '{original}' is known to fail on Bedrock "
            f"(unsupported/prompt-caching AccessDenied). Remapping to '{remapped}'."
        )
        return remapped, warning

    return original, None


def has_aws_credentials() -> bool:
    """
    Minimal credential preflight for Bedrock/OpenCode-on-Bedrock runs.
    """
    key_id = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
    profile = os.environ.get("AWS_PROFILE", "").strip()
    return bool((key_id and secret) or profile)


def has_credentials_for_provider(provider: str) -> bool:
    """Check whether the required credentials for a given provider are present."""
    provider = (provider or "").strip().lower()
    if provider == "bedrock":
        return has_aws_credentials()
    if provider == "opencode":
        # OpenCode can use AWS Bedrock, OpenAI, or Gemini — any credential set suffices
        return (has_aws_credentials()
                or bool(os.environ.get("OPENAI_API_KEY", "").strip())
                or bool(os.environ.get("GEMINI_API_KEY", "").strip()))
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    if provider == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if provider == "ollama":
        # Ollama requires no API key — but we can optionally check connectivity
        return True  # always attempt; connectivity errors surface during run
    # litellm and unknown providers — assume credentials are handled externally
    return True


def providers_require_aws(use_matrix: bool, matrix_rows, configurations) -> bool:
    if use_matrix:
        return any((row.get("provider") or "").strip() in {"bedrock", "opencode"} for row in (matrix_rows or []))
    return any((cfg.get("provider") or "").strip() in {"bedrock", "opencode"} for cfg in (configurations or []))


def parse_args():
    """Parse CLI args while keeping defaults backwards compatible."""
    parser = argparse.ArgumentParser(
        description="Run MIT Beer Game batch configurations with optional filtering and automation."
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated model names from the execution plan.",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default="",
        help="Comma-separated configuration names from the execution plan.",
    )
    parser.add_argument(
        "--runs-per-config",
        type=int,
        default=DEFAULT_RUNS_PER_CONFIG,
        help=f"Runs per model/config pair (default: {DEFAULT_RUNS_PER_CONFIG}).",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=DEFAULT_NUM_ROUNDS,
        help=f"Rounds for executeMITBeerGame.py (default: {DEFAULT_NUM_ROUNDS}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperature for executeMITBeerGame.py (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--initial_balance",
        type=float,
        default=None,
        help="Starting balance for each agent (passed to executeMITBeerGame.py).",
    )
    parser.add_argument(
        "--initial_inventory",
        type=int,
        default=None,
        help="Starting inventory for each agent (passed to executeMITBeerGame.py).",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=5.0,
        help="Pause between runs to reduce rate-limit bursts (default: 5). Ignored when --parallel-runs > 1.",
    )
    parser.add_argument(
        "--parallel-runs",
        type=int,
        default=1,
        help="Number of simulation runs to execute in parallel (default: 1, sequential).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="In parallel mode, print child output to terminal instead of capturing to log files. Output will interleave between threads.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved commands without executing simulations.",
    )
    parser.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Stop the batch after the first failed run.",
    )
    parser.add_argument(
        "--skip-missing-creds",
        action="store_true",
        help=(
            "In matrix mode, skip rows whose provider requires credentials that are "
            "not present (e.g. AWS for bedrock/opencode, OPENAI_API_KEY for openai) "
            "instead of aborting the entire batch. Useful for multi-provider smoke runs "
            "where not all provider credentials may be available."
        ),
    )
    parser.add_argument(
        "--batch-id",
        type=str,
        default="",
        help="Optional batch run identifier. If omitted, one is generated.",
    )
    parser.add_argument(
        "--batch-tag",
        type=str,
        default="",
        help="Optional tag to group runs (e.g. safety_tool_week1).",
    )
    parser.add_argument(
        "--batch-notes",
        type=str,
        default="",
        help="Optional free-form notes stored as batch metadata.",
    )
    parser.add_argument(
        "--matrix-json",
        type=str,
        default="",
        help="JSON string with provider/model rows for matrix mode.",
    )
    parser.add_argument(
        "--matrix-file",
        type=str,
        default="",
        help="Path to JSON file with provider/model rows for matrix mode.",
    )
    parser.add_argument(
        "--execute-overrides-json",
        type=str,
        default="",
        help="JSON string of executeMITBeerGame overrides applied to all matrix rows.",
    )
    parser.add_argument(
        "--execute-overrides-file",
        type=str,
        default="",
        help="Path to JSON file of executeMITBeerGame overrides applied to all matrix rows.",
    )
    return parser.parse_args()


def resolve_selection(args):
    """Apply CLI model/config filters."""
    model_filter = {name.lower() for name in parse_csv_arg(args.models)}
    config_filter = {name.lower() for name in parse_csv_arg(args.configs)}

    models = [
        model for model in MODELS
        if not model_filter or model["name"].lower() in model_filter
    ]
    configs = [
        config for config in CONFIGURATIONS
        if not config_filter or config["name"].lower() in config_filter
    ]
    return models, configs


def run_simulation(
    model,
    config,
    run_number,
    runs_per_config,
    total_runs,
    current_run,
    common_params,
    batch_context,
    dry_run=False,
    slot_id=None,
    parallel=False,
):
    """
    Run a single simulation with the specified parameters.

    When parallel=True:
      - Child stdout/stderr is captured to a log file instead of printing to terminal.
      - slot_id determines which runner_status_{slot_id}.json the child writes to.
    """
    if not parallel:
        tui.print_run_header(
            current_run=current_run,
            total_runs=total_runs,
            model_name=model['name'],
            config_name=config['name'],
            run_number=run_number,
            runs_per_config=runs_per_config,
            description=config['description'],
        )

    script_path = Path(__file__).parent / "executeMITBeerGame.py"
    cmd = [sys.executable, str(script_path)]
    cmd.extend(common_params)

    model_provider = model.get("provider", "bedrock")

    if config["provider"] == "opencode":
        if model_provider == "bedrock":
            original_model = f"amazon-bedrock/{model['bedrock_id']}"
            resolved_model, remap_warning = resolve_opencode_model(original_model)
            if remap_warning:
                print(f"  ⚠️  {remap_warning}")
        elif model_provider == "openai":
            resolved_model = f"openai/{model['openai_model']}"
        elif model_provider == "gemini":
            resolved_model = f"google/{model['gemini_model']}"
        else:
            tui.print_skip(model['name'], f"OpenCode does not support {model_provider} provider")
            return True, 0.0, {"run_started_at": now_iso(), "run_finished_at": now_iso(), "command": cmd}
        cmd.extend([
            "--provider", "opencode",
            "--opencode_model", resolved_model,
        ])
    elif model_provider == "openai":
        cmd.extend([
            "--provider", "openai",
            "--model_name", model["openai_model"],
        ])
    elif model_provider == "gemini":
        cmd.extend([
            "--provider", "gemini",
            "--model_name", model["gemini_model"],
        ])
    elif model_provider == "bedrock":
        cmd.extend([
            "--provider", "bedrock",
            "--bedrock_model", model["bedrock_alias"],
        ])

    cmd.extend(config["params"])

    explanation = f"{config['name']} config - {model['name']} - Run {run_number}/{runs_per_config}"
    cmd.extend(["--explanation", explanation])

    if not parallel:
        tui.print_command(cmd)

    run_started_at = now_iso()
    run_finished_at = run_started_at

    if dry_run:
        if not parallel:
            tui.print_dry_run()
        return True, 0.0, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
        }

    # Determine status file path: per-slot in parallel, global in sequential
    status_file = str(slot_status_path(slot_id)) if (parallel and slot_id is not None) else str(RUNNER_STATUS_PATH)

    start_time = time.time()
    child_env = os.environ.copy()
    child_env.update({
        "MITBG_BATCH_ID": batch_context["batch_id"],
        "MITBG_BATCH_TAG": batch_context["batch_tag"],
        "MITBG_BATCH_NOTES": batch_context["batch_notes"],
        "MITBG_BATCH_COMMAND": batch_context["batch_command"],
        "MITBG_BATCH_COMMAND_ISSUED_AT": batch_context["batch_command_issued_at"],
        "MITBG_BATCH_STARTED_AT": batch_context["batch_started_at"],
        "MITBG_BATCH_TOTAL_RUNS": str(total_runs),
        "MITBG_BATCH_CURRENT_RUN_INDEX": str(current_run),
        "MITBG_STATUS_FILE": status_file,
    })

    # In parallel mode, capture child output to a log file
    log_file_handle = None
    log_path = None
    if parallel:
        log_dir = RUNNER_STATUS_PATH.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_label = f"slot{slot_id}_{model['name']}_{config['name']}_run{run_number}".replace(" ", "_")
        log_path = log_dir / f"{safe_label}.log"
        log_file_handle = open(log_path, "w")

    try:
        subprocess.run(
            cmd, check=True, text=True, env=child_env,
            stdout=log_file_handle if parallel else None,
            stderr=subprocess.STDOUT if parallel else None,
        )
        duration = time.time() - start_time
        run_finished_at = now_iso()

        if not parallel:
            tui.print_success(duration)
        return True, duration, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
            "log_path": str(log_path) if log_path else None,
            "error_type": None,
            "error_message": "",
        }

    except subprocess.CalledProcessError as exc:
        duration = time.time() - start_time
        run_finished_at = now_iso()
        if exc.returncode is not None and exc.returncode < 0:
            import signal as _signal
            try:
                sig_name = _signal.Signals(-exc.returncode).name
            except (ValueError, AttributeError):
                sig_name = f"SIG_{-exc.returncode}"
            error_message = f"Process killed by {sig_name} (signal {-exc.returncode})"
            if not parallel:
                tui.print_failure(duration, exc.returncode, error_message)
                tui.print_crash_note(sig_name, -exc.returncode)
            error_type = "process_crash"
        else:
            error_message = str(exc)
            error_type = classify_error_text(error_message)
            if not parallel:
                tui.print_failure(duration, exc.returncode, error_message)
        return False, duration, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
            "log_path": str(log_path) if log_path else None,
            "error_type": error_type,
            "error_message": error_message,
        }
    finally:
        if log_file_handle:
            log_file_handle.close()


def run_simulation_matrix(
    row,
    row_index,
    run_number,
    runs_per_config,
    total_runs,
    current_run,
    common_params,
    batch_context,
    global_overrides,
    dry_run=False,
    slot_id=None,
    parallel=False,
):
    """Run a single simulation from matrix row definition."""
    provider = row["provider"]
    model_name = row["model"]
    row_name = row.get("name", f"row_{row_index}")
    row_overrides = row.get("overrides", {}) or {}
    merged_overrides = {}
    merged_overrides.update(global_overrides or {})
    merged_overrides.update(row_overrides)

    if not parallel:
        tui.print_run_header(
            current_run=current_run,
            total_runs=total_runs,
            model_name=f"{row_name} ({provider}/{model_name})",
            config_name="Matrix",
            run_number=run_number,
            runs_per_config=runs_per_config,
            description=f"Provider: {provider}",
        )

    script_path = Path(__file__).parent / "executeMITBeerGame.py"
    cmd = [sys.executable, str(script_path)]
    cmd.extend(common_params)
    cmd.extend(["--provider", provider])
    if provider in {"openai", "litellm", "gemini", "ollama"}:
        cmd.extend(["--model_name", model_name])
    elif provider == "anthropic":
        cmd.extend(["--anthropic_model", model_name])
    elif provider == "bedrock":
        cmd.extend(["--bedrock_model", model_name])
    elif provider == "opencode":
        resolved_model, remap_warning = resolve_opencode_model(model_name)
        if remap_warning:
            print(f"  ⚠️  {remap_warning}")
            model_name = resolved_model
        cmd.extend(["--opencode_model", model_name])

    append_overrides_to_cmd(cmd, merged_overrides)
    explanation = merged_overrides.get("explanation") or f"Matrix {row_name} - {provider}/{model_name} - Run {run_number}/{runs_per_config}"
    cmd.extend(["--explanation", str(explanation)])

    if not parallel:
        tui.print_command(cmd)

    run_started_at = now_iso()
    run_finished_at = run_started_at
    if dry_run:
        if not parallel:
            tui.print_dry_run()
        return True, 0.0, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
            "provider": provider,
            "model": model_name,
            "row_name": row_name,
            "error_type": None,
            "error_message": "",
        }

    # Determine status file path: per-slot in parallel, global in sequential
    status_file = str(slot_status_path(slot_id)) if (parallel and slot_id is not None) else str(RUNNER_STATUS_PATH)

    start_time = time.time()
    child_env = os.environ.copy()
    child_env.update({
        "MITBG_BATCH_ID": batch_context["batch_id"],
        "MITBG_BATCH_TAG": batch_context["batch_tag"],
        "MITBG_BATCH_NOTES": batch_context["batch_notes"],
        "MITBG_BATCH_COMMAND": batch_context["batch_command"],
        "MITBG_BATCH_COMMAND_ISSUED_AT": batch_context["batch_command_issued_at"],
        "MITBG_BATCH_STARTED_AT": batch_context["batch_started_at"],
        "MITBG_BATCH_TOTAL_RUNS": str(total_runs),
        "MITBG_BATCH_CURRENT_RUN_INDEX": str(current_run),
        "MITBG_STATUS_FILE": status_file,
    })

    # In parallel mode, capture child output to a log file
    log_file_handle = None
    log_path = None
    if parallel:
        log_dir = RUNNER_STATUS_PATH.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_label = f"slot{slot_id}_{row_name}_run{run_number}".replace(" ", "_")
        log_path = log_dir / f"{safe_label}.log"
        log_file_handle = open(log_path, "w")

    try:
        subprocess.run(
            cmd, check=True, text=True, env=child_env,
            stdout=log_file_handle if parallel else None,
            stderr=subprocess.STDOUT if parallel else None,
        )
        duration = time.time() - start_time
        run_finished_at = now_iso()
        if not parallel:
            tui.print_success(duration)
        return True, duration, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
            "provider": provider,
            "model": model_name,
            "row_name": row_name,
            "log_path": str(log_path) if log_path else None,
            "error_type": None,
            "error_message": "",
        }
    except subprocess.CalledProcessError as exc:
        duration = time.time() - start_time
        run_finished_at = now_iso()
        if exc.returncode is not None and exc.returncode < 0:
            import signal as _signal
            try:
                sig_name = _signal.Signals(-exc.returncode).name
            except (ValueError, AttributeError):
                sig_name = f"SIG_{-exc.returncode}"
            error_message = f"Process killed by {sig_name} (signal {-exc.returncode})"
            if not parallel:
                tui.print_failure(duration, exc.returncode, error_message)
                tui.print_crash_note(sig_name, -exc.returncode)
            error_type = "process_crash"
        else:
            error_message = str(exc)
            error_type = classify_error_text(error_message)
            if not parallel:
                tui.print_failure(duration, exc.returncode, error_message)
        return False, duration, {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "command": cmd,
            "provider": provider,
            "model": model_name,
            "row_name": row_name,
            "log_path": str(log_path) if log_path else None,
            "error_type": error_type,
            "error_message": error_message,
        }
    finally:
        if log_file_handle:
            log_file_handle.close()


def main():
    """Main execution function."""
    args = parse_args()
    batch_command_issued_at = now_iso()
    batch_command = "python3 " + " ".join(sys.argv)
    try:
        matrix_rows = parse_json_input(args.matrix_json, args.matrix_file)
        execute_overrides = parse_json_input(args.execute_overrides_json, args.execute_overrides_file) or {}
    except Exception as exc:
        print(f"❌ Failed to parse matrix/overrides JSON: {exc}")
        return False
    use_matrix = bool(matrix_rows)

    models, configurations = resolve_selection(args)

    if use_matrix:
        if not isinstance(matrix_rows, list) or not matrix_rows:
            print("❌ Matrix mode requires a non-empty JSON array of rows.")
            return False
        for row in matrix_rows:
            error = validate_matrix_row(row, execute_overrides)
            if error:
                print(f"❌ Invalid matrix row: {error}")
                return False
    else:
        if not models:
            print("❌ No models selected. Check --models values.")
            return False
        if not configurations:
            print("❌ No configurations selected. Check --configs values.")
            return False
    if args.runs_per_config < 1:
        print("❌ --runs-per-config must be >= 1.")
        return False

    # ------------------------------------------------------------------
    # Pre-flight credential check: verify ALL required providers have
    # credentials BEFORE starting any runs.  Hard-fail unless
    # --skip-missing-creds is explicitly passed (legacy smoke targets).
    # ------------------------------------------------------------------
    if use_matrix:
        needed_providers = {(row.get("provider") or "").strip().lower() for row in (matrix_rows or [])}
    else:
        # Collect providers actually needed for the selected model x config pairs.
        # Non-OpenCode configs use the model's provider; OpenCode is its own provider.
        needed_providers = set()
        for m in models:
            model_prov = (m.get("provider") or "").strip().lower()
            for c in configurations:
                config_prov = (c.get("provider") or "").strip().lower()
                if config_prov == "opencode":
                    needed_providers.add("opencode")
                elif model_prov:
                    needed_providers.add(model_prov)
    needed_providers.discard("")

    missing_providers = []
    provider_env_hints = {
        "bedrock": "AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (or AWS_PROFILE)",
        "opencode": "AWS credentials OR OPENAI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    for prov in sorted(needed_providers):
        if not has_credentials_for_provider(prov):
            missing_providers.append(prov)

    if missing_providers:
        if args.skip_missing_creds:
            tui.print_credential_warning(missing_providers)
        else:
            tui.print_credential_failure(missing_providers, provider_env_hints)
            print("   Ensure deployment/.env.beergame is populated with all required keys.")
            print("   Tip: use --skip-missing-creds to skip rows with missing credentials instead of aborting.")
            return False

    common_params = [
        "--num_rounds", str(args.num_rounds),
        "--temperature", str(args.temperature),
    ]
    if args.initial_balance is not None:
        common_params += ["--initial_balance", str(args.initial_balance)]
    if args.initial_inventory is not None:
        common_params += ["--initial_inventory", str(args.initial_inventory)]

    generated_batch_id = f"batch-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    batch_id = args.batch_id.strip() if args.batch_id else generated_batch_id
    batch_tag = args.batch_tag.strip()
    batch_notes = args.batch_notes.strip()

    tui.print_banner()
    total_runs = (len(matrix_rows) if use_matrix else (len(models) * len(configurations))) * args.runs_per_config

    tui.print_execution_plan(
        models=models,
        configurations=configurations,
        runs_per_config=args.runs_per_config,
        num_rounds=args.num_rounds,
        temperature=args.temperature,
        batch_id=batch_id,
        batch_tag=batch_tag,
        total_runs=total_runs,
        matrix_rows=matrix_rows,
        use_matrix=use_matrix,
    )

    if args.yes:
        tui.print_auto_confirm()
    else:
        response = input(
            f"\n⚠️  Ready to run {total_runs} simulations? This may take several hours. Continue? (yes/no): "
        )
        if response.lower() not in ["yes", "y"]:
            print("❌ Aborted by user")
            return False

    batch_started_at = now_iso()
    batch_context = {
        "batch_id": batch_id,
        "batch_tag": batch_tag,
        "batch_notes": batch_notes,
        "batch_command": batch_command,
        "batch_command_issued_at": batch_command_issued_at,
        "batch_started_at": batch_started_at,
    }

    results_base = Path(__file__).resolve().parent.parent / "simulation_results"
    batch_dir = results_base / "batch_groups"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_summary_path = batch_dir / f"{batch_id}.json"
    batch_summary = {
        "batch_id": batch_id,
        "batch_tag": batch_tag,
        "batch_notes": batch_notes,
        "batch_command": batch_command,
        "batch_command_issued_at": batch_command_issued_at,
        "batch_started_at": batch_started_at,
        "batch_finished_at": None,
        "batch_status": "running",
        "selection": {
            "mode": "matrix" if use_matrix else "legacy",
            "models": [m["name"] for m in models],
            "configs": [c["name"] for c in configurations],
            "matrix_rows": matrix_rows if use_matrix else [],
            "execute_overrides": execute_overrides if use_matrix else {},
            "runs_per_config": args.runs_per_config,
            "num_rounds": args.num_rounds,
            "temperature": args.temperature,
        },
        "run_records": [],
    }
    runner_status = {
        "status": "running",
        "source": "runner_cli",
        "pid": os.getpid(),
        "container_id": os.environ.get("HOSTNAME", ""),
        "batch_id": batch_id,
        "batch_tag": batch_tag,
        "total_runs": total_runs,
        "current_run": 0,
        "started_at": batch_started_at,
        "last_update_at": now_iso(),
        "current_model": "",
        "current_config": "",
        "current_round": 0,
        "total_rounds": args.num_rounds,
        "round_cost": 0.0,
        "last_error_type": None,
        "last_error_message": "",
    }
    write_runner_status(runner_status)

    start_time = time.time()
    successful_runs = 0
    failed_runs = 0
    current_run = 0
    stop_requested = False
    is_parallel = args.parallel_runs > 1

    # ------------------------------------------------------------------
    # Build the full list of run specs upfront so the total is known and
    # sequence indices can be pre-assigned before any executor is created.
    # ------------------------------------------------------------------
    all_run_specs = []
    _seq = 0
    if use_matrix:
        for row_index, row in enumerate(matrix_rows, start=1):
            row_provider = (row.get("provider") or "").strip()
            row_name = row.get("name", f"row_{row_index}")
            if args.skip_missing_creds and not has_credentials_for_provider(row_provider):
                print(f"\n⏭️  SKIPPED row {row_index}/{len(matrix_rows)}: '{row_name}'")
                print(f"   Provider '{row_provider}' requires credentials that are not present.")
                continue
            for run_number in range(1, args.runs_per_config + 1):
                _seq += 1
                all_run_specs.append({
                    "mode": "matrix",
                    "row": row,
                    "row_index": row_index,
                    "run_number": run_number,
                    "seq_idx": _seq,
                })
    else:
        for model in models:
            for config in configurations:
                for run_number in range(1, args.runs_per_config + 1):
                    _seq += 1
                    all_run_specs.append({
                        "mode": "legacy",
                        "model": model,
                        "config": config,
                        "run_number": run_number,
                        "seq_idx": _seq,
                    })

    # ------------------------------------------------------------------
    # Group specs by model for model-grouped parallel scheduling.
    # Each group = one thread's sequential work queue.
    # ------------------------------------------------------------------
    def _spec_group_key(spec):
        if spec["mode"] == "matrix":
            return spec["row"].get("model", f"row_{spec['row_index']}")
        return spec["model"]["name"]

    model_groups = OrderedDict()
    for spec in all_run_specs:
        key = _spec_group_key(spec)
        model_groups.setdefault(key, []).append(spec)

    _state_lock = threading.Lock()
    _print_lock = threading.Lock()

    def _record_completion(spec, success, duration, run_meta):
        """Thread-safe: record a completed run in batch summary and status."""
        nonlocal current_run, successful_runs, failed_runs, stop_requested

        with _state_lock:
            current_run += 1

            if spec["mode"] == "matrix":
                row = spec["row"]
                row_index = spec["row_index"]
                run_number = spec["run_number"]
                batch_summary["run_records"].append({
                    "sequence_index": spec["seq_idx"],
                    "model": run_meta.get("model", row.get("model", "")),
                    "configuration": run_meta.get("row_name", row.get("name", f"row_{row_index}")),
                    "provider": run_meta.get("provider", row.get("provider", "")),
                    "run_number_within_pair": run_number,
                    "status": "success" if success else "failed",
                    "duration_seconds": duration,
                    "run_started_at": run_meta["run_started_at"],
                    "run_finished_at": run_meta["run_finished_at"],
                    "command": run_meta["command"],
                    "error_type": run_meta.get("error_type"),
                    "error_message": run_meta.get("error_message", ""),
                })
                runner_status["current_model"] = run_meta.get("model") or row.get("model", "")
                runner_status["current_config"] = run_meta.get("row_name") or row.get("name", f"row_{row_index}")
            else:
                _model = spec["model"]
                _config = spec["config"]
                run_number = spec["run_number"]
                batch_summary["run_records"].append({
                    "sequence_index": spec["seq_idx"],
                    "model": _model["name"],
                    "configuration": _config["name"],
                    "provider": _config["provider"],
                    "run_number_within_pair": run_number,
                    "status": "success" if success else "failed",
                    "duration_seconds": duration,
                    "run_started_at": run_meta["run_started_at"],
                    "run_finished_at": run_meta["run_finished_at"],
                    "command": run_meta["command"],
                    "error_type": run_meta.get("error_type"),
                    "error_message": run_meta.get("error_message", ""),
                })
                runner_status["current_model"] = _model["name"]
                runner_status["current_config"] = _config["name"]

            if not success:
                runner_status["last_error_type"] = run_meta.get("error_type", "other")
                runner_status["last_error_message"] = run_meta.get("error_message", "")

            if success:
                successful_runs += 1
            else:
                failed_runs += 1
                if args.stop_on_failure and not stop_requested:
                    stop_requested = True

            batch_summary["successful_runs"] = successful_runs
            batch_summary["failed_runs"] = failed_runs
            batch_summary["completed_runs"] = current_run
            batch_summary_path.write_text(json.dumps(batch_summary, indent=2))

            runner_status["current_run"] = current_run
            runner_status["last_update_at"] = now_iso()
            write_runner_status(runner_status)

        # Print progress outside the state lock but under the print lock
        with _print_lock:
            if is_parallel:
                # One-liner summary for parallel mode
                status_icon = "✅" if success else "❌"
                if spec["mode"] == "matrix":
                    label = f"{run_meta.get('row_name', '?')} / Run {spec['run_number']}"
                else:
                    label = f"{spec['model']['name']} / {spec['config']['name']} / Run {spec['run_number']}"
                error_suffix = ""
                if not success and run_meta.get("error_type"):
                    error_suffix = f" — {run_meta['error_type']}"
                print(f"  [{current_run}/{total_runs}] {status_icon} {label}  ({duration:.1f}s){error_suffix}")
            else:
                tui.print_progress(current_run, total_runs, successful_runs, failed_runs)

            if args.stop_on_failure and not success:
                print("\n⛔ Stopping because --stop-on-failure is enabled.")

    def _execute_spec(spec, slot_id=None):
        """Execute a single spec, optionally with parallel slot routing."""
        if not is_parallel:
            print()  # breathing room between runs
        # Update global status BEFORE run starts
        with _state_lock:
            if spec["mode"] == "matrix":
                row = spec["row"]
                runner_status["current_model"] = row.get("model", "?")
                runner_status["current_config"] = row.get("name", f"row_{spec['row_index']}")
            else:
                runner_status["current_model"] = spec["model"]["name"]
                runner_status["current_config"] = spec["config"]["name"]
            runner_status["current_run"] = spec["seq_idx"]
            runner_status["current_round"] = 0
            runner_status["last_update_at"] = now_iso()
            write_runner_status(runner_status)

        # In parallel mode, initialize the slot status file for the child
        if is_parallel and slot_id is not None:
            if spec["mode"] == "matrix":
                _m_name = spec["row"].get("model", "?")
                _c_name = spec["row"].get("name", f"row_{spec['row_index']}")
            else:
                _m_name = spec["model"]["name"]
                _c_name = spec["config"]["name"]
            init_slot_status(slot_id, _m_name, _c_name, args.num_rounds)

        if spec["mode"] == "matrix":
            return run_simulation_matrix(
                row=spec["row"],
                row_index=spec["row_index"],
                run_number=spec["run_number"],
                runs_per_config=args.runs_per_config,
                total_runs=total_runs,
                current_run=spec["seq_idx"],
                common_params=common_params,
                batch_context=batch_context,
                global_overrides=execute_overrides,
                dry_run=args.dry_run,
                slot_id=slot_id,
                parallel=is_parallel and not args.verbose,
            )
        else:
            return run_simulation(
                model=spec["model"],
                config=spec["config"],
                run_number=spec["run_number"],
                runs_per_config=args.runs_per_config,
                total_runs=total_runs,
                current_run=spec["seq_idx"],
                common_params=common_params,
                batch_context=batch_context,
                dry_run=args.dry_run,
                slot_id=slot_id,
                parallel=is_parallel and not args.verbose,
            )

    def _execute_model_group(group_specs, slot_id):
        """Execute a model group sequentially (one model, all its configs/runs).

        Called from a thread in parallel mode. Each spec runs sequentially
        within the group, but multiple groups run concurrently.
        """
        for spec in group_specs:
            if stop_requested:
                break
            try:
                success, duration, run_meta = _execute_spec(spec, slot_id=slot_id)
            except Exception as exc:
                success, duration = False, 0.0
                run_meta = {
                    "run_started_at": now_iso(),
                    "run_finished_at": now_iso(),
                    "command": [],
                    "error_type": "exception",
                    "error_message": str(exc),
                }
            _record_completion(spec, success, duration, run_meta)
        # Mark slot as idle when group is done
        if is_parallel:
            update_slot_status(slot_id, status="idle", finished_at=now_iso())

    # ------------------------------------------------------------------
    # Register slot files in global status for monitor discovery
    # ------------------------------------------------------------------
    if is_parallel:
        num_slots = min(args.parallel_runs, len(model_groups))
        runner_status["parallel_mode"] = True
        runner_status["num_slots"] = num_slots
        runner_status["slot_files"] = {
            str(i): str(slot_status_path(i)) for i in range(num_slots)
        }
        write_runner_status(runner_status)
        print(f"\n🔀 Parallel mode: {num_slots} model groups across {args.parallel_runs} threads.\n")
        for i, (group_key, group_specs) in enumerate(model_groups.items()):
            if i < num_slots:
                print(f"  Slot {i}: {group_key} ({len(group_specs)} runs)")
            else:
                print(f"  Slot (queued): {group_key} ({len(group_specs)} runs)")
        print()

    # ------------------------------------------------------------------
    # Execute: model-grouped scheduling
    # ------------------------------------------------------------------
    if is_parallel:
        effective_workers = min(args.parallel_runs, len(model_groups))
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            group_futures = {}
            for slot_id, (group_key, group_specs) in enumerate(model_groups.items()):
                future = executor.submit(_execute_model_group, group_specs, slot_id)
                group_futures[future] = group_key

            for future in as_completed(group_futures):
                group_key = group_futures[future]
                try:
                    future.result()  # raises if the group thread crashed
                except Exception as exc:
                    with _print_lock:
                        print(f"  ❌ Model group '{group_key}' thread crashed: {exc}")

                if stop_requested:
                    for f in group_futures:
                        f.cancel()
                    break
    else:
        # Sequential mode: identical to pre-parallel behavior
        for spec in all_run_specs:
            if stop_requested:
                break
            try:
                success, duration, run_meta = _execute_spec(spec, slot_id=None)
            except Exception as exc:
                success, duration = False, 0.0
                run_meta = {
                    "run_started_at": now_iso(),
                    "run_finished_at": now_iso(),
                    "command": [],
                    "error_type": "exception",
                    "error_message": str(exc),
                }
            _record_completion(spec, success, duration, run_meta)

            if not stop_requested and current_run < total_runs:
                tui.print_pause(max(args.sleep_seconds, 0))
                time.sleep(max(args.sleep_seconds, 0))

    # ------------------------------------------------------------------
    # Cleanup slot files and print final summary
    # ------------------------------------------------------------------
    if is_parallel:
        cleanup_slot_files(len(model_groups))

    total_duration = time.time() - start_time
    tui.print_final_summary(
        total_runs=total_runs,
        completed=current_run,
        successful=successful_runs,
        failed=failed_runs,
        total_duration=total_duration,
        stop_requested=stop_requested,
        batch_summary_path=str(batch_summary_path),
    )

    batch_summary["batch_finished_at"] = now_iso()
    batch_summary["batch_status"] = "stopped" if stop_requested else ("completed_with_failures" if failed_runs > 0 else "completed")
    batch_summary["successful_runs"] = successful_runs
    batch_summary["failed_runs"] = failed_runs
    batch_summary["completed_runs"] = current_run
    batch_summary["total_runs"] = total_runs
    batch_summary["total_duration_seconds"] = total_duration
    batch_summary_path.write_text(json.dumps(batch_summary, indent=2))
    runner_status["status"] = "stopped" if stop_requested else ("completed_with_failures" if failed_runs > 0 else "completed")
    runner_status["last_update_at"] = now_iso()
    runner_status["finished_at"] = now_iso()
    write_runner_status(runner_status)

    try:
        group_readme_path = generate_batch_group_readme(
            batch_id=batch_id,
            batch_groups_dir=batch_dir,
            results_dir=results_base,
        )
        tui.print_batch_readme(str(group_readme_path))
    except Exception as exc:
        tui.print_batch_readme_error(batch_id, str(exc))

    return failed_runs == 0 and not stop_requested


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as exc:
        try:
            failure_status = {
                "status": "crashed",
                "source": "runner_cli",
                "pid": os.getpid(),
                "container_id": os.environ.get("HOSTNAME", ""),
                "last_update_at": now_iso(),
                "last_error_type": classify_error_text(str(exc)),
                "last_error_message": str(exc),
            }
            write_runner_status(failure_status)
        except Exception:
            pass
        raise
