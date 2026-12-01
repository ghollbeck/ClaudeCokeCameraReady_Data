import contextlib
import copy
import fcntl
import json
import os
import datetime
import threading

_THREAD_LOCK = threading.Lock()

METRICS_FILE = os.path.join(os.path.dirname(__file__), "llm_cost_summary.json")
_LOCK_FILE = METRICS_FILE + ".lock"

_EMPTY = {"all_runs_total_cost": 0.0, "all_runs_total_input_tokens": 0, "all_runs_total_output_tokens": 0, "runs": []}


@contextlib.contextmanager
def _file_transaction():
    """Hold both thread lock and exclusive file lock for the entire read-modify-write."""
    with _THREAD_LOCK:
        with open(_LOCK_FILE, "a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)


def _load_unlocked():
    """Read data. Caller must be inside _file_transaction()."""
    if not os.path.exists(METRICS_FILE):
        return copy.deepcopy(_EMPTY)
    with open(METRICS_FILE, "r") as f:
        return json.load(f)


def _save_unlocked(data):
    """Write data. Caller must be inside _file_transaction()."""
    with open(METRICS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def start_run() -> str:
    """Register a new simulation run and return its unique id."""
    with _file_transaction():
        data = _load_unlocked()
        run_id = f"run_{len(data['runs']) + 1}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        data["runs"].append({
            "run_id": run_id,
            "total_cost": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "timestamp": datetime.datetime.now().isoformat()
        })
        _save_unlocked(data)
        return run_id


def add_cost(run_id: str, cost: float, input_tokens: int = 0, output_tokens: int = 0):
    """Accumulate cost and tokens for the given run and update global totals."""
    with _file_transaction():
        data = _load_unlocked()
        for r in data["runs"]:
            if r["run_id"] == run_id:
                r["total_cost"] += cost
                r["total_input_tokens"] = r.get("total_input_tokens", 0) + input_tokens
                r["total_output_tokens"] = r.get("total_output_tokens", 0) + output_tokens
                break
        else:
            # If run_id not found, create it (edge-case safety)
            data["runs"].append({
                "run_id": run_id,
                "total_cost": cost,
                "total_input_tokens": input_tokens,
                "total_output_tokens": output_tokens,
                "timestamp": datetime.datetime.now().isoformat()
            })
        data["all_runs_total_cost"] = sum(r["total_cost"] for r in data["runs"])
        data["all_runs_total_input_tokens"] = sum(r.get("total_input_tokens", 0) for r in data["runs"])
        data["all_runs_total_output_tokens"] = sum(r.get("total_output_tokens", 0) for r in data["runs"])
        _save_unlocked(data)


def end_run(run_id: str):
    """Currently a no-op placeholder – kept for API symmetry."""
    pass


def get_current_cost(run_id: str) -> float:
    """Retrieve the current total cost for the given run."""
    with _file_transaction():
        data = _load_unlocked()
        for r in data["runs"]:
            if r["run_id"] == run_id:
                return r["total_cost"]
    return 0.0


def get_current_tokens(run_id: str) -> tuple:
    """Retrieve the current token counts (input, output) for the given run."""
    with _file_transaction():
        data = _load_unlocked()
        for r in data["runs"]:
            if r["run_id"] == run_id:
                return (r.get("total_input_tokens", 0), r.get("total_output_tokens", 0))
    return (0, 0)


def get_run_stats(run_id: str) -> dict:
    """Retrieve all stats (cost, tokens) for the given run."""
    with _file_transaction():
        data = _load_unlocked()
        for r in data["runs"]:
            if r["run_id"] == run_id:
                return {
                    "total_cost": r.get("total_cost", 0.0),
                    "input_tokens": r.get("total_input_tokens", 0),
                    "output_tokens": r.get("total_output_tokens", 0),
                    "total_tokens": r.get("total_input_tokens", 0) + r.get("total_output_tokens", 0)
                }
    return {"total_cost": 0.0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
