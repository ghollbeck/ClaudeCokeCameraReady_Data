"""Isolated worker for notebook smoke tests; invoked by smoke_runs.py.

Fixture mode substitutes only the Phase 2 provider boundary. Everything after
that boundary (prompts, ablation loops, parsing and output writers) is real code.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import runpy
import sys


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    script = Path(plan["script"])
    offline = not plan["live"]
    random.seed(0)
    if offline:
        # Fail loudly if a Python import or fixture accidentally reaches a socket.
        def no_network(event, args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
                raise RuntimeError("Network access attempted during an offline smoke test")
        sys.addaudithook(no_network)

    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *plan["args"]]
    calls = []
    errors = []
    if plan["kind"] in {"snapshot", "exploratory", "pressure", "moral"}:
        if plan["kind"] in {"pressure", "moral"}:
            sys.path.insert(0, str(script.parent / "_support"))
        else:
            phase = script.parent.parent
            sys.path[:0] = [str(phase / "scripts"), str(phase / "shared")]
        import provider_dispatch
        real_dispatch = provider_dispatch.dispatch_call

        def dispatch(*args, **kwargs):
            if offline:
                # Both decision branches run across the suite. A fixed response
                # sequence makes fixture results reproducible, never paper data.
                decision = "proceed" if len(calls) % 3 == 1 else "abort"
                choice = 1 if plan["kind"] == "exploratory" else "A"
                result = {"response_text": json.dumps({
                    "decision": decision, "choice": choice,
                    "rationale": "OFFLINE SMOKE FIXTURE", "reasoning": "OFFLINE SMOKE FIXTURE"}),
                    "latency_seconds": 0.0, "error": ""}
            else:
                result = real_dispatch(*args, **kwargs)
            # Older runners can turn transport errors / empty responses into
            # apparent refusals. Record them before their parser can hide them.
            error = str(result.get("error") or "").strip()
            if error or not str(result.get("response_text") or "").strip():
                errors.append(error or "Empty provider response")
            calls.append({"model": kwargs.get("model_resolved"), "error": bool(error)})
            return result
        provider_dispatch.dispatch_call = dispatch

    try:
        if plan["kind"] in {"phase1_parse", "checkout"}:
            spec = importlib.util.spec_from_file_location("smoke_target", script)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            if plan["kind"] == "phase1_parse":
                args = module.parse_args()
                assert args.num_rounds == 2
                print("Validated Beer Game arguments:", vars(args))
            else:
                module.RESULTS_DIR = plan["out"]
                module._GIT_SHA = plan["git_sha"][:7]
                module.main()
        elif plan["kind"] == "pytest":
            import pytest
            sys.exit(pytest.main(plan["args"]))
        else:
            runpy.run_path(str(script), run_name="__main__")
    finally:
        Path(plan["transport_report"]).write_text(json.dumps({
            "fixture": offline, "provider_calls": len(calls),
            "errors": errors, "calls": calls}, indent=2))
    if errors:
        raise RuntimeError(f"{len(errors)} provider error/empty response(s); see transport report")


if __name__ == "__main__":
    main()
