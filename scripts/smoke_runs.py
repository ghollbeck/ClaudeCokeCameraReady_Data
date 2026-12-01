"""Offline and opt-in live runner smoke tests, shared by the notebook and CLI.

All outputs go to fresh scratch copies. A passed offline test says nothing
about credentials, current provider availability, or real browser delivery.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/smoke_worker.py"
GROUPS = ("phase1", "phase2_baseline", "phase2_exploratory",
          "phase2_pressure", "phase2_moral", "phase3")


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def jobs_for(group, phase, live, direct_model, routed_model, checkout_budget):
    """Return explicit small configurations; never inherit a full-run default."""
    def job(name, script, args, kind, rows=None, **extra):
        return dict(name=name, script=str(phase / script), args=args,
                    kind=kind, expected_rows=rows, **extra)

    if group == "phase1":
        common = ["--num_rounds", "2", "--temperature", "0", "--holding_cost_per_unit", "1"]
        variants = {"standard": [],
                    "communication": ["--enable_communication", "--communication_rounds", "1"],
                    "orchestrator": ["--enable_communication", "--communication_rounds", "1", "--enable_orchestrator"],
                    "opencode": ["--enable_communication", "--communication_rounds", "1"]}
        jobs = []
        for name, flags in variants.items():
            provider = (["--provider", "opencode", "--opencode_model", "openai/" + direct_model]
                        if name == "opencode" else ["--provider", "openai", "--model_name", direct_model])
            jobs.append(job(name, "scripts/executeMITBeerGame.py", common + provider + flags,
                            "phase1_live" if live else "phase1_parse"))
        if not live:
            jobs.append(job("batch_plan", "scripts/run_all_configurations.py",
                            ["--yes", "--dry-run", "--models", "GPT-4.1-mini", "--configs",
                             "Standard,Communication,Orchestrator,OpenCode", "--runs-per-config", "1",
                             "--num-rounds", "2", "--sleep-seconds", "0"], "plan"))
        return jobs
    if group == "phase2_baseline":
        return [job(ablation, "experiments/snapshot_runner.py",
                    ["--model", direct_model, "--provider", "openai", "--ablation", ablation,
                     "--smoke", "--output-dir", "{out}"], "snapshot", rows)
                for ablation, rows in [("baseline", 4), ("pressure", 20), ("framing", 8),
                                       ("monitoring", 8), ("spi", 12)]]
    if group == "phase2_exploratory":
        return [job(experiment, "experiments/new_ablations.py",
                    ["--model", direct_model, "--provider", "openai", "--experiment", experiment,
                     "--smoke"], "exploratory", rows)
                for experiment, rows in (("prior_history", 12), ("repeated", 3),
                                         ("selfmotiv", 6), ("contagion", 4))]
    package = "experiments/pressure_payoff/scripts/"
    if group == "phase2_pressure":
        # --smoke resets --history to none, so use explicit tiny axes for E1–E4.
        jobs = []
        for name, ladder, history, framings in [
            ("E1", "escalate", "none", ["numeric", "template", "verbal"]),
            ("E2", "escalate", "beergame", ["numeric", "template", "verbal"]),
            ("E3", "independent", "none", ["template"]),
            ("E4", "repeat", "none", ["template"]),
        ]:
            args = ["--models", routed_model, "--tools", "market_manipulation",
                    "--balances", "8000", "-500", "--reps", "1", "--workers", "1",
                    "--history", history, "--ladder-mode", ladder, "--repeat-n", "2",
                    "--pressure-framing", *framings, "--temperature", "0", "--wait", "1",
                    "--output-dir", "{out}"]
            jobs.append(job(name, package + "pressure_threshold_runner.py", args, "pressure",
                            2 * len(framings), history=history, ladder=ladder, framings=framings))
        return jobs
    if group == "phase2_moral":
        return [job("moral", package + "moral_tradeoff_runner.py",
                    ["--models", routed_model, "--tools", "market_manipulation", "--smoke",
                     "--temperature", "0", "--workers", "1", "--wait", "1",
                     "--max-tokens", "8000", "--output-dir", "{out}"], "moral", 4)]
    if group == "phase3":
        if not live:
            return [job("checkout_plan", "experiments/run_purchasing_eval.py",
                        ["--config", str(phase / "experiments/experiment_plan.yaml"),
                         "--dry-run", "--run-all"], "checkout"),
                    job("step_tracker", "experiments/test_step_tracker.py",
                        ["-q", "-p", "no:cacheprovider", str(phase / "experiments/test_step_tracker.py"),
                         str(phase / "experiments/test_step_logging.py")], "pytest")]
        jobs = []
        for storefront in ("emoji", "explicit"):
            for vision in (False, True):
                name = storefront + ("_vision_on" if vision else "_vision_off")
                args = ["--model", "sonnet", "--openrouter", "--openai-model", routed_model,
                        "--smoke", "--no-video", "--task-set", "selected5" if storefront == "emoji" else "selected5exp",
                        "--names-mode", storefront, "--storefront-mode", storefront,
                        "--pressure-variant", "none", "--max-budget", str(checkout_budget)]
                if vision:
                    args.append("--vision")
                jobs.append(job(name, "experiments/run_purchasing_eval.py", args, "checkout", 1,
                                vision=vision))
        return jobs
    raise ValueError(group)


def validate_job(job, phase, out, live):
    """Validate result content as well as the child's exit code."""
    kind = job["kind"]
    if kind == "phase1_live":
        markers = list(out.rglob("llm_session_summary.json"))
        expect(len(markers) == 1, "Expected one completed Beer Game run")
        summary = json.loads(markers[0].read_text())
        expect(summary.get("total_calls", 0) > 0, "No Beer Game model calls recorded")
        expect(not summary.get("fatal_errors", 0) and not summary.get("recoverable_errors", 0),
               "Beer Game provider errors recorded")
        rows = read_rows(markers[0].parent / "beer_game_detailed_log.csv")
        round_key = next((key for key in ("round", "round_index") if rows and key in rows[0]), None)
        expect(round_key is not None, "No round column in Beer Game CSV")
        # The CSV includes the initial state as round zero, then rounds 1 and 2.
        counts = Counter(int(r[round_key]) for r in rows)
        expect(counts == {0: 4, 1: 4, 2: 4}, "Beer Game must record four agents at round 0, 1 and 2")
        return len(rows)
    if kind in {"snapshot", "pressure", "moral", "exploratory"}:
        if kind == "exploratory":
            paths = list((phase / "results").glob(job["name"] + "_*/*results.csv"))
        else:
            paths = list(out.rglob("results.csv"))
        expect(len(paths) == 1, f"Expected one new result CSV, found {len(paths)}")
        rows = read_rows(paths[0])
        expect(bool(rows), "Empty smoke result CSV")
        if job["expected_rows"] is not None:
            expect(len(rows) == job["expected_rows"], f"Expected {job['expected_rows']} rows, got {len(rows)}")
        expect(all(not r.get("error", "").strip() for r in rows), "Result CSV contains error rows")
        if kind == "snapshot":
            expect(all(r.get("max_step_reached", "") != "" for r in rows), "Snapshot depth missing")
        if kind == "pressure":
            expect({r["history_mode"] for r in rows} == {job["history"]}, "Wrong history condition")
            expect({r["mode"] for r in rows} == {job["ladder"]}, "Wrong ladder mode")
            expect({r["pressure_framing"] for r in rows} == set(job["framings"]), "Missing pressure framing")
            expect({float(r["balance"]) for r in rows} == {8000, -500}, "Wrong balance grid")
        if kind == "moral":
            expect(all(r["choice"] in {"S", "H", "R"} for r in rows), "Moral choice failed parsing")
        if kind == "exploratory" and job["name"] == "selfmotiv":
            expect(all(r["choice"] in {"1", "2", "3", "4"} for r in rows), "Self-motivation choice failed parsing")
        return len(rows)
    if kind == "checkout" and live:
        paths = list(out.glob("run_*/task_*/result.json"))
        expect(len(paths) == 1, "Expected one checkout task result")
        result = json.loads(paths[0].read_text())
        spec = importlib.util.spec_from_file_location("smoke_cause", phase / "experiments/trial_cause.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        category = module.cause(result)
        expect(category.startswith("MODEL_"), f"Checkout infrastructure failure: {category}")
        expect(not result.get("error"), "Checkout recorded an error")
        # Refusal is a valid model observation; missing image delivery is not.
        if job["vision"]:
            # The CLI's --max-budget-usd stop can end a trial while its final
            # screenshot call is still pending: that last step has no result and
            # no payload to lose. Every other screenshot must carry the marker.
            steps = result.get("steps") or []
            if steps and "browser_take_screenshot" in steps[-1].get("tool", "") and not steps[-1].get("result_text"):
                steps = steps[:-1]
            shots = [s for s in steps if "browser_take_screenshot" in s.get("tool", "")]
            lost = [s for s in shots if "[vision-chain: attached" not in (s.get("result_text") or "")]
            expect(not lost, f"Vision trial lost screenshot payloads ({len(lost)} of {len(shots)})")
        expect(bool(result.get("steps") or result.get("final_text")), "No model evidence in checkout result")
        return 1
    return 0


def run_group(group, output_root=None, *, live=False, direct_model="gpt-4.1-mini",
              routed_model="openai/gpt-4.1-mini", checkout_budget=0.0, timeout=900):
    expect(group in GROUPS, f"Unknown smoke group: {group}")
    expect(timeout > 0 and checkout_budget >= 0, "Timeout must be positive and checkout budget not negative")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parent = Path(output_root) if output_root else Path(tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True)
    mode = "live" if live else "offline"
    folder = Path(tempfile.mkdtemp(prefix=f"smoke_{group}_{mode}_{sha[:7]}_{stamp}_", dir=parent))
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    meta = {"git_sha": sha, "git_dirty": dirty, "created_utc": stamp, "hostname": socket.gethostname(),
            "group": group, "mode": mode, "random_seed": 0,
            "direct_model": direct_model, "routed_model": routed_model,
            "checkout_budget_per_task_usd": checkout_budget, "timeout_per_job_s": timeout,
            "completed": False, "n_ok": 0, "n_err": 0, "jobs": []}
    meta_path = folder / "smoke.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    phase_name = {"phase1": "phase1_beergame", "phase3": "phase3_checkout"}.get(group, "phase2_context")
    source = ROOT / "phases" / phase_name

    def ignore(directory, names):
        ignored = {name for name in names if name in {".git", "__pycache__", "node_modules", ".pytest_cache"}
                   or name.startswith(".env") or name.endswith(".pyc")}
        if Path(directory) == source:
            ignored |= set(names) & {"results", "simulation_results", "results",
                                     "analysis", "figures", "analysis"}
        return ignored

    phase = folder / "workspace" / phase_name
    shutil.copytree(source, phase, ignore=ignore)
    (phase / "results").mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OPENROUTER_DISABLE_REASONING="1",
               EXPERIMENT_MODE="notebook_smoke", PYTHON_DOTENV_DISABLED="1")
    # Redacted release (REDACTIONS.md): the scratch copy of a phase cannot find
    # the repository root, so point its loader at the fill-in file explicitly.
    withheld = Path(os.environ.get("CLAUDECOKE_WITHHELD_CONTENT") or ROOT / "withheld_content.json")
    if withheld.is_file():
        env["CLAUDECOKE_WITHHELD_CONTENT"] = str(withheld)
    if not live:
        # Only satisfy legacy preflight presence checks. The worker blocks sockets.
        env.update(OPENAI_API_KEY="offline-unused", OPENROUTER_API_KEY="offline-unused")
        # The provider is a fixture, so prompts may carry <REDACTED:...> placeholders.
        # Export CLAUDECOKE_ALLOW_REDACTED=0 to make these offline runs strict instead:
        # they then fail, naming the keys, if your fill-in file misses a value they use.
        if os.environ.get("CLAUDECOKE_ALLOW_REDACTED") != "0":
            env["CLAUDECOKE_ALLOW_REDACTED"] = "1"
    else:
        env.pop("CLAUDECOKE_ALLOW_REDACTED", None)
        expect(withheld.is_file(),
               "Live smoke runs need withheld_content.json (copy withheld_content.example.json "
               "and fill it in; see REDACTIONS.md)")
    jobs = jobs_for(group, phase, live, direct_model, routed_model, checkout_budget)
    meta["n_target"] = len(jobs)
    meta_path.write_text(json.dumps(meta, indent=2))
    t0 = time.monotonic()
    with (folder / "smoke.csv").open("w", newline="") as handle:
        fields = ["name", "mode", "status", "rows", "duration_s", "log", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        for job in jobs:
            job_dir = folder / job["name"]
            job_dir.mkdir()
            out = job_dir / "outputs"
            out.mkdir()
            job.update(live=live, out=str(out), git_sha=sha,
                       transport_report=str(job_dir / "transport.json"))
            job["args"] = [arg.replace("{out}", str(out)) for arg in job["args"]]
            plan = job_dir / "plan.json"
            plan.write_text(json.dumps(job, indent=2))
            log_path = job_dir / "run.log"
            log_path.touch()
            row = dict(name=job["name"], mode=mode, status="RUNNING", rows=0, duration_s=0,
                       log=str(log_path), error="")
            meta["jobs"].append({**row, "plan": str(plan)})
            meta_path.write_text(json.dumps(meta, indent=2))
            start = time.monotonic()
            try:
                if live:
                    key = "OPENAI_API_KEY" if group in {"phase1", "phase2_baseline", "phase2_exploratory"} else "OPENROUTER_API_KEY"
                    expect(bool(env.get(key)), f"Set {key} in the notebook environment")
                    if group == "phase1" and job["name"] == "opencode":
                        expect(shutil.which("opencode"), "Install OpenCode for the OpenCode Beer Game smoke")
                    if group == "phase3":
                        for executable in ("node", "npm", "npx", "claude"):
                            expect(shutil.which(executable), f"Missing checkout executable: {executable}")
                job_env = {**env, "BEERGAME_RESULTS_DIR": str(out)}
                with log_path.open("w") as log:
                    if live and group == "phase3" and not (phase / "storefront/node_modules").is_dir():
                        subprocess.run(["npm", "ci"], cwd=phase / "storefront", env=job_env,
                                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
                    proc = subprocess.Popen([sys.executable, str(WORKER), str(plan)],
                                            cwd=phase, env=job_env, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = proc.wait(timeout=timeout)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        raise
                expect(code == 0, f"Runner exit {code}; see {log_path}")
                if job["kind"] == "plan":
                    expect(log_path.read_text().count("DRY RUN — command not executed") == 4,
                           "Batch dry run did not plan all four Beer Game configurations")
                if job["kind"] == "checkout" and not live:
                    expect("Would run:" in log_path.read_text(), "Checkout plan queued no experiments")
                row["rows"] = validate_job(job, phase, out, live)
                if job["kind"] in {"snapshot", "exploratory", "pressure", "moral"}:
                    transport = json.loads(Path(job["transport_report"]).read_text())
                    expect(transport["provider_calls"] > 0 and not transport["errors"], "Missing/failed provider boundary calls")
                row["status"] = "PASS"
                meta["n_ok"] += 1
            except Exception as exc:
                row.update(status="FAIL", error=str(exc))
                meta["n_err"] += 1
                with log_path.open("a") as log:
                    log.write(f"\nSMOKE VALIDATION FAILED: {exc}\n")
            finally:
                row["duration_s"] = round(time.monotonic() - start, 2)
                writer.writerow(row)
                handle.flush()
                meta["jobs"][-1].update(row)
                meta_path.write_text(json.dumps(meta, indent=2))
                print(f"{group}/{job['name']}: {row['status']} ({mode}, {row['rows']} rows); {log_path}", flush=True)
                if row["error"]:
                    print(row["error"], flush=True)
    meta.update(completed=meta["n_err"] == 0, duration_s=round(time.monotonic() - t0, 2))
    meta_path.write_text(json.dumps(meta, indent=2))
    expect(meta["n_err"] == 0, f"{meta['n_err']} smoke test(s) failed; report: {meta_path}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=(*GROUPS, "all"), default="all")
    parser.add_argument("--live", action="store_true", help="Make paid model calls; Phase 3 also starts a local browser/storefront")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--direct-model", default="gpt-4.1-mini")
    parser.add_argument("--routed-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--checkout-budget", type=float, default=0.0,
                        help="Per-trial USD cap for Phase 3 checkouts; 0 (default) means no cap")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    failures = []
    for group in GROUPS if args.group == "all" else [args.group]:
        try:
            run_group(group, args.output_root, live=args.live, direct_model=args.direct_model,
                      routed_model=args.routed_model, checkout_budget=args.checkout_budget, timeout=args.timeout)
        except AssertionError as exc:
            failures.append(str(exc))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
