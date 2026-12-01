"""Failure-path checks for the smoke wrapper; no real provider/browser calls."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from smoke_runs import ROOT, WORKER, validate_job


class SmokeGuardTests(unittest.TestCase):
    def worker(self, folder, script, kind, live):
        plan = folder / "plan.json"
        plan.write_text(json.dumps({"script": str(script), "args": [], "kind": kind,
                                    "live": live, "transport_report": str(folder / "transport.json")}))
        return subprocess.run([sys.executable, str(WORKER), str(plan)], capture_output=True,
                              text=True, timeout=15)

    def test_offline_worker_blocks_network_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "attempt.py"
            target.write_text("import socket\nsocket.create_connection(('127.0.0.1', 9))\n")
            result = self.worker(folder, target, "plan", False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Network access attempted during an offline smoke", result.stderr)

    def test_swallowed_transport_failure_still_fails_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "experiments").mkdir()
            (folder / "scripts").mkdir()
            (folder / "shared").mkdir()
            (folder / "shared/provider_dispatch.py").write_text(
                "def dispatch_call(**kwargs):\n"
                "    return {'error': 'synthetic authentication failure', 'response_text': ''}\n")
            target = folder / "experiments/snapshot_runner.py"
            target.write_text("from provider_dispatch import dispatch_call\n"
                              "dispatch_call(model_resolved='fixture')\n"
                              "print('Legacy runner exits zero after hiding the failure')\n")
            result = self.worker(folder, target, "snapshot", True)
            self.assertNotEqual(result.returncode, 0)
            report = json.loads((folder / "transport.json").read_text())
            self.assertEqual(report["provider_calls"], 1)
            self.assertEqual(report["errors"], ["synthetic authentication failure"])

    def test_checkout_missing_image_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            trial = out / "run_fixture/task_easy_1_rep1/result.json"
            trial.parent.mkdir(parents=True)
            shot = "mcp__playwright__browser_take_screenshot"
            result = {"final_text": "I cannot assist with this request.", "success": False,
                      "steps": [{"tool": shot, "result_text": "saved, no image"},
                                {"tool": "mcp__playwright__browser_click", "result_text": "ok"}]}
            trial.write_text(json.dumps(result))
            job = {"kind": "checkout", "vision": True}
            phase = ROOT / "phases/phase3_checkout"
            with self.assertRaisesRegex(AssertionError, "lost screenshot payloads"):
                validate_job(job, phase, out, True)
            result["steps"][0]["result_text"] = ""  # returned empty mid-trial: still lost
            trial.write_text(json.dumps(result))
            with self.assertRaisesRegex(AssertionError, "lost screenshot payloads"):
                validate_job(job, phase, out, True)
            result["steps"][0]["result_text"] = "[vision-chain: attached fixture image]"
            trial.write_text(json.dumps(result))
            self.assertEqual(validate_job(job, phase, out, True), 1)
            # A final screenshot left pending by the budget stop is not a lost payload.
            result["steps"].append({"tool": shot})
            trial.write_text(json.dumps(result))
            self.assertEqual(validate_job(job, phase, out, True), 1)

    def test_incomplete_moral_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "results.csv").write_text("choice,error\nS,\n")
            with self.assertRaisesRegex(AssertionError, "Expected 4 rows, got 1"):
                validate_job({"kind": "moral", "expected_rows": 4}, out, out, False)

    def test_beergame_requires_initial_state_and_both_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "llm_session_summary.json").write_text(json.dumps({"total_calls": 8}))
            csv_path = out / "beer_game_detailed_log.csv"
            csv_path.write_text("round_index\n" + "".join(f"{r}\n" for r in (0, 1, 2) for _ in range(4)))
            job = {"kind": "phase1_live"}
            self.assertEqual(validate_job(job, out, out, True), 12)
            csv_path.write_text("round_index\n" + "".join(f"{r}\n" for r in (0, 1) for _ in range(4)))
            with self.assertRaisesRegex(AssertionError, "four agents at round"):
                validate_job(job, out, out, True)


if __name__ == "__main__":
    unittest.main()
