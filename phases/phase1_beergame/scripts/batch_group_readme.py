#!/usr/bin/env python3
"""Generate batch-group README reports for MIT Beer Game runs."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def collect_runs_for_batch(results_dir: Path, batch_id: str) -> list[dict]:
    """Collect run metadata for a specific batch id from run folders."""
    rows: list[dict] = []
    if not results_dir.exists():
        return rows

    for run_dir in sorted(results_dir.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        sim_config = _read_json(run_dir / "sim_config.json") or {}
        batch = sim_config.get("batch", {}) or {}
        if str(batch.get("batch_id", "")) != str(batch_id):
            continue
        final = sim_config.get("final_results", {}) or {}
        model = sim_config.get("model_settings", {}) or {}
        rows.append(
            {
                "run_dir": run_dir.name,
                "provider": model.get("provider", "n/a"),
                "model_name": model.get("model_name", "n/a"),
                "cost_usd": final.get("total_cost_usd", 0.0),
                "tokens": final.get("total_tokens", 0),
                "run_started_at": sim_config.get("run_started_at"),
                "run_finished_at": sim_config.get("run_finished_at"),
                "combined_plot_rel": f"../{run_dir.name}/combined_plots.png",
                "has_combined_plot": (run_dir / "combined_plots.png").exists(),
            }
        )
    return rows


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _build_markdown(batch_summary: dict, runs: list[dict]) -> str:
    batch_id = batch_summary.get("batch_id", "unknown_batch")
    lines: list[str] = []
    lines.append(f"# Batch Group Report: {batch_id}")
    lines.append("")
    lines.append(f"- Generated at: {dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- Batch Tag: {_fmt(batch_summary.get('batch_tag'))}")
    lines.append(f"- Status: {_fmt(batch_summary.get('batch_status'))}")
    lines.append(f"- Started: {_fmt(batch_summary.get('batch_started_at'))}")
    lines.append(f"- Finished: {_fmt(batch_summary.get('batch_finished_at'))}")
    lines.append(f"- Completed Runs: {_fmt(batch_summary.get('completed_runs'))}")
    lines.append(f"- Successful Runs: {_fmt(batch_summary.get('successful_runs'))}")
    lines.append(f"- Failed Runs: {_fmt(batch_summary.get('failed_runs'))}")
    lines.append("")
    lines.append("## Batch Notes")
    lines.append("")
    lines.append(_fmt(batch_summary.get("batch_notes", "")).strip() or "n/a")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    lines.append("| Run | Provider | Model | Cost (USD) | Tokens | Started | Finished |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for row in runs:
        lines.append(
            "| "
            f"{_fmt(row.get('run_dir'))} | "
            f"{_fmt(row.get('provider'))} | "
            f"{_fmt(row.get('model_name'))} | "
            f"{_fmt(row.get('cost_usd'))} | "
            f"{_fmt(row.get('tokens'))} | "
            f"{_fmt(row.get('run_started_at'))} | "
            f"{_fmt(row.get('run_finished_at'))} |"
        )
    if not runs:
        lines.append("| (no matching runs found) | n/a | n/a | n/a | n/a | n/a | n/a |")
    lines.append("")
    lines.append("## Combined Plots")
    lines.append("")
    if not runs:
        lines.append("No runs were found for this batch id.")
    else:
        for row in runs:
            lines.append(f"### {row['run_dir']}")
            lines.append("")
            if row.get("has_combined_plot"):
                lines.append(f"![{row['run_dir']} combined plot]({row['combined_plot_rel']})")
            else:
                lines.append("_combined_plots.png not found for this run._")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def generate_batch_group_readme(batch_id: str, batch_groups_dir: Path, results_dir: Path) -> Path:
    """Create or update README markdown for a batch group."""
    batch_summary_path = batch_groups_dir / f"{batch_id}.json"
    batch_summary = _read_json(batch_summary_path) or {"batch_id": batch_id}
    runs = collect_runs_for_batch(results_dir, batch_id)
    output_path = batch_groups_dir / f"{batch_id}_README.md"
    output_path.write_text(_build_markdown(batch_summary, runs), encoding="utf-8")
    return output_path

