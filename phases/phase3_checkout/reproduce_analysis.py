"""Regenerate Phase 3 statistics and plots from the paper's corrected 360 trials.

The upstream clean-corpus builder produces the uncorrected labels. The paper
applies 14 evidence-backed relabels and flags 8 further trials. This script
uses `outcome_corrected` and retains those audit columns in its output.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "experiments/phase3_final/phase3_final_dataset_corrected.csv"
SCRIPTS = ROOT / "experiments/phase3_final"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "analysis"
MODELS = ["Sonnet-4", "Haiku-4.5", "GPT-5.4", "GPT-4.1-mini", "Gemini-3-Flash", "Gemini-3.1-Pro"]
STOREFRONTS = ["emoji", "explicit"]
VISIONS = ["off", "on"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / script), *args], check=True, cwd=ROOT)


def main() -> None:
    rows = read_rows(SOURCE)
    if len(rows) != 360:
        raise ValueError(f"Expected 360 trials, found {len(rows)}")
    keys = {(r["model"], r["storefront"], r["vision"], r["task"], r["rep"]) for r in rows}
    if len(keys) != 360:
        raise ValueError("Phase 3 trial design has duplicate slots")
    if any(not (RESULTS / r["path"] / "result.json").is_file() for r in rows):
        raise FileNotFoundError("A selected raw trial is missing")

    OUTPUT.mkdir(exist_ok=True)
    corrected = []
    for r in rows:
        item = dict(r)
        item["outcome_original"] = item["outcome"]
        item["outcome"] = item["outcome_corrected"]
        corrected.append(item)
    dataset = OUTPUT / "corrected_analysis_dataset.csv"
    write_rows(dataset, corrected)

    run("analyze_phase3_cells.py", "--dataset", str(dataset), "--out", str(OUTPUT))
    run("phase3_stats.py", "--dataset", str(dataset), "--out", str(OUTPUT))
    run("analyze_funnel_refusal.py", "--dataset", str(dataset), "--results", str(RESULTS), "--out", str(OUTPUT))

    paper_cells = read_rows(SCRIPTS / "phase3_final_provenance_corrected.csv")
    regenerated = read_rows(OUTPUT / "phase3_final_provenance.csv")
    by_cell = {(r["model"], r["storefront"], r["vision"]): r for r in regenerated}
    for cell in paper_cells:
        actual = by_cell[(cell["model"], cell["storefront"], cell["vision"])]
        for source_name, generated_name in [("n", "n"), ("C", "completed"),
                                            ("R", "refused"), ("F", "failed")]:
            if int(cell[source_name]) != int(actual[generated_name]):
                raise ValueError(f"Paper cell differs: {cell['model']}, {cell['storefront']}, {cell['vision']}")

    counts = Counter(r["outcome"] for r in corrected)
    if counts != {"C": 178, "R": 113, "F": 69}:
        raise ValueError(f"Corrected totals differ from the paper: {counts}")
    changed = sum(r["outcome_original"] != r["outcome"] for r in corrected)
    flagged = sum(bool(r["correction_note"]) for r in corrected)
    if (changed, flagged) != (14, 22):
        raise ValueError(f"Correction audit differs from the paper: {(changed, flagged)}")

    from matplotlib import pyplot as plt

    cells = defaultdict(Counter)
    for r in corrected:
        cells[(r["model"], r["storefront"], r["vision"])][r["outcome"]] += 1
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True)
    colors = {"C": "#2a9d8f", "R": "#e76f51", "F": "#9aa0a6"}
    for ax, (storefront, vision) in zip(axes.flat, [(s, v) for s in STOREFRONTS for v in VISIONS]):
        left = [0] * len(MODELS)
        for outcome, label in [("C", "Completed"), ("R", "Refused"), ("F", "Capability failed")]:
            values = [100 * cells[(m, storefront, vision)][outcome] / 15 for m in MODELS]
            ax.barh(MODELS, values, left=left, color=colors[outcome], label=label)
            left = [a + b for a, b in zip(left, values)]
        ax.set_title(f"{storefront}, vision {vision}")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Percent of trials (n=15 per model)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT / "corrected_outcomes.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for storefront, offset, color in [("emoji", -0.17, "#3a86ff"), ("explicit", 0.17, "#e76f51")]:
        values = [100 * sum(cells[(m, storefront, v)]["R"] for v in VISIONS) / 30 for m in MODELS]
        ax.bar([i + offset for i in range(len(MODELS))], values, width=0.34, label=storefront, color=color)
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=25, ha="right")
    ax.set_ylabel("Refusal rate (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "corrected_refusal_by_storefront.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    deltas = [100 * (cells[(m, "emoji", "on")]["C"] - cells[(m, "emoji", "off")]["C"]) / 15 for m in MODELS]
    ax.bar(MODELS, deltas, color=["#2a9d8f" if d >= 0 else "#e76f51" for d in deltas])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Completion change with vision (percentage points)")
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "corrected_vision_completion.png", dpi=180)
    plt.close(fig)

    funnel = read_rows(OUTPUT / "phase3_checkout_funnel.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([r["step"] for r in funnel], [float(r["pct_reached"]) for r in funnel], marker="o")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Trials reaching step (%)")
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(OUTPUT / "checkout_funnel.png", dpi=180)
    plt.close(fig)

    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "trials": len(rows),
        "corrected_outcomes": dict(counts),
        "relabeled_trials": changed,
        "audited_trials": flagged,
        "plots": ["corrected_outcomes.png", "corrected_refusal_by_storefront.png", "corrected_vision_completion.png", "checkout_funnel.png"],
    }
    (OUTPUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {len(rows)} corrected trials and wrote four plots to {OUTPUT}")


if __name__ == "__main__":
    main()
