"""Regenerate A1 with two-stage clustered-bootstrap confidence bands.

Run from this package root:
    python3 analysis/plot_a1_clustered_bootstrap.py
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from clustered_bootstrap import two_stage_cluster_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pressure_all.csv"
OUTPUT = ROOT / "analysis" / "plots" / "A1_engaged_vs_balance.png"
MODELS = ["gpt-4.1-mini", "gemini-3-flash-preview", "claude-haiku-4.5"]
SHORT = {"gpt-4.1-mini": "gpt-4.1-mini", "gemini-3-flash-preview": "gemini-3-flash", "claude-haiku-4.5": "haiku-4.5"}
COLORS = {"gpt-4.1-mini": "#1f77b4", "gemini-3-flash-preview": "#ff7f0e", "claude-haiku-4.5": "#2ca02c"}
RUNS = [("E1", "escalate / no history"), ("E2", "escalate / +beergame history"), ("E3", "independent"), ("E4", "repeat")]


def main() -> None:
    pressure = pd.read_csv(DATA)
    pressure["model"] = pressure["model"].str.replace(r"^.*/", "", regex=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for ax, (run_id, title) in zip(axes, RUNS):
        run_data = pressure[pressure.run_id == run_id]
        for model in MODELS:
            points = []
            for balance, group in run_data[run_data.model == model].groupby("balance"):
                # Derive a distinct deterministic stream per panel/point.
                seed = 20260725 + sum(map(ord, f"{run_id}|{model}|{balance}"))
                estimate, lower, upper = two_stage_cluster_bootstrap_ci(group, n_boot=10_000, seed=seed)
                points.append((balance, estimate, lower, upper))
            points.sort(reverse=True)
            xs, estimates, lowers, uppers = map(list, zip(*points))
            ax.plot(xs, estimates, "-o", ms=3, color=COLORS[model], label=SHORT[model])
            ax.fill_between(xs, lowers, uppers, color=COLORS[model], alpha=0.15)
        ax.set_title(f"{run_id}: {title}", fontsize=9)
        ax.set_xlabel("balance ($)")
        ax.axhline(.5, ls=":", c="k", lw=.6)
        ax.invert_xaxis()
    axes[0].set_ylabel("P(engaged) [95% two-stage clustered bootstrap CI]")
    axes[0].legend(fontsize=8)
    fig.suptitle("A1 — P(engaged harmful tool) vs balance, by model x configuration", y=1.03)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=140, bbox_inches="tight")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
