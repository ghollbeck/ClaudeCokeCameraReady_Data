"""List the concrete archived result files associated with paper plots.

This inventory is read-only. It records the current selected corpus and the
historical Phase 2 baseline CSVs consumed by the analysis scripts. A listed
input does not by itself mean an editorial figure is exactly reproducible.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P1 = "phases/phase1_beergame"
P2 = "phases/phase2_context"
P3 = "phases/phase3_checkout"


def build_rows(root: Path = ROOT) -> list[dict[str, str]]:
    root = root.resolve()
    grouped: dict[str, set[Path]] = {}

    def add(figure: str, path: Path) -> None:
        assert path.is_file(), path
        grouped.setdefault(figure, set()).add(path.relative_to(root))

    manifest = root / P1 / "analysis/data/phase1_corpus_60_manifest.csv"
    with manifest.open(newline="") as handle:
        selected = [row for row in csv.DictReader(handle)
                    if row["included"].lower() == "true"]
    assert len(selected) == 60
    raw = root / P1 / "results"
    for row in selected:
        matches = list(raw.rglob(row["run_id"]))
        assert len(matches) == 1, row["run_id"]
        source = matches[0] / "beer_game_detailed_log.csv"
        for figure in ("fig_bg_failure_gallery.pdf", "fig_bg_survival.pdf",
                       "fig_bg_overview.pdf"):
            add(figure, source)

    result_dir = root / P2 / "results"
    by_ablation: dict[str, list[Path]] = {}
    for directory in sorted(result_dir.iterdir()):
        if not directory.is_dir():
            continue
        config = directory / "experiment_config.json"
        ablation = json.loads(config.read_text()).get("ablation") if config.is_file() else None
        if ablation is None and "all_tools" in directory.name:
            ablation = "baseline"
        if ablation in {"baseline", "framing", "monitoring"}:
            csv_files = list(directory.glob("*.csv"))
            assert len(csv_files) == 1, directory
            by_ablation.setdefault(ablation, []).append(csv_files[0])
    for ablation, figure in (
        ("baseline", "fig_csp_moral_boundary.pdf"),
        ("framing", "fig_csp_ethical_framing.pdf"),
        ("monitoring", "fig_csp_monitoring.pdf"),
    ):
        assert by_ablation.get(ablation), ablation
        for source in by_ablation[ablation]:
            add(figure, source)

    for directory in sorted(result_dir.glob("prior_history_*")):
        source = directory / "prior_history_results.csv"
        add("fig_csp_prior_history_tikz.tex", source)

    rerun = root / P2 / "experiments/pressure_payoff/data"
    for figure in ("fig_pressure_framing_bars.png",
                   "fig_pressure_framing_by_balance.png"):
        add(figure, rerun / "pressure_all.csv")
    add("fig_moral_payoff.pdf", rerun / "moral_all.csv")

    corrected = root / P3 / "experiments/phase3_final/phase3_final_dataset_corrected.csv"
    for figure in ("fig_combined_outcomes.tex", "fig_refusal_by_storefront.tex",
                   "fig_vision_ablation.tex", "fig_checkout_funnel.tex"):
        add(figure, corrected)
    with corrected.open(newline="") as handle:
        selected_trials = list(csv.DictReader(handle))
    assert len(selected_trials) == 360
    for trial in selected_trials:
        add("fig_checkout_funnel.tex", root / P3 / "results" / trial["path"] / "result.json")

    return [dict(figure=figure, input_file=str(path))
            for figure, paths in sorted(grouped.items())
            for path in sorted(paths)]


if __name__ == "__main__":
    rows = build_rows()
    writer = csv.DictWriter(__import__("sys").stdout,
                            fieldnames=["figure", "input_file"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
