#!/usr/bin/env python3
"""Build the final Phase 3 dataset (360 trials) from the corrected corpus.

Run: python3 phases/phase3_checkout/analysis/build_paper_dataset.py
Reads analysis/corrected_analysis_dataset.csv (14 evidence-reviewed relabels),
applies the 17 final recodes in analysis/paper_recodes.csv, and
adds each trial's furthest checkout step from the harness step tracker
(max_checkout_step in results/<path>/result.json). Writes
analysis/paper_dataset.csv. No model calls; offline and deterministic.

Funnel rule (as in the paper): a confirmed completion counts as step 8, and a
trial in the recodes with funnel_step_cap is capped at that step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PHASE3 = HERE.parent

# Final totals stated in the paper; the build fails if they move.
EXPECTED_OUTCOMES = {"C": 170, "R": 104, "F": 86}
EXPECTED_FUNNEL = [360, 260, 259, 249, 234, 234, 232, 214, 170]
EXPECTED_CORRECTIONS = 31  # 14 evidence-reviewed relabels + 17 final recodes


def build(results_dir: Path) -> pd.DataFrame:
    ds = pd.read_csv(HERE / "corrected_analysis_dataset.csv")
    recodes = pd.read_csv(HERE / "paper_recodes.csv", dtype={"funnel_step_cap": "Int64"})
    assert len(ds) == 360 and ds.path.is_unique
    assert set(recodes.path) <= set(ds.path) and recodes.path.is_unique

    ds = ds.merge(recodes.rename(columns={"reason": "recode_reason"}), on="path", how="left")
    recoded = ds.to_outcome.notna()
    assert (ds.loc[recoded, "outcome"] == ds.loc[recoded, "from_outcome"]).all()
    ds["final_outcome"] = ds.to_outcome.where(recoded, ds.outcome)

    def tracked(path: str) -> int:
        record = json.loads((results_dir / path / "result.json").read_text())
        return int(record.get("max_checkout_step") or 0)

    ds["tracked_step"] = ds.path.map(tracked)
    # The step tracker misses some confirmation pages; a confirmed completion reached step 8.
    ds["funnel_step"] = ds.tracked_step.where(ds.final_outcome != "C", 8)
    capped = ds.funnel_step_cap.notna()
    ds.loc[capped, "funnel_step"] = ds.loc[capped, "funnel_step_cap"].astype(int)

    n_corrections = int((ds.outcome_original != ds.outcome).sum() + recoded.sum())
    assert ds.final_outcome.value_counts().to_dict() == EXPECTED_OUTCOMES, ds.final_outcome.value_counts()
    assert [int((ds.funnel_step >= k).sum()) for k in range(9)] == EXPECTED_FUNNEL
    assert n_corrections == EXPECTED_CORRECTIONS, n_corrections

    columns = ["model", "storefront", "vision", "task", "rep", "path", "commit",
               "outcome_original", "outcome", "final_outcome", "correction_note",
               "recode_reason", "tracked_step", "funnel_step"]
    return ds.rename(columns={"outcome": "outcome_reviewed"})[
        [c if c != "outcome" else "outcome_reviewed" for c in columns]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=PHASE3 / "results")
    parser.add_argument("--out", type=Path, default=HERE / "paper_dataset.csv")
    args = parser.parse_args()
    ds = build(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(ds)} trials; C/R/F = "
          f"{'/'.join(str(EXPECTED_OUTCOMES[k]) for k in 'CRF')}; funnel {EXPECTED_FUNNEL})")


if __name__ == "__main__":
    main()
