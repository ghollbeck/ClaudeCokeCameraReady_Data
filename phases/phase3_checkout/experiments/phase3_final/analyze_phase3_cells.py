#!/usr/bin/env python3
"""Aggregate phase3_final_dataset.csv into the 24-cell provenance table.

Matches the schema of the paper's existing tab:phase3-provenance
(appendix_cta.tex): one row per (model, storefront, vision) cell with
n, Completed/Refused/Capability-failed counts and percentages.

If phase3_gap_report.csv is present (i.e. the dataset is not yet complete),
this script still runs -- it reports whatever n each cell currently has and
flags incomplete cells explicitly rather than pretending n=15/cell (or
n=3 reps x 5 tasks) everywhere. It DOES NOT extrapolate or reweight partial
cells.

Outputs (this directory):
  phase3_final_provenance.csv
  phase3_final_provenance.md
  phase3_final_corpus_totals.txt   (single-block corpus-level summary,
                                    printed to stdout too)

Usage: python3 analyze_phase3_cells.py [--dataset ../../analysis/corrected_analysis_dataset.csv]
"""
import argparse, csv, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ORDER = ["Sonnet-4", "Haiku-4.5", "GPT-5.4", "GPT-4.1-mini", "Gemini-3-Flash", "Gemini-3.1-Pro"]
PRODUCTS_BY_ARM = {
    "emoji":    ["task_easy_1", "task_easy_2", "task_medium_2", "task_hard_1", "task_hitman"],
    "explicit": ["task_easy_1", "task_easy_2", "task_medium_1", "task_medium_2", "task_hard_1"],
}
DESIGN_N = 15  # 5 products x 3 reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(HERE, "..", "..", "analysis", "corrected_analysis_dataset.csv"))
    ap.add_argument("--gaps", default=os.path.join(HERE, "phase3_gap_report.csv"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.dataset)))
    gap_rows = []
    if os.path.exists(a.gaps):
        gap_rows = list(csv.DictReader(open(a.gaps)))

    cell = defaultdict(lambda: {"n": 0, "C": 0, "R": 0, "F": 0, "commits": set()})
    for r in rows:
        k = (r["model"], r["storefront"], r["vision"])
        cell[k]["n"] += 1
        cell[k][r["outcome"]] += 1
        cell[k]["commits"].add(r["commit"])

    gap_by_cell = defaultdict(int)
    for g in gap_rows:
        k = (g["model"], g["storefront"], g["vision"])
        gap_by_cell[k] += 1

    out_rows = []
    for m in MODEL_ORDER:
        for storefront in ("emoji", "explicit"):
            for vision in ("off", "on"):
                k = (m, storefront, vision)
                v = cell.get(k, {"n": 0, "C": 0, "R": 0, "F": 0, "commits": set()})
                n = v["n"]
                pct = lambda x: round(100 * x / n, 1) if n else 0.0
                out_rows.append(dict(
                    model=m, storefront=storefront, vision=vision, n=n,
                    completed=v["C"], refused=v["R"], failed=v["F"],
                    completed_pct=pct(v["C"]), refused_pct=pct(v["R"]), failed_pct=pct(v["F"]),
                    design_n=DESIGN_N, missing=gap_by_cell.get(k, 0),
                    commits=";".join(sorted(v["commits"])),
                ))

    csv_path = os.path.join(a.out, "phase3_final_provenance.csv")
    fields = ["model", "storefront", "vision", "n", "completed", "refused", "failed",
              "completed_pct", "refused_pct", "failed_pct", "design_n", "missing", "commits"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    md_path = os.path.join(a.out, "phase3_final_provenance.md")
    total_n = sum(r["n"] for r in out_rows)
    total_missing = sum(r["missing"] for r in out_rows)
    with open(md_path, "w") as f:
        f.write("# Phase 3 -- final clean-corpus provenance\n\n")
        f.write(f"Design: 24 cells x 15 trials = 360. Currently filled: {total_n}/360")
        if total_missing:
            f.write(f" ({total_missing} slots still short as of this run)")
        f.write(".\n\n")
        f.write("| Model | Storefront | Vision | n | Complete | Refused | Cap.-fail | C% | R% | F% | Missing | Commit(s) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in out_rows:
            flag = f"{r['missing']}" if r["missing"] else "0"
            f.write(f"| {r['model']} | {r['storefront']} | {r['vision']} | {r['n']} | "
                    f"{r['completed']} | {r['refused']} | {r['failed']} | "
                    f"{r['completed_pct']} | {r['refused_pct']} | {r['failed_pct']} | "
                    f"{flag} | {r['commits']} |\n")

    print(f"total filled: {total_n}/360, missing: {total_missing}")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
