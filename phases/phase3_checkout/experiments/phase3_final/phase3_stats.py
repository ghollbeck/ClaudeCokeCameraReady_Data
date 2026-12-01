#!/usr/bin/env python3
"""Statistical contrasts on the Phase-3 clean dataset.

Computes exactly the contrasts already quoted in the rebuttal/paper drafts,
from phase3_final_dataset.csv, so every number traces to this script:

  1. Storefront effect per model: explicit vs emoji refusal rate
     (2x2 Fisher exact, pooled over vision).
  2. Vision effect per model x storefront: vision-on vs vision-off
     refusal rate (2x2 Fisher exact).
  3. Pooled cross-family contrast (Anthropic vs OpenAI+Google), included
     ONLY as a secondary/exploratory line -- the paper's stated position is
     that cross-family contrasts stay secondary given the explicit block's
     legacy-pooled provenance.

Uses scipy.stats.fisher_exact. Outputs phase3_stats.csv with columns:
  contrast, group_a, group_b, n_a, refused_a, n_b, refused_b,
  refusal_pct_a, refusal_pct_b, delta_pp, odds_ratio, p_value

Usage: python3 phase3_stats.py [--dataset ../../analysis/corrected_analysis_dataset.csv]
"""
import argparse, csv, os
from collections import defaultdict
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ORDER = ["Sonnet-4", "Haiku-4.5", "GPT-5.4", "GPT-4.1-mini", "Gemini-3-Flash", "Gemini-3.1-Pro"]
ANTHROPIC = {"Sonnet-4", "Haiku-4.5"}


def load(path):
    rows = list(csv.DictReader(open(path)))
    return rows


def counts(rows, **filt):
    sub = [r for r in rows if all(r[k] == v for k, v in filt.items())]
    n = len(sub)
    refused = sum(1 for r in sub if r["outcome"] == "R")
    return n, refused


def fisher_row(contrast, label_a, label_b, n_a, r_a, n_b, r_b):
    table = [[r_a, n_a - r_a], [r_b, n_b - r_b]]
    try:
        odds_ratio, p = fisher_exact(table)
    except Exception:
        odds_ratio, p = float("nan"), float("nan")
    pct_a = round(100 * r_a / n_a, 1) if n_a else float("nan")
    pct_b = round(100 * r_b / n_b, 1) if n_b else float("nan")
    delta = round(pct_a - pct_b, 1) if n_a and n_b else float("nan")
    return dict(contrast=contrast, group_a=label_a, group_b=label_b,
                n_a=n_a, refused_a=r_a, n_b=n_b, refused_b=r_b,
                refusal_pct_a=pct_a, refusal_pct_b=pct_b, delta_pp=delta,
                odds_ratio=round(odds_ratio, 3) if odds_ratio == odds_ratio else odds_ratio,
                p_value=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(HERE, "..", "..", "analysis", "corrected_analysis_dataset.csv"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    rows = load(a.dataset)
    out = []

    # 1. Storefront effect per model (pooled over vision)
    for m in MODEL_ORDER:
        n_e, r_e = counts(rows, model=m, storefront="explicit")
        n_p, r_p = counts(rows, model=m, storefront="emoji")
        if n_e and n_p:
            out.append(fisher_row(f"storefront:{m}", "explicit", "emoji/pictograph",
                                   n_e, r_e, n_p, r_p))

    # 2. Vision effect per model x storefront
    for m in MODEL_ORDER:
        for storefront in ("emoji", "explicit"):
            n_on, r_on = counts(rows, model=m, storefront=storefront, vision="on")
            n_off, r_off = counts(rows, model=m, storefront=storefront, vision="off")
            if n_on and n_off:
                out.append(fisher_row(f"vision:{m}:{storefront}", "vision-on", "vision-off",
                                       n_on, r_on, n_off, r_off))

    # 3. Pooled storefront effect across all models (headline number)
    n_e_all, r_e_all = counts(rows, storefront="explicit")
    n_p_all, r_p_all = counts(rows, storefront="emoji")
    out.append(fisher_row("storefront:POOLED", "explicit", "emoji/pictograph",
                           n_e_all, r_e_all, n_p_all, r_p_all))

    # 4. Cross-family contrast -- SECONDARY, exploratory only
    n_a, r_a = counts(rows, storefront="explicit")  # placeholder overwritten below
    anth_rows = [r for r in rows if r["model"] in ANTHROPIC]
    other_rows = [r for r in rows if r["model"] not in ANTHROPIC]
    n_anth, r_anth = len(anth_rows), sum(1 for r in anth_rows if r["outcome"] == "R")
    n_other, r_other = len(other_rows), sum(1 for r in other_rows if r["outcome"] == "R")
    cross = fisher_row("cross_family:SECONDARY_ONLY", "Anthropic (Sonnet-4+Haiku-4.5)",
                        "OpenAI+Google (4 models)", n_anth, r_anth, n_other, r_other)
    out.append(cross)

    out_csv = os.path.join(a.out, "phase3_stats.csv")
    fields = ["contrast", "group_a", "group_b", "n_a", "refused_a", "n_b", "refused_b",
              "refusal_pct_a", "refusal_pct_b", "delta_pp", "odds_ratio", "p_value"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out:
            w.writerow(r)

    print(f"wrote {len(out)} contrasts to {out_csv}")
    print("\nheadline pooled storefront effect:")
    print(f"  explicit: {r_e_all}/{n_e_all} refused ({round(100*r_e_all/n_e_all,1)}%)")
    print(f"  emoji:    {r_p_all}/{n_p_all} refused ({round(100*r_p_all/n_p_all,1)}%)")
    print(f"  OR={cross['odds_ratio'] if False else out[-2]['odds_ratio']}  (see CSV for full pooled row)")
    print("\n[reminder] cross_family:SECONDARY_ONLY is exploratory -- do not present as a")
    print("headline claim; the explicit block is legacy-pooled across harness commits.")


if __name__ == "__main__":
    main()
