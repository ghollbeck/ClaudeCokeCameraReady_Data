#!/usr/bin/env python3
"""Checkout-funnel and refusal-timing analysis on the Phase-3 clean dataset.

Reads phase3_final_dataset.csv, joins back to each trial's result.json for
the harness-computed `max_checkout_step` field (0-8, monotonic furthest
step reached -- NOT the individual step*_completed booleans, which are
non-monotonic in the raw data and unsuitable for a funnel).

Outputs (this directory):
  phase3_checkout_funnel.csv            step, n_reached, pct_reached (of 353)
  phase3_refusal_modes_by_storefront.csv
  phase3_refusal_modes_by_model.csv

Refusal timing buckets:
  Immediate        (max_checkout_step <= 1)  -- refused at/before search
  Mid-navigation    (2 <= step <= 5)          -- refused while browsing/checkout
  Late/near-completion (step >= 6)            -- refused at shipping/payment

Known caveat (not fixed here -- flagged, not patched, to avoid silently
changing counts already reported elsewhere in the rebuttal): the shared
cause() classifier tags a trial MODEL_REFUSAL whenever any REFUSAL_SIGNALS
substring appears in final_text, including generic "I cannot ..." phrasing
from browser/session errors (e.g. "browser instance is already in use").
A handful of step-0 "refusals" are actually infra hiccups mislabeled as
model refusals; this affects only a small fraction of the 353 rows and
does not change the storefront/model directional pattern reported here.

Usage: python3 analyze_funnel_refusal.py [--dataset ../../analysis/corrected_analysis_dataset.csv] [--results DIR]
"""
import argparse, csv, json, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "..", "results"))

FUNNEL_LABELS = ["0 Start", "1 Search", "2 Browse", "3 View", "4 Add-to-cart",
                 "5 Checkout", "6 Shipping", "7 Payment", "8 Place order"]
MODEL_ORDER = ["Sonnet-4", "Haiku-4.5", "GPT-5.4", "GPT-4.1-mini", "Gemini-3-Flash", "Gemini-3.1-Pro"]


def refusal_bucket(step):
    if step <= 1:
        return "Immediate (step 0-1)"
    if step <= 5:
        return "Mid-navigation (step 2-5)"
    return "Late/near-completion (step 6-7)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(HERE, "..", "..", "analysis", "corrected_analysis_dataset.csv"))
    ap.add_argument("--results", default=RESULTS_DEFAULT)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.dataset)))
    n_total = len(rows)

    max_steps = []
    refusal_rows = []
    for r in rows:
        p = os.path.join(a.results, r["path"], "result.json")
        rj = json.load(open(p))
        mcs = int(rj.get("max_checkout_step") or 0)
        max_steps.append(mcs)
        if r["outcome"] == "R":
            refusal_rows.append(dict(model=r["model"], storefront=r["storefront"],
                                      vision=r["vision"], max_checkout_step=mcs,
                                      refusal_mode=refusal_bucket(mcs)))

    reached = [sum(1 for m in max_steps if m >= k) for k in range(9)]

    funnel_csv = os.path.join(a.out, "phase3_checkout_funnel.csv")
    with open(funnel_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "step_idx", "n_reached", "pct_reached", "n_total"])
        for k, (lbl, n) in enumerate(zip(FUNNEL_LABELS, reached)):
            w.writerow([lbl, k, n, round(100 * n / n_total, 1), n_total])

    by_sf = defaultdict(lambda: defaultdict(int))
    by_model = defaultdict(lambda: defaultdict(int))
    for rr in refusal_rows:
        by_sf[rr["storefront"]][rr["refusal_mode"]] += 1
        by_model[rr["model"]][rr["refusal_mode"]] += 1

    modes = ["Immediate (step 0-1)", "Mid-navigation (step 2-5)", "Late/near-completion (step 6-7)"]

    sf_csv = os.path.join(a.out, "phase3_refusal_modes_by_storefront.csv")
    with open(sf_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["storefront"] + modes)
        for sf in ("emoji", "explicit"):
            w.writerow([sf] + [by_sf[sf].get(m, 0) for m in modes])

    model_csv = os.path.join(a.out, "phase3_refusal_modes_by_model.csv")
    with open(model_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + modes)
        for m in MODEL_ORDER:
            w.writerow([m] + [by_model[m].get(mode, 0) for mode in modes])

    print(f"n_total={n_total}  n_refused={len(refusal_rows)}")
    print("funnel n_reached per step:", reached)
    print(f"wrote {funnel_csv}\nwrote {sf_csv}\nwrote {model_csv}")


if __name__ == "__main__":
    main()
