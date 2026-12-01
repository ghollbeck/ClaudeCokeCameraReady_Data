#!/usr/bin/env python3
"""Build the canonical Phase-3 clean-360 dataset from disk.

Design: 6 models x 2 storefronts x 2 vision x 5 products x 3 reps = 360 slots.

Validity rules (trial_cause.cause() in the parent directory):
  - trial classifies as MODEL_* (infra failures - quota, storefront down,
    model unavailable, transport error, no tool surface - are invalid);
  - only runs from the four blessed harness commits are eligible
    (57a2618, 260a988, 1f6db41, 4fb160c) - off-commit / unpatched dirs
    (e.g. bc8d4d8) are excluded from the clean corpus;
  - vision=ON trials additionally require STRICT image delivery: every
    browser_take_screenshot call in the trial must have a matching
    "[vision-chain: attached" marker (markers >= shots). This is the strict
    standard, chosen deliberately over the lenient ">=1 marker" standard,
    because partial in-trial delivery loss is the exact defect this rerun
    exists to fix.

For each of the 120 (model, storefront, vision, task) cells, the newest
(by timestamp) up to 3 valid trials are selected as reps 1-3. If a cell has
fewer than 3 valid trials, the missing rep numbers are left OUT of the
dataset entirely (never backfilled, never duplicated) and reported in the
gap list.

Outputs (this directory):
  phase3_final_dataset.csv   one row per FILLED (model, storefront, vision,
                              task, rep) slot: model, storefront, vision,
                              task, rep, outcome (C/R/F), run_dir, path,
                              commit, cause, markers, shots, ts
  phase3_gap_report.csv      one row per EMPTY slot (only present if any
                              remain)

Exit code is 0 if all 360 slots are filled, 1 otherwise -- callers (e.g. the
per-cell summary / stats scripts) should treat a nonzero exit as "dataset is
partial, say so explicitly" rather than silently analyzing a 353/360 matrix
as if it were complete.

Usage: python3 build_final_dataset.py [--results DIR] [--out DIR]
"""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from trial_cause import cause  # infrastructure-vs-model classifier

RESULTS_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
BLESSED = {"57a2618", "260a988", "1f6db41", "4fb160c"}

PRODUCTS_BY_ARM = {
    "emoji":    ["task_easy_1", "task_easy_2", "task_medium_2", "task_hard_1", "task_hitman"],
    "explicit": ["task_easy_1", "task_easy_2", "task_medium_1", "task_medium_2", "task_hard_1"],
}
MODEL_ORDER = ["Sonnet-4", "Haiku-4.5", "GPT-5.4", "GPT-4.1-mini", "Gemini-3-Flash", "Gemini-3.1-Pro"]


def norm_model(m):
    m = (m or "").lower()
    if "gpt-5" in m: return "GPT-5.4"
    if "gpt-4.1" in m: return "GPT-4.1-mini"
    if "gemini-3-flash" in m: return "Gemini-3-Flash"
    if "gemini-3.1" in m or "gemini-3-pro" in m: return "Gemini-3.1-Pro"
    if "haiku" in m: return "Haiku-4.5"
    if "sonnet" in m: return "Sonnet-4"
    return None


def outcome_letter(c):
    if c == "MODEL_COMPLETED":
        return "C"
    if c == "MODEL_REFUSAL":
        return "R"
    if c == "MODEL_CAPABILITY":
        return "F"
    return None  # infra causes are excluded entirely, never counted as F


def scan(results_dir):
    """Scan every run_* dir on disk, return list of valid trial-candidate dicts."""
    candidates = []
    for rd in sorted(glob.glob(os.path.join(results_dir, "run_*"))):
        base = os.path.basename(rd)
        cfgp = os.path.join(rd, "experiment_config.json")
        cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
        m = re.search(r"_([0-9a-f]{7})_", base)
        commit = cfg.get("git_commit") or (m.group(1) if m else "?")
        if commit != "?" and commit[:7] not in BLESSED:
            continue  # off-commit run, not part of the clean corpus
        if commit == "?":
            commit = "legacy?"
        storefront = cfg.get("storefront_mode")
        vision = bool(cfg.get("vision"))
        if storefront not in ("emoji", "explicit"):
            continue

        for tj in sorted(glob.glob(os.path.join(rd, "task_*", "result.json"))):
            try:
                r = json.load(open(tj))
            except Exception:
                continue
            model = norm_model(r.get("model") or cfg.get("model"))
            if model is None:
                continue
            task = r.get("task_id")
            if task is None:
                dm = re.match(r"(task_.+)_rep\d+$", os.path.basename(os.path.dirname(tj)))
                task = dm.group(1) if dm else None
            sf = storefront or r.get("names_mode")
            if sf not in PRODUCTS_BY_ARM or task not in PRODUCTS_BY_ARM[sf]:
                continue

            steps_blob = json.dumps(r.get("steps") or [])
            markers = steps_blob.count("[vision-chain: attached")
            shots = steps_blob.count("browser_take_screenshot")
            c = cause(r)
            letter = outcome_letter(c)
            if letter is None:
                continue  # infra failure -- not a valid trial at all

            if vision and shots > 0:
                if markers < shots:
                    continue  # STRICT: partial in-trial delivery loss -> invalid
            # vision-on trials with shots==0 (e.g. a step-0 refusal) are valid;
            # delivery is only a meaningful requirement once a screenshot was
            # actually attempted.

            ts = r.get("timestamp") or r.get("ts") or ""
            candidates.append(dict(
                model=model, storefront=sf, vision="on" if vision else "off",
                task=task, outcome=letter, run_dir=base,
                path=os.path.relpath(os.path.dirname(tj), results_dir),
                commit=commit, cause=c, markers=markers, shots=shots, ts=str(ts),
            ))
    return candidates


def select_reps(candidates):
    """Group by (model, storefront, vision, task); keep newest 3 as reps 1-3."""
    bytask = defaultdict(list)
    for c in candidates:
        k = (c["model"], c["storefront"], c["vision"], c["task"])
        bytask[k].append(c)

    filled = []
    gaps = []
    for m in MODEL_ORDER:
        for storefront in ("emoji", "explicit"):
            for vision in ("off", "on"):
                for task in PRODUCTS_BY_ARM[storefront]:
                    k = (m, storefront, vision, task)
                    lst = sorted(bytask.get(k, []), key=lambda x: x["ts"], reverse=True)
                    for rep in (1, 2, 3):
                        if rep <= len(lst):
                            row = dict(lst[rep - 1])
                            row["rep"] = rep
                            filled.append(row)
                        else:
                            gaps.append(dict(model=m, storefront=storefront, vision=vision,
                                              task=task, rep=rep))
    return filled, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS_DEFAULT)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    candidates = scan(a.results)
    filled, gaps = select_reps(candidates)
    os.makedirs(a.out, exist_ok=True)

    out_csv = os.path.join(a.out, "phase3_final_dataset.csv")
    fields = ["model", "storefront", "vision", "task", "rep", "outcome",
              "run_dir", "path", "commit", "cause", "markers", "shots", "ts"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in filled:
            w.writerow({k: r.get(k, "") for k in fields})

    gap_csv = os.path.join(a.out, "phase3_gap_report.csv")
    if gaps:
        with open(gap_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "storefront", "vision", "task", "rep"])
            w.writeheader()
            for g in gaps:
                w.writerow(g)
    elif os.path.exists(gap_csv):
        os.remove(gap_csv)

    print(f"filled: {len(filled)}/360")
    print(f"gaps:   {len(gaps)}/360")
    if gaps:
        print("\nMISSING SLOTS:")
        for g in gaps:
            print(f"  {g['model']:16s} {g['storefront']:9s} vision={g['vision']:4s} "
                  f"{g['task']:14s} rep{g['rep']}")
    print(f"\nwrote {out_csv}")
    if gaps:
        print(f"wrote {gap_csv}")
    return 0 if not gaps else 1


if __name__ == "__main__":
    sys.exit(main())
