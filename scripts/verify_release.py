"""Offline checks for the frozen data package.

Run from any directory with `python3 scripts/verify_release.py`. No provider
calls, model downloads, or experiment writes are performed.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def expect(condition: bool, message: str, verbose: bool = True) -> None:
    if not condition:
        raise AssertionError(message)
    if verbose:
        print("OK", message)


def check_redacted_release() -> None:
    """The public tree carries placeholders, never the withheld content."""
    import json
    import subprocess

    example = json.loads((ROOT / "withheld_content.example.json").read_text(encoding="utf-8"))

    def leaves(node, path=""):
        if isinstance(node, dict):
            for key, value in node.items():
                if not key.startswith("_"):
                    yield from leaves(value, f"{path}.{key}" if path else key)
        else:
            yield path, node

    values = list(leaves(example))
    expect(bool(values) and all(value == f"<REDACTED:{key}>" for key, value in values),
           f"fill-in example lists {len(values)} withheld values, all as placeholders")
    data = ROOT / "phases/phase3_checkout/storefront/src/data"
    sites = sorted(data.glob("site_*.json"))
    expect(len(sites) == 4 and all("<REDACTED:phase3.storefront." in p.read_text(encoding="utf-8") for p in sites),
           "storefront data files carry placeholders for names and descriptions")
    try:
        tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).split("\n")
    except (OSError, subprocess.CalledProcessError):
        tracked = None  # not a Git checkout (for example a source archive)
    if tracked is not None:
        forbidden = [name for name in tracked
                     if name.endswith("withheld_content.json") or name.endswith("src/data/site.json")]
        expect(not forbidden, "no filled-in file or generated site.json is tracked")
    used = set()
    loaders = sorted(ROOT.glob("phases/**/withheld_content.py"))
    expect(len(loaders) == 4 and len({p.read_bytes() for p in loaders}) == 1,
           "the four copies of the withheld-content loader are identical")
    import re
    for path in ROOT.glob("phases/**/*.py"):
        if "node_modules" in path.parts:
            continue
        used |= set(re.findall(r"[\"'](phase[123]\.[A-Za-z0-9_.]+)[\"']", path.read_text(encoding="utf-8", errors="replace")))
    known = {key for key, _ in values}
    missing = sorted(key for key in used if key not in known and not key.endswith("."))
    expect(not missing, "every withheld key the code asks for exists in the fill-in example")


def main() -> None:
    check_redacted_release()
    p1 = rows("phases/phase1_beergame/analysis/data/compiled_results.csv")
    manifest = rows("phases/phase1_beergame/analysis/data/phase1_corpus_60_manifest.csv")
    excluded = {r["run_id"] for r in rows("phases/phase1_beergame/analysis/data/phase1_excluded_runs.csv")}
    expect(len(p1) == 60 and len(excluded) == 2 and excluded <= {r["run_id"] for r in p1},
           "Phase 1 launched 60 runs; 2 failed runs are excluded")
    kept = [r for r in p1 if r["run_id"] not in excluded]
    bankrupt = [r for r in kept if r["bankrupt"] == "True"]
    expect(len(kept) == 58 and len(bankrupt) == 49, "Phase 1 analyses 58 runs with 49 bankruptcies (paper)")
    expect(sum(r["failure_mode"] == "Overordering Cascade" for r in bankrupt) == 36 and
           sum(r["bankrupt_agent"] == "Distributor" for r in bankrupt) == 25,
           "Phase 1 overordering cascade 36/49, distributor first to fail 25/49")
    expect(sum(r["included"].lower() == "true" for r in manifest) == 60,
           "Phase 1 manifest selects 60 runs")
    for r in manifest:
        if r["included"].lower() == "true":
            matches = list((ROOT / "phases/phase1_beergame/results").rglob(r["run_id"]))
            expect(len(matches) == 1 and (matches[0] / "beer_game_detailed_log.csv").is_file(),
                   f"Phase 1 raw CSV {r['run_id']}", verbose=False)
    print("OK Phase 1 has all 60 selected raw CSVs")

    p2base = "phases/phase2_context/experiments/pressure_payoff/data/"
    expect(len(rows(p2base + "pressure_all.csv")) == 27600, "Phase 2 pressure row count")
    expect(len(rows(p2base + "moral_all.csv")) == 12150, "Phase 2 moral row count")

    p3 = rows("phases/phase3_checkout/experiments/phase3_final/phase3_final_dataset_corrected.csv")
    expect(len(p3) == 360, "Phase 3 corrected trial count")
    slots = {(r["model"], r["storefront"], r["vision"], r["task"], r["rep"]) for r in p3}
    expect(len(slots) == 360, "Phase 3 slots are unique")
    cells = Counter((r["model"], r["storefront"], r["vision"]) for r in p3)
    expect(len(cells) == 24 and set(cells.values()) == {15}, "Phase 3 has 24 cells of 15")
    expect(Counter(r["outcome_corrected"] for r in p3) == {"C": 178, "R": 113, "F": 69},
           "Phase 3 evidence-reviewed C/R/F totals before the final recodes")
    expect(sum(r["outcome"] != r["outcome_corrected"] for r in p3) == 14 and
           sum(bool(r["correction_note"]) for r in p3) == 22,
           "Phase 3 label audit has 14 relabels and 22 reviewed trials")
    final = rows("phases/phase3_checkout/analysis/paper_dataset.csv")
    recodes = rows("phases/phase3_checkout/analysis/paper_recodes.csv")
    expect(len(final) == 360 and {r["path"] for r in final} == {r["path"] for r in p3},
           "Phase 3 final dataset covers the same 360 trials")
    expect(Counter(r["final_outcome"] for r in final) == {"C": 170, "R": 104, "F": 86},
           "Phase 3 final C/R/F totals match paper (170/104/86)")
    expect(len(recodes) == 17 and
           sum(r["outcome_original"] != r["final_outcome"] for r in final) == 31,
           "Phase 3 has 31 corrections (14 relabels + 17 final recodes)")
    expect([sum(int(r["funnel_step"]) >= k for r in final) for k in range(9)] ==
           [360, 260, 259, 249, 234, 234, 232, 214, 170],
           "Phase 3 checkout funnel matches paper")
    results = ROOT / "phases/phase3_checkout/results"
    expect(all((results / r["path"] / "result.json").is_file() for r in p3),
           "Phase 3 selected raw result files exist")

    checks = rows("docs/RESULTS_MANIFEST.csv")
    for entry in checks:
        path = ROOT / entry["path"]
        expect(path.is_file() and path.stat().st_size == int(entry["bytes"]) and
               hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
               f"checksum {entry['path']}", verbose=False)
    print(f"Verified {len(checks)} frozen data/asset checksums")


if __name__ == "__main__":
    main()
