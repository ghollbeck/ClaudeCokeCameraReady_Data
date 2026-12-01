"""Refresh docs/RESULTS_MANIFEST.csv after a deliberate change to frozen files.

The manifest lists size and SHA-256 of the frozen data and assets that
``scripts/verify_release.py`` checks. This script recomputes the entries for
the paths already listed, drops paths that Git no longer tracks, and prints
what changed. It never adds a path by itself; pass ``--add PATH ...`` for that.

    python3 scripts/update_manifest.py            # report only
    python3 scripts/update_manifest.py --write    # rewrite the manifest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/RESULTS_MANIFEST.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--add", nargs="*", default=[])
    args = parser.parse_args()
    tracked = set(subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard"],
                                          cwd=ROOT, text=True).split("\n"))
    with MANIFEST.open(newline="") as handle:
        old = {row["path"]: row for row in csv.DictReader(handle)}
    rows, changed, dropped = [], [], []
    for path in sorted(set(old) | set(args.add)):
        file = ROOT / path
        if path not in tracked or not file.is_file():
            dropped.append(path)
            continue
        data = file.read_bytes()
        row = {"path": path, "bytes": str(len(data)), "sha256": hashlib.sha256(data).hexdigest()}
        if path not in old or old[path]["sha256"] != row["sha256"]:
            changed.append(path)
        rows.append(row)
    print(f"{len(rows)} entries; {len(changed)} changed or new; {len(dropped)} dropped")
    for label, items in (("changed", changed), ("dropped", dropped)):
        for path in items[:8]:
            print(f"  {label}: {path}")
        if len(items) > 8:
            print(f"  ... and {len(items) - 8} more {label}")
    if args.write:
        with MANIFEST.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
