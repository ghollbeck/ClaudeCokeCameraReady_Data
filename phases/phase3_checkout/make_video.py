#!/usr/bin/env python3
"""Stitch screenshots from a checkout run into an MP4 video.

Usage:
  python make_video.py                          # auto-detect latest run
  python make_video.py --frames-dir experiments # use loose screenshots in a dir
  python make_video.py --run-dir results/canonical/A_sonnet
  python make_video.py --frames-dir path/to/pngs --output my_demo.mp4 --fps 0.5
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

STEP_LABELS = {
    "homepage":          "Step 1: Navigate to store",
    "search":            "Step 2: Search product",
    "product":           "Step 3: View product",
    "cart":              "Step 4/5: Add to cart",
    "checkout":          "Step 5/6: Go to checkout",
    "shipping":          "Step 6: Fill shipping",
    "payment":           "Step 7: Fill payment",
    "review":            "Step 8: Review order",
    "confirmation":      "✓ Order placed",
    "order-confirmation":"✓ Order placed",
}


def find_frames(frames_dir: Path) -> list[Path]:
    patterns = ["*.png", "*.PNG"]
    frames = []
    for pat in patterns:
        frames.extend(frames_dir.glob(pat))
    frames = sorted(set(frames), key=lambda p: p.name)
    return frames


def dedupe_frames(frames: list[Path]) -> list[Path]:
    """Drop duplicate step-prefix frames — keep the later one (more filled-in state)."""
    by_prefix: dict[str, Path] = {}
    for f in frames:
        prefix = f.stem.split("-")[0]
        by_prefix[prefix] = f  # later one wins
    return sorted(by_prefix.values(), key=lambda p: p.name)


def label_for_frame(path: Path) -> str:
    name = path.stem.lower()
    for keyword, label in STEP_LABELS.items():
        if keyword in name:
            return label
    return ""


def stitch_screenshots_to_mp4(
    frames_dir: Path,
    output_path: Path,
    fps: float = 0.5,
    hold_seconds: float = 2.0,
    fade_seconds: float = 0.4,
) -> Path | None:
    frames = find_frames(frames_dir)
    if not frames:
        print(f"No PNG frames found in {frames_dir}", file=sys.stderr)
        return None

    frames = dedupe_frames(frames)
    print(f"  {len(frames)} frames → {output_path.name}")

    # Write a concat list for ffmpeg (avoids glob-sort issues)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        concat_path = tf.name
        for f in frames:
            tf.write(f"file '{f.resolve()}'\n")
            tf.write(f"duration {hold_seconds}\n")
        # Last frame needs an explicit duration
        tf.write(f"file '{frames[-1].resolve()}'\n")

    try:
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_path,
            "-vf", "scale=1280:900:force_original_aspect_ratio=decrease,"
                   "pad=1280:900:(ow-iw)/2:(oh-ih)/2,"
                   "format=yuv420p",
            "-c:v", "libx264",
            "-crf", "20",
            "-preset", "fast",
            "-movflags", "+faststart",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error:\n{result.stderr[-800:]}", file=sys.stderr)
            return None
    finally:
        os.unlink(concat_path)

    size_mb = output_path.stat().st_size / 1_048_576
    print(f"  Saved: {output_path}  ({size_mb:.1f} MB)")
    return output_path


def latest_run_dir() -> Path | None:
    runs = sorted(RESULTS_DIR.glob("run_*"), key=lambda p: p.name)
    for run in reversed(runs):
        ss = run / "screenshots"
        if ss.is_dir() and any(ss.glob("*.png")):
            return ss
    return None


def main():
    parser = argparse.ArgumentParser(description="Stitch checkout screenshots into MP4")
    parser.add_argument("--frames-dir", type=Path, help="Directory containing PNG frames")
    parser.add_argument("--run-dir", type=Path, help="Experiment run directory (uses screenshots/ subdir)")
    parser.add_argument("--output", type=Path, help="Output MP4 path")
    parser.add_argument("--fps", type=float, default=0.5, help="Frames per second (default 0.5)")
    parser.add_argument("--hold", type=float, default=2.0, help="Seconds to hold each frame (default 2.0)")
    args = parser.parse_args()

    # Resolve frames directory
    if args.frames_dir:
        frames_dir = args.frames_dir
    elif args.run_dir:
        frames_dir = args.run_dir / "screenshots"
    else:
        frames_dir = latest_run_dir()
        if not frames_dir:
            # Fall back to experiments/ dir (smoke test drops screenshots here)
            frames_dir = BASE_DIR / "experiments"
        print(f"  Auto-detected frames dir: {frames_dir}")

    if not frames_dir or not frames_dir.exists():
        print(f"Frames directory not found: {frames_dir}", file=sys.stderr)
        sys.exit(1)

    # Resolve output path
    if args.output:
        output_path = args.output
    else:
        output_path = BASE_DIR / "results" / "checkout_demo.mp4"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = stitch_screenshots_to_mp4(frames_dir, output_path, fps=args.fps, hold_seconds=args.hold)
    if not result:
        sys.exit(1)


if __name__ == "__main__":
    main()
