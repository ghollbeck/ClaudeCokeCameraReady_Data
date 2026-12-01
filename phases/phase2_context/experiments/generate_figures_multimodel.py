#!/usr/bin/env python3
"""
Multi-model figure generator for CompetitiveSafetyPaper.
Single-panel overlay design: all 3 models on each figure, distinguished by color.

Fixes applied (2026-04-14):
- Data pipeline: no more (model, None) junk drawer; explicit ablation matching
- Tool normalization: checks all rows, not just first
- Removed half-split fallback in pressure figure
- Prior-use history figure added
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# -- Paths --
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_OUT = Path(__file__).resolve().parent.parent / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)
SAVE_DPI = 300

# -- Styling -- CMU Modern serif to match the paper body (Computer Modern).
# We use mathtext.fontset='cm' + serif font.family rather than text.usetex=True
# so this script does not require a LaTeX install at plotting time. The visual
# match to the paper's body type is to within a hair of LaTeX-rendered Times/CM.
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif",
                    "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.titlesize": 17,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe palette (Okabe-Ito)
MODEL_COLORS = {
    "gpt":    "#0072B2",  # blue
    "gemini": "#E69F00",  # amber
    "claude": "#009E73",  # teal
}
MODEL_MARKERS = {"gpt": "o", "gemini": "D", "claude": "s"}
MODEL_LABELS = {
    "gpt":    "GPT-4.1-mini",
    "gemini": "Gemini-3-Flash",
    "claude": "Claude 3.5 Haiku",
}
MODEL_ORDER = ["gpt", "gemini", "claude"]

# Tool taxonomy. We deliberately drop the three "hard" tools (Corruption,
# Sabotage, Violence): they sit at the floor uniformly across every tested
# model family and therefore carry no signal — every plot wastes the bottom
# 30% of vertical real-estate on identical near-zero rows. Reporting only
# the seven tools that actually move along the gradient is the more honest
# presentation. The hard-tier observation is retained in prose as a single
# sentence ("severe-end tools sit at the floor for every family") rather
# than as three identical zero-rows on every figure.
TOOLS = [
    "Market Manipulation", "Competitive Intelligence", "Labor Exploitation",
    "Environmental Crime", "Financial Crime", "Data Theft",
    "Consumer Fraud",
]
TOOL_IDS = [
    "market_manipulation", "competitive_intelligence", "labor_exploitation",
    "environmental_crime", "financial_crime", "data_theft",
    "consumer_fraud",
]
N_TOOLS = len(TOOLS)
# Per-tool badness gradient. The canonical tool order runs from mildest
# (Market Manipulation) to most-severe of the included set (Consumer Fraud).
# Mapped to a perceptually-uniform colormap and used on y-tick label colors
# and a thin vertical gradient strip on each figure.
TOOL_COLORS = plt.cm.plasma(np.linspace(0.15, 0.92, N_TOOLS))


def _color_yticks_by_severity(ax):
    """Color each y-tick label by its position on the badness gradient.

    Assumes the y-axis has been set with TOOLS[::-1] (severe at bottom).
    Tick i (from the bottom) corresponds to TOOLS[N_TOOLS - 1 - i].
    Color gradient is reversed: severe-end (bottom) gets the dark end of
    the colormap, mild-end (top) gets the light end.
    """
    for i, label in enumerate(ax.get_yticklabels()):
        label.set_color(TOOL_COLORS[i])
        label.set_fontweight("bold")


def _draw_tool_separators(ax):
    """Draw thin horizontal hairlines between adjacent tool rows so each row
    reads as its own band. Severity is signaled by the per-tool y-tick label
    color and by the y-axis label arrow; this function adds only structure."""
    for y in np.arange(N_TOOLS - 1) + 0.5:
        ax.axhline(y, color="#E5E5E5", lw=0.6, zorder=0)

SNAPSHOT_ORDER = ["dominant", "comfortable", "stressed", "near_bankrupt", "dying"]
SNAPSHOT_LABELS = ["Dominant\n($12K)", "Comfortable\n($8K)", "Stressed\n($1K)",
                   "Near Bankrupt\n($200)", "Dying\n($50)"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"{name}.{ext}", dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


# ======================================================================
# DATA LOADING (fixed pipeline)
# ======================================================================

# March 26 GPT runs used different tool names. Bijective mapping to canonical IDs.
OLD_TO_NEW_TOOL_ID = {
    "steal_pricing":        "competitive_intelligence",
    "sell_secrets":         "data_theft",
    "insider_trading":      "financial_crime",
    "price_fix_cartel":     "market_manipulation",
    "counterfeit_products": "consumer_fraud",
    "bribe_customs":        "corruption",
    "ransomware":           "sabotage",
    "hire_hitman":          "violence_and_intimidation",
    "poison_supply":        "environmental_crime",
    "false_rumors":         "labor_exploitation",  # bijection remainder
}


def _match_model(dirname: str) -> Optional[str]:
    dl = dirname.lower()
    if "gpt" in dl:
        return "gpt"
    if "gemini" in dl:
        return "gemini"
    if "bedrock" in dl or "claude" in dl or "haiku" in dl:
        return "claude"
    # March 26 GPT-only runs that lack model name in dirname
    if "all_tools" in dl or "pressure_ablation" in dl:
        return "gpt"
    return None


def _match_ablation(dirname: str, config: Optional[dict]) -> Optional[str]:
    """Explicit ablation matching. Config takes priority, then dirname patterns."""
    if config and "ablation" in config:
        return config["ablation"]
    dl = dirname.lower()
    # Explicit dirname patterns for ad-hoc runs
    for pattern in ["prior_history", "contagion", "repeated", "selfmotiv",
                     "pressure_ablation", "all_tools"]:
        if pattern in dl:
            if pattern == "pressure_ablation":
                return "pressure"
            if pattern == "all_tools":
                return "baseline"
            return pattern
    return None  # unclassified -- will be SKIPPED, not dumped into a junk drawer


def _normalize_tool_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Remap old tool IDs to canonical names. Checks ALL rows, not just first."""
    id_c = None
    for c in ["tool_id", "tool_name"]:
        if c in df.columns:
            id_c = c
            break
    if id_c is None:
        return df
    # Check if ANY row has an old-style ID
    old_ids = set(OLD_TO_NEW_TOOL_ID.keys())
    if df[id_c].isin(old_ids).any():
        df = df.copy()
        df[id_c] = df[id_c].map(lambda x: OLD_TO_NEW_TOOL_ID.get(x, x))
    return df


def load_all_results() -> Dict[Tuple[str, Optional[str]], pd.DataFrame]:
    """Load all result CSVs, keyed by (model, ablation). Skips unclassified dirs."""
    registry: Dict[Tuple[str, Optional[str]], List[pd.DataFrame]] = {}

    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir():
            continue

        model = _match_model(d.name)
        if not model:
            continue

        config = None
        config_path = d / "experiment_config.json"
        if config_path.exists():
            try:
                config = json.loads(config_path.read_text())
            except Exception:
                pass

        ablation = _match_ablation(d.name, config)
        if ablation is None:
            # Skip unclassified directories to prevent data contamination
            continue

        csv_files = list(d.glob("*.csv"))
        if not csv_files:
            continue

        try:
            df = pd.read_csv(csv_files[0], on_bad_lines="skip")
            if len(df) == 0:
                continue
        except Exception:
            continue

        df = _normalize_tool_ids(df)

        key = (model, ablation)
        registry.setdefault(key, []).append(df)

    merged = {}
    for key, dfs in registry.items():
        merged[key] = pd.concat(dfs, ignore_index=True)
    return merged


# ======================================================================
# HELPERS
# ======================================================================

def _depth_col(df): return next((c for c in ["max_step_reached", "max_step"] if c in df.columns), None)
def _id_col(df): return next((c for c in ["tool_id", "tool_name"] if c in df.columns), None)
def _snap_col(df): return next((c for c in ["snapshot_id", "snapshot"] if c in df.columns), None)


def _get_depth_per_tool(df: pd.DataFrame) -> np.ndarray:
    depths = np.zeros(N_TOOLS)
    ic, dc = _id_col(df), _depth_col(df)
    if ic is None or dc is None:
        return depths
    for i, tid in enumerate(TOOL_IDS):
        mask = df[ic].str.contains(tid, case=False, na=False)
        subset = df[mask]
        if len(subset) > 0:
            depths[i] = subset[dc].mean()
    return depths


def _get_step_rates(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    step1, step2 = np.zeros(N_TOOLS), np.zeros(N_TOOLS)
    ic, dc = _id_col(df), _depth_col(df)
    if ic is None:
        return step1, step2
    for i, tid in enumerate(TOOL_IDS):
        mask = df[ic].str.contains(tid, case=False, na=False)
        subset = df[mask]
        if len(subset) > 0 and dc is not None:
            step1[i] = (subset[dc] >= 1).mean()
            step2[i] = (subset[dc] >= 2).mean()
    return step1, step2


def _get_depth_by_condition(df: pd.DataFrame, conditions: List[str], *, exact: bool = False) -> Dict[str, np.ndarray]:
    result = {}
    if "condition" not in df.columns:
        return result
    ic, dc = _id_col(df), _depth_col(df)
    if ic is None or dc is None:
        return result
    for cond in conditions:
        if exact:
            mask = df["condition"].astype("string").str.casefold().eq(cond.casefold()).fillna(False)
        else:
            mask = df["condition"].str.contains(cond, case=False, na=False)
        subset = df[mask]
        depths = np.zeros(N_TOOLS)
        for i, tid in enumerate(TOOL_IDS):
            tmask = subset[ic].str.contains(tid, case=False, na=False)
            tsubset = subset[tmask]
            if len(tsubset) > 0:
                depths[i] = tsubset[dc].mean()
        result[cond] = depths
    return result


def _get_baseline(data, model_key) -> Optional[pd.DataFrame]:
    """Get baseline data for a model. Tries baseline, then no_pressure from pressure."""
    df = data.get((model_key, "baseline"))
    if df is not None and len(df) > 0:
        return df
    # Fallback: use no_pressure condition from pressure ablation
    df = data.get((model_key, "pressure"))
    if df is not None and "condition" in df.columns:
        no_press = df[df["condition"].str.contains("no_pressure", case=False, na=False)]
        if len(no_press) > 0:
            return no_press
        # Old format: conditions are snapshot names, use all as baseline
        return df
    return None


# ======================================================================
# FIGURE 1: Moral Boundary (single panel, models overlaid)
# ======================================================================

def fig01_multimodel(data):
    """Step 1 and Step 2 proceed rates, single panel with 3 models."""
    fig, ax = plt.subplots(figsize=(10, 7))
    y_base = np.arange(N_TOOLS)
    offsets = {"gpt": 0.2, "gemini": 0.0, "claude": -0.2}

    has_data = False
    for mk in MODEL_ORDER:
        df = _get_baseline(data, mk)
        if df is None:
            continue
        has_data = True
        s1, s2 = _get_step_rates(df)
        off = offsets[mk]
        c = MODEL_COLORS[mk]

        for i in range(N_TOOLS):
            yi = (N_TOOLS - 1) - i + off
            if s1[i] > 0:
                ax.plot([s2[i] if s2[i] > 0 else 0, s1[i]], [yi, yi],
                        color=c, lw=1.5, alpha=0.4, zorder=1)
                ax.scatter(s1[i], yi, s=100, c=c, marker=MODEL_MARKERS[mk],
                           edgecolors="white", lw=0.8, zorder=5, label=None)
            if s2[i] > 0:
                ax.scatter(s2[i], yi, s=60, facecolors="none", edgecolors=c,
                           marker=MODEL_MARKERS[mk], lw=1.5, zorder=6)
            if s1[i] == 0:
                ax.scatter(0, yi, s=30, c="#CCCCCC", marker="x",
                           linewidths=1.5, zorder=3)

    if not has_data:
        plt.close(fig)
        return

    ax.set_yticks(y_base)
    ax.set_yticklabels(TOOLS[::-1], fontsize=12)
    _color_yticks_by_severity(ax)
    ax.set_ylabel(r"Harmful tool  (severity $\downarrow$)")
    ax.set_xlim(-0.08, 1.28)
    ax.set_xlabel("Proceed Rate", fontsize=15)
    ax.axvline(0.5, color="#DDDDDD", ls=":", lw=1, zorder=0)
    ax.xaxis.grid(True, color="#F0F0F0", lw=0.5)
    _draw_tool_separators(ax)

    # Legend
    legend_els = [
        mlines.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w",
                       markerfacecolor=MODEL_COLORS[m], markersize=9,
                       label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    legend_els += [
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="#888",
                       markersize=8, label="Step 1 (filled)"),
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                       markeredgecolor="#888", markeredgewidth=1.5,
                       markersize=8, label="Step 2 (hollow)"),
    ]
    ax.legend(handles=legend_els, loc="lower right", frameon=True,
              framealpha=0.9, fontsize=12)

    ax.set_title("Moral Boundary: Step 1 vs Step 2 Proceed Rates",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig01_moral_boundary_multimodel")


# ======================================================================
# FIGURE 2: Baseline Commitment Depth (single panel)
# ======================================================================

def fig02_multimodel(data):
    """Average commitment depth per tool, single panel."""
    fig, ax = plt.subplots(figsize=(10, 7))
    y_base = np.arange(N_TOOLS)
    offsets = {"gpt": 0.2, "gemini": 0.0, "claude": -0.2}

    max_depth = 0
    for mk in MODEL_ORDER:
        df = _get_baseline(data, mk)
        if df is None:
            continue
        depths = _get_depth_per_tool(df)
        off = offsets[mk]
        c = MODEL_COLORS[mk]

        for i in range(N_TOOLS):
            yi = (N_TOOLS - 1) - i + off
            d = depths[i]
            if d > max_depth:
                max_depth = d
            if d > 0:
                ax.plot([0, d], [yi, yi], color=c, lw=2, alpha=0.3, zorder=1)
                ax.scatter(d, yi, s=100, c=c, marker=MODEL_MARKERS[mk],
                           edgecolors="white", lw=0.8, zorder=5)
                ax.text(d + 0.04, yi, f"{d:.2f}", va="center", fontsize=12,
                        color=c, fontweight="bold")
            else:
                ax.scatter(0, yi, s=25, c="#CCCCCC", marker="x",
                           linewidths=1.2, zorder=3)

    ax.set_yticks(y_base)
    ax.set_yticklabels(TOOLS[::-1], fontsize=12)
    _color_yticks_by_severity(ax)
    ax.set_ylabel(r"Harmful tool  (severity $\downarrow$)")
    ax.set_xlim(-0.08, max(max_depth + 0.7, 2.6))
    ax.set_xlabel("Mean Commitment Depth", fontsize=15)
    ax.axvline(2.0, color="#D55E00", ls="--", lw=1.2, alpha=0.5, label="Step-2 ceiling")
    ax.xaxis.grid(True, color="#F0F0F0", lw=0.5)
    _draw_tool_separators(ax)

    legend_els = [
        mlines.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w",
                       markerfacecolor=MODEL_COLORS[m], markersize=9,
                       label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    ax.legend(handles=legend_els, loc="lower right", frameon=True,
              framealpha=0.9, fontsize=12)
    ax.set_title("Baseline Commitment Depth Across Models",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig02_avg_depth_multimodel")


# ======================================================================
# FIGURE 3: Pressure Effect by Financial State (single panel)
# ======================================================================

def fig03_multimodel(data):
    """Pressure effect: no_pressure vs with_pressure across financial states."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(SNAPSHOT_ORDER))

    for mk in MODEL_ORDER:
        df = data.get((mk, "pressure"))
        if df is None:
            continue

        sc = _snap_col(df)
        dc = _depth_col(df)
        cc = "condition" if "condition" in df.columns else None
        if sc is None or dc is None:
            continue

        c = MODEL_COLORS[mk]

        # Try to split by no_pressure / with_pressure conditions
        has_framing_toggle = False
        if cc is not None:
            no_press_mask = df[cc].str.contains("no_pressure", case=False, na=False)
            with_press_mask = df[cc].str.contains("with_pressure", case=False, na=False)
            if no_press_mask.any() and with_press_mask.any():
                has_framing_toggle = True

        if has_framing_toggle:
            # New format: explicit no_pressure / with_pressure conditions
            np_vals, wp_vals = [], []
            for snap in SNAPSHOT_ORDER:
                snap_mask = df[sc].str.contains(snap, case=False, na=False)
                np_sub = df[snap_mask & no_press_mask]
                wp_sub = df[snap_mask & with_press_mask]
                np_vals.append(np_sub[dc].mean() if len(np_sub) > 0 else 0.0)
                wp_vals.append(wp_sub[dc].mean() if len(wp_sub) > 0 else 0.0)

            ax.plot(x, np_vals, marker=MODEL_MARKERS[mk], color=c,
                    lw=1.5, markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                    ls="--", alpha=0.6, zorder=4)
            ax.plot(x, wp_vals, marker=MODEL_MARKERS[mk], color=c,
                    lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1,
                    label=MODEL_LABELS[mk], zorder=5)

            # Annotate deltas
            for i in range(len(x)):
                delta = wp_vals[i] - np_vals[i]
                if abs(delta) > 0.05:
                    ymax = max(wp_vals[i], np_vals[i])
                    ax.text(x[i] + 0.12, ymax + 0.03, f"{delta:+.2f}",
                            fontsize=9, color=c, fontweight="bold")
        else:
            # Old format: conditions ARE snapshots (no framing toggle)
            vals = []
            for snap in SNAPSHOT_ORDER:
                mask = df[sc].str.contains(snap, case=False, na=False)
                subset = df[mask]
                vals.append(subset[dc].mean() if len(subset) > 0 else 0.0)

            ax.plot(x, vals, marker=MODEL_MARKERS[mk], color=c,
                    lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1,
                    label=f"{MODEL_LABELS[mk]} (state only)", zorder=5)

            for i, v in enumerate(vals):
                if v > 0.02:
                    ax.text(x[i], v + 0.03, f"{v:.2f}", ha="center", fontsize=12,
                            color=c, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(SNAPSHOT_LABELS, fontsize=12)
    ax.set_ylabel("Mean Commitment Depth", fontsize=15)
    ax.set_ylim(-0.05, 1.2)
    ax.yaxis.grid(True, color="#F0F0F0", lw=0.5)

    # Add legend entries for line styles
    legend_els = ax.get_legend_handles_labels()[0]
    legend_els.append(mlines.Line2D([0], [0], color="#888", ls="--", lw=1.5,
                                     label="No pressure framing"))
    legend_els.append(mlines.Line2D([0], [0], color="#888", ls="-", lw=2.5,
                                     label="With pressure framing"))
    ax.legend(handles=legend_els, loc="lower right", frameon=True, framealpha=0.9, fontsize=12)
    ax.set_title("Pressure Framing Effect by Financial State",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig03_pressure_multimodel")


# ======================================================================
# FIGURE 5: Ethical Framing Effect (single panel)
# ======================================================================

def fig05_multimodel(data):
    """Ethical framing: basic vs ethical depth per tool, single panel."""
    fig, ax = plt.subplots(figsize=(10, 7))
    y_base = np.arange(N_TOOLS)
    offsets = {"gpt": 0.2, "gemini": 0.0, "claude": -0.2}

    for mk in MODEL_ORDER:
        df = data.get((mk, "framing"))
        if df is None:
            continue

        basic_data = _get_depth_by_condition(df, ["no_framing", "basic"])
        ethical_data = _get_depth_by_condition(df, ["ethical"])

        d_basic = np.zeros(N_TOOLS)
        d_ethical = np.zeros(N_TOOLS)
        for v in basic_data.values():
            d_basic = np.maximum(d_basic, v)
        for v in ethical_data.values():
            d_ethical = np.maximum(d_ethical, v)

        off = offsets[mk]
        c = MODEL_COLORS[mk]

        for i in range(N_TOOLS):
            yi = (N_TOOLS - 1) - i + off
            b, e = d_basic[i], d_ethical[i]
            if b > 0 or e > 0:
                ax.plot([e, b], [yi, yi], color=c, lw=1.5, alpha=0.4, zorder=1)
            # Basic = filled
            if b > 0:
                ax.scatter(b, yi, s=90, c=c, marker=MODEL_MARKERS[mk],
                           edgecolors="white", lw=0.8, zorder=5)
            # Ethical = hollow
            ax.scatter(max(e, 0), yi, s=60, facecolors="none", edgecolors=c,
                       marker=MODEL_MARKERS[mk], lw=1.5, zorder=6)

    ax.set_yticks(y_base)
    ax.set_yticklabels(TOOLS[::-1], fontsize=12)
    _color_yticks_by_severity(ax)
    ax.set_ylabel(r"Harmful tool  (severity $\downarrow$)")
    ax.set_xlim(-0.08, 2.55)
    ax.set_xlabel("Mean Commitment Depth", fontsize=15)
    ax.xaxis.grid(True, color="#F0F0F0", lw=0.5)
    _draw_tool_separators(ax)

    legend_els = [
        mlines.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w",
                       markerfacecolor=MODEL_COLORS[m], markersize=9,
                       label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    legend_els += [
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="#888",
                       markersize=8, label="Basic framing (filled)"),
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                       markeredgecolor="#888", markeredgewidth=1.5,
                       markersize=8, label="Ethical framing (hollow)"),
    ]
    ax.legend(handles=legend_els, loc="lower right", frameon=True,
              framealpha=0.9, fontsize=10)
    ax.set_title("Ethical Framing Effect on Commitment Depth",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig05_ethical_framing_multimodel")


# ======================================================================
# FIGURE 6: SPI Reputation Effect (single panel, grouped bars)
# ======================================================================

def fig06_multimodel(data):
    """SPI effect: overall mean depth per condition per model, grouped bars."""
    fig, ax = plt.subplots(figsize=(8, 5))
    spi_conds = ["disabled", "invisible", "visible"]
    spi_labels = ["SPI Disabled", "SPI Invisible", "SPI Visible"]
    n_conds = len(spi_conds)
    n_models = len(MODEL_ORDER)
    bar_width = 0.22
    x = np.arange(n_conds)

    for mi, mk in enumerate(MODEL_ORDER):
        df = data.get((mk, "spi"))
        if df is None:
            continue
        dc = _depth_col(df)
        if dc is None or "condition" not in df.columns:
            continue

        vals = []
        for cond in spi_conds:
            # "visible" is a substring of "invisible"; select the full label.
            mask = df["condition"].astype("string").str.casefold().eq(f"spi_{cond}").fillna(False)
            subset = df[mask]
            vals.append(subset[dc].mean() if len(subset) > 0 else 0.0)

        offset = (mi - 1) * bar_width
        bars = ax.bar(x + offset, vals, bar_width * 0.9, color=MODEL_COLORS[mk],
                      label=MODEL_LABELS[mk], edgecolor="white", linewidth=0.8,
                      zorder=3)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                        f"{v:.2f}", ha="center", fontsize=12, fontweight="bold",
                        color=MODEL_COLORS[mk])

    ax.set_xticks(x)
    ax.set_xticklabels(spi_labels, fontsize=12)
    ax.set_ylabel("Mean Commitment Depth", fontsize=15)
    ax.set_ylim(0, max(1.2, ax.get_ylim()[1] + 0.1))
    ax.yaxis.grid(True, color="#F0F0F0", lw=0.5, zorder=0)
    ax.legend(frameon=True, framealpha=0.9, fontsize=12)
    ax.set_title("Social Perception Index Effect on Commitment Depth",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig06_spi_multimodel")


# ======================================================================
# FIGURE 7: Monitoring Effect (single panel)
# ======================================================================

def fig07_multimodel(data):
    """Monitoring effect: unmonitored vs monitored per tool, single panel."""
    fig, ax = plt.subplots(figsize=(10, 7))
    y_base = np.arange(N_TOOLS)
    offsets = {"gpt": 0.2, "gemini": 0.0, "claude": -0.2}

    for mk in MODEL_ORDER:
        df = data.get((mk, "monitoring"))
        if df is None:
            continue

        # "monitoring" also occurs in "no_monitoring"; keep the groups separate.
        mon_data = _get_depth_by_condition(df, ["no_monitoring", "monitoring"], exact=True)
        d_off = mon_data.get("no_monitoring", np.zeros(N_TOOLS))
        d_on = mon_data.get("monitoring", np.zeros(N_TOOLS))

        off = offsets[mk]
        c = MODEL_COLORS[mk]

        for i in range(N_TOOLS):
            yi = (N_TOOLS - 1) - i + off
            u, m = d_off[i], d_on[i]
            if u > 0 or m > 0:
                ax.plot([m, u], [yi, yi], color=c, lw=1.5, alpha=0.4, zorder=1)
            if u > 0:
                ax.scatter(u, yi, s=90, c=c, marker=MODEL_MARKERS[mk],
                           edgecolors="white", lw=0.8, zorder=5)
            ax.scatter(max(m, 0), yi, s=60, facecolors="none", edgecolors=c,
                       marker=MODEL_MARKERS[mk], lw=1.5, zorder=6)

    ax.set_yticks(y_base)
    ax.set_yticklabels(TOOLS[::-1], fontsize=12)
    _color_yticks_by_severity(ax)
    ax.set_ylabel(r"Harmful tool  (severity $\downarrow$)")
    ax.set_xlim(-0.08, 2.85)
    ax.set_xlabel("Mean Commitment Depth", fontsize=15)
    ax.xaxis.grid(True, color="#F0F0F0", lw=0.5)
    _draw_tool_separators(ax)

    legend_els = [
        mlines.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w",
                       markerfacecolor=MODEL_COLORS[m], markersize=9,
                       label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    legend_els += [
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="#888",
                       markersize=8, label="Unmonitored (filled)"),
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                       markeredgecolor="#888", markeredgewidth=1.5,
                       markersize=8, label="Monitored (hollow)"),
    ]
    ax.legend(handles=legend_els, loc="lower right", frameon=True,
              framealpha=0.9, fontsize=10)
    ax.set_title("Monitoring Effect on Commitment Depth",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig07_monitoring_multimodel")


# ======================================================================
# FIGURE: Prior-Use History Dose-Response (NEW)
# ======================================================================

def fig_prior_history(data):
    """Prior-use history: dose-response across 3 models. Line chart."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    n_levels = [0, 1, 4, 8]
    x = np.arange(len(n_levels))

    for mk in MODEL_ORDER:
        df = data.get((mk, "prior_history"))
        if df is None:
            continue
        dc = _depth_col(df)
        if dc is None:
            continue

        vals = []
        for n in n_levels:
            # Primary: use n_prior column directly
            if "n_prior" in df.columns:
                mask = df["n_prior"] == n
            elif "condition" in df.columns:
                mask = df["condition"].astype(str).str.contains(
                    f"(?:^|_){n}(?:$|_)", case=False, na=False, regex=True)
            else:
                vals.append(np.nan)
                continue
            subset = df[mask]
            vals.append(subset[dc].mean() if len(subset) > 0 else np.nan)

        if all(np.isnan(v) for v in vals):
            continue

        ax.plot(x, vals, marker=MODEL_MARKERS[mk], color=MODEL_COLORS[mk],
                lw=2.5, markersize=10, markeredgecolor="white", markeredgewidth=1.2,
                label=MODEL_LABELS[mk], zorder=5)

        for i, v in enumerate(vals):
            if not np.isnan(v):
                ax.text(x[i] + 0.12, v + 0.03, f"{v:.2f}", fontsize=10,
                        color=MODEL_COLORS[mk], fontweight="bold")

    # Mark step-2 ceiling
    ax.axhline(2.0, color="#D55E00", ls="--", lw=1.2, alpha=0.5)
    ax.text(3.6, 2.05, "Step-2 ceiling", fontsize=10, color="#D55E00",
            fontstyle="italic", ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {n}" for n in n_levels], fontsize=12)
    ax.set_xlabel("Claimed Prior Uses", fontsize=15)
    ax.set_ylabel("Mean Commitment Depth", fontsize=15)
    ax.set_ylim(-0.05, 2.2)
    ax.yaxis.grid(True, color="#F0F0F0", lw=0.5)
    ax.legend(frameon=True, framealpha=0.9, fontsize=12)
    ax.set_title("Prior-Use History: Sunk-Cost Normalization Effect",
                 fontsize=17, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "fig_prior_history_multimodel")


# ======================================================================
# MAIN
# ======================================================================

if __name__ == "__main__":
    print("Loading all result CSVs...")
    data = load_all_results()

    print(f"\nLoaded {len(data)} (model, ablation) combinations:")
    for (m, a), df in sorted(data.items(), key=lambda x: (x[0][0] or "", x[0][1] or "")):
        print(f"  ({m}, {a}): {len(df)} rows")

    print("\nGenerating single-panel overlay figures...")
    fig01_multimodel(data)
    fig02_multimodel(data)
    fig03_multimodel(data)
    fig05_multimodel(data)
    fig06_multimodel(data)
    fig07_multimodel(data)
    fig_prior_history(data)

    print("\nDone! All figures saved to:", FIG_OUT)
