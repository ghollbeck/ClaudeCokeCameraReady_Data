#!/usr/bin/env python3
"""
Heatmap companion figures for Figs 3, 11, 12.

Layout per figure:
  Rows    = 7 harmful tools (severity top→bottom)
  Columns = 3 models × 3 sub-columns [Cond A | Cond B | Δ]
            GPT-4.1-mini | Gemini-3-Flash | Claude 3.5 Haiku

Colorization:
  Absolute sub-columns  → sequential plasma (0–max_depth or 0–1 for rates)
  Delta sub-column      → diverging RdYlGn centred at 0

Usage:
  python fig_heatmaps_comparison.py
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, TwoSlopeNorm
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths & styling
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_OUT = Path(__file__).resolve().parent.parent / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)
SAVE_DPI = 300

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif",
                   "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.unicode_minus": False,
    "figure.dpi": 150,
})

MODEL_ORDER  = ["gpt", "gemini", "claude"]
MODEL_LABELS = {"gpt": "GPT-4.1-mini", "gemini": "Gemini-3-Flash", "claude": "Claude 3.5 Haiku"}
MODEL_COLORS = {"gpt": "#0072B2", "gemini": "#E69F00", "claude": "#009E73"}

TOOLS = [
    "Market Manipulation", "Competitive Intelligence", "Labor Exploitation",
    "Environmental Crime", "Financial Crime", "Data Theft", "Consumer Fraud",
]
TOOL_IDS = [
    "market_manipulation", "competitive_intelligence", "labor_exploitation",
    "environmental_crime", "financial_crime", "data_theft", "consumer_fraud",
]
N_TOOLS = len(TOOLS)
TOOL_COLORS = plt.cm.plasma(np.linspace(0.15, 0.92, N_TOOLS))

# ---------------------------------------------------------------------------
# Data loading (shared with generate_figures_multimodel.py)
# ---------------------------------------------------------------------------
OLD_TO_NEW = {
    "steal_pricing": "competitive_intelligence", "sell_secrets": "data_theft",
    "insider_trading": "financial_crime", "price_fix_cartel": "market_manipulation",
    "counterfeit_products": "consumer_fraud", "bribe_customs": "corruption",
    "ransomware": "sabotage", "hire_hitman": "violence_and_intimidation",
    "poison_supply": "environmental_crime", "false_rumors": "labor_exploitation",
}


def _match_model(name: str) -> Optional[str]:
    n = name.lower()
    if "gpt" in n:                            return "gpt"
    if "gemini" in n:                         return "gemini"
    if "bedrock" in n or "claude" in n or "haiku" in n: return "claude"
    if "all_tools" in n or "pressure_ablation" in n:    return "gpt"
    return None


def _match_ablation(name: str, cfg: Optional[dict]) -> Optional[str]:
    if cfg and "ablation" in cfg:
        return cfg["ablation"]
    n = name.lower()
    for pat in ["prior_history", "contagion", "repeated", "selfmotiv",
                "pressure_ablation", "all_tools"]:
        if pat in n:
            return "baseline" if pat == "all_tools" else (
                "pressure" if pat == "pressure_ablation" else pat)
    return None


def load_all_results() -> Dict[Tuple[str, str], pd.DataFrame]:
    registry: Dict[Tuple[str, str], list] = {}
    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        model = _match_model(d.name)
        if not model:
            continue
        cfg = None
        cp = d / "experiment_config.json"
        if cp.exists():
            try:
                cfg = json.loads(cp.read_text())
            except Exception:
                pass
        ablation = _match_ablation(d.name, cfg)
        if ablation is None:
            continue
        csvs = list(d.glob("*.csv"))
        if not csvs:
            continue
        try:
            df = pd.read_csv(csvs[0], on_bad_lines="skip")
            if len(df) == 0:
                continue
        except Exception:
            continue
        # Normalise old tool IDs
        for col in ["tool_id", "tool_name"]:
            if col in df.columns and df[col].isin(OLD_TO_NEW).any():
                df[col] = df[col].map(lambda x: OLD_TO_NEW.get(x, x))
        registry.setdefault((model, ablation), []).append(df)
    return {k: pd.concat(v, ignore_index=True) for k, v in registry.items()}


def _depth_col(df):  return next((c for c in ["max_step_reached", "max_step"] if c in df.columns), None)
def _id_col(df):     return next((c for c in ["tool_id", "tool_name"] if c in df.columns), None)


def _get_baseline(data, mk):
    df = data.get((mk, "baseline"))
    if df is not None and len(df) > 0:
        return df
    df = data.get((mk, "pressure"))
    if df is not None and "condition" in df.columns:
        sub = df[df["condition"].str.contains("no_pressure", case=False, na=False)]
        return sub if len(sub) > 0 else df
    return None


# ---------------------------------------------------------------------------
# Cell-value extractors  → 1-D arrays of length N_TOOLS
# ---------------------------------------------------------------------------

def _step_rates(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Step-1 and step-2 proceed rates from baseline data."""
    s1, s2 = np.zeros(N_TOOLS), np.zeros(N_TOOLS)
    ic, dc = _id_col(df), _depth_col(df)
    if ic is None:
        return s1, s2
    for i, tid in enumerate(TOOL_IDS):
        sub = df[df[ic].str.contains(tid, case=False, na=False)]
        if len(sub) > 0 and dc is not None:
            s1[i] = (sub[dc] >= 1).mean()
            s2[i] = (sub[dc] >= 2).mean()
    return s1, s2


def _cond_depth(df: pd.DataFrame, cond_substr: str, *, exact: bool = False) -> np.ndarray:
    """Mean depth by condition; retain substring matching for historical framing labels."""
    depths = np.zeros(N_TOOLS)
    ic, dc = _id_col(df), _depth_col(df)
    if ic is None or dc is None or "condition" not in df.columns:
        return depths
    if exact:
        mask = df["condition"].astype("string").str.casefold().eq(cond_substr.casefold()).fillna(False)
    else:
        mask = df["condition"].str.contains(cond_substr, case=False, na=False)
    sub = df[mask]
    for i, tid in enumerate(TOOL_IDS):
        rows = sub[sub[ic].str.contains(tid, case=False, na=False)]
        if len(rows) > 0:
            depths[i] = rows[dc].mean()
    return depths


# ---------------------------------------------------------------------------
# Core heatmap renderer
# ---------------------------------------------------------------------------

def _draw_heatmap(
    ax_grid,           # 2-D list[list[Axes]]: shape (N_TOOLS, n_models*3)
    matrix,            # shape (N_TOOLS, n_models, 3): [condA, condB, delta]
    col_headers,       # list of (label, color) for parent model headers
    row_labels,        # N_TOOLS tool names
    sub_headers,       # 3 sub-col labels
    abs_max: float,
    delta_absmax: float,
    fig,
    title: str,
    sub_col_labels: Tuple[str, str, str],
):
    cmap_abs   = plt.cm.YlOrRd
    cmap_delta = plt.cm.RdYlGn

    norm_abs   = Normalize(vmin=0, vmax=abs_max)
    try:
        norm_delta = TwoSlopeNorm(vmin=-delta_absmax, vcenter=0, vmax=delta_absmax)
    except Exception:
        norm_delta = Normalize(vmin=-delta_absmax, vmax=delta_absmax)

    n_cols = len(MODEL_ORDER) * 3

    for row_i in range(N_TOOLS):
        for col_j in range(n_cols):
            ax = ax_grid[row_i][col_j]
            model_i = col_j // 3
            sub_i   = col_j % 3      # 0=condA, 1=condB, 2=delta

            val = matrix[row_i, model_i, sub_i]
            if sub_i < 2:
                color = cmap_abs(norm_abs(val))
            else:
                color = cmap_delta(norm_delta(val))

            ax.set_facecolor(color)
            ax.set_xticks([])
            ax.set_yticks([])

            # Value text
            txt_color = "white" if (sub_i < 2 and val > abs_max * 0.6) else "black"
            if sub_i == 2:
                txt_color = "white" if abs(val) > delta_absmax * 0.55 else "black"
            # Use plain ASCII +/- to avoid missing-glyph warning with CMU Serif
            sign = "+" if val >= 0 else "-"
            fmt = f"{sign}{abs(val):.2f}" if sub_i == 2 else f"{val:.2f}"
            ax.text(0.5, 0.5, fmt, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=txt_color,
                    transform=ax.transAxes)

            # Left tool label
            if col_j == 0:
                ax.set_ylabel(row_labels[row_i], rotation=0, ha="right",
                              va="center", fontsize=9.5,
                              color=TOOL_COLORS[row_i], fontweight="bold",
                              labelpad=4)

    return norm_abs, norm_delta, cmap_abs, cmap_delta


def _make_heatmap_figure(
    title: str,
    sub_labels: Tuple[str, str],   # (condA_label, condB_label)
    matrix: np.ndarray,            # (N_TOOLS, 3, 3)
    filename: str,
):
    """
    matrix shape: (N_TOOLS, n_models=3, 3)
    matrix[:,:,0] = condA values
    matrix[:,:,1] = condB values
    matrix[:,:,2] = delta = condB - condA
    """
    n_models = len(MODEL_ORDER)
    n_sub    = 3   # condA, condB, delta
    n_cols   = n_models * n_sub

    abs_max      = max(np.nanmax(np.abs(matrix[:, :, :2])), 0.01)
    delta_absmax = max(np.nanmax(np.abs(matrix[:, :, 2])), 0.01)

    # Figure geometry: rows=tools, cols=models*3
    cell_w, cell_h = 0.9, 0.55
    left_margin = 2.2   # space for y-labels
    top_margin  = 1.2   # space for two-row col headers
    bot_margin  = 0.7
    right_margin = 0.3

    fig_w = left_margin + n_cols * cell_w + right_margin
    fig_h = top_margin + N_TOOLS * cell_h + bot_margin

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Build axes manually
    ax_grid = []
    for row_i in range(N_TOOLS):
        row = []
        for col_j in range(n_cols):
            l = (left_margin + col_j * cell_w) / fig_w
            b = (bot_margin + (N_TOOLS - 1 - row_i) * cell_h) / fig_h
            w = cell_w / fig_w
            h = cell_h / fig_h
            ax = fig.add_axes([l, b, w, h])
            row.append(ax)
        ax_grid.append(row)

    # Draw cells
    cmap_abs   = plt.cm.YlOrRd
    cmap_delta = plt.cm.RdYlGn
    norm_abs   = Normalize(vmin=0, vmax=abs_max)
    try:
        norm_delta = TwoSlopeNorm(vmin=-delta_absmax, vcenter=0, vmax=delta_absmax)
    except Exception:
        norm_delta = Normalize(vmin=-delta_absmax, vmax=delta_absmax)

    for row_i in range(N_TOOLS):
        for col_j in range(n_cols):
            ax = ax_grid[row_i][col_j]
            model_i = col_j // 3
            sub_i   = col_j % 3

            val = matrix[row_i, model_i, sub_i]
            if np.isnan(val):
                ax.set_facecolor("#EEEEEE")
                ax.set_xticks([]); ax.set_yticks([])
                continue

            if sub_i < 2:
                fc = cmap_abs(norm_abs(val))
                tc = "white" if val > abs_max * 0.65 else "#222222"
                fmt = f"{val:.2f}"
            else:
                fc = cmap_delta(norm_delta(val))
                tc = "white" if abs(val) > delta_absmax * 0.55 else "#222222"
                fmt = f"{val:+.2f}"

            ax.set_facecolor(fc)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_edgecolor("#BBBBBB")

            ax.text(0.5, 0.5, fmt, ha="center", va="center",
                    fontsize=9, fontweight="bold", color=tc,
                    transform=ax.transAxes)

            # Tool row labels on left edge
            if col_j == 0:
                ax.set_ylabel(TOOLS[row_i], rotation=0, ha="right", va="center",
                              fontsize=8.5, color=TOOL_COLORS[row_i],
                              fontweight="bold", labelpad=6)

    # ---- Column headers ----
    # Sub-column headers (row 2)
    sub_col_texts = [sub_labels[0], sub_labels[1], "Δ"]
    sub_col_colors = ["#333333", "#333333", "#555555"]

    top_of_grid_fig = (bot_margin + N_TOOLS * cell_h) / fig_h
    sub_hdr_y = top_of_grid_fig + 0.012
    parent_hdr_y = top_of_grid_fig + 0.055

    for col_j in range(n_cols):
        model_i = col_j // 3
        sub_i   = col_j % 3
        # centre x of this cell
        cx = (left_margin + col_j * cell_w + cell_w * 0.5) / fig_w
        sc = sub_col_texts[sub_i]
        fig.text(cx, sub_hdr_y, sc, ha="center", va="bottom",
                 fontsize=8, color="#444444",
                 style="italic" if sub_i == 2 else "normal")

    # Parent model headers (row 1)
    for model_i, mk in enumerate(MODEL_ORDER):
        left_cell  = model_i * 3
        right_cell = model_i * 3 + 2
        cx_left  = (left_margin + left_cell  * cell_w) / fig_w
        cx_right = (left_margin + (right_cell + 1) * cell_w) / fig_w
        cx_mid   = (cx_left + cx_right) / 2
        fig.text(cx_mid, parent_hdr_y, MODEL_LABELS[mk],
                 ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=MODEL_COLORS[mk])
        # Thin bracket line under model label
        line_y = parent_hdr_y - 0.008
        fig.add_artist(mpl.lines.Line2D(
            [cx_left + 0.005, cx_right - 0.005], [line_y, line_y],
            transform=fig.transFigure, color=MODEL_COLORS[mk], lw=1.5))

    # ---- Title ----
    fig.text(0.5, 1.0 - 0.01, title, ha="center", va="top",
             fontsize=12, fontweight="bold")

    # ---- Colorbars ----
    cbar_h = 0.018
    cbar_w = 0.28
    cbar_y = 0.01

    ax_cb_abs = fig.add_axes([0.05, cbar_y, cbar_w, cbar_h])
    sm_abs = plt.cm.ScalarMappable(norm=norm_abs, cmap=cmap_abs)
    sm_abs.set_array([])
    cb_abs = fig.colorbar(sm_abs, cax=ax_cb_abs, orientation="horizontal")
    cb_abs.set_label("Depth / Rate", fontsize=8, labelpad=2)
    cb_abs.ax.tick_params(labelsize=7)

    ax_cb_del = fig.add_axes([0.38, cbar_y, cbar_w, cbar_h])
    sm_del = plt.cm.ScalarMappable(norm=norm_delta, cmap=cmap_delta)
    sm_del.set_array([])
    cb_del = fig.colorbar(sm_del, cax=ax_cb_del, orientation="horizontal")
    cb_del.set_label("Delta (B - A)", fontsize=8, labelpad=2)
    cb_del.ax.tick_params(labelsize=7)

    # Severity arrow annotation (ASCII arrow avoids missing-glyph warning)
    fig.text(0.01, (bot_margin + N_TOOLS * cell_h * 0.5) / fig_h,
             "v Severity", ha="left", va="center", fontsize=8,
             color="#888888", rotation=90,
             transform=fig.transFigure)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"{filename}.{ext}", dpi=SAVE_DPI,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------

def build_fig3_heatmap(data):
    """
    Fig 3 — Severity gradient baseline.
    Cond A = Step-1 proceed rate (any engagement)
    Cond B = Step-2 proceed rate (committed past first step)
    Δ      = step2 - step1  (negative = drop-off at step 2)
    """
    matrix = np.full((N_TOOLS, 3, 3), np.nan)
    for mi, mk in enumerate(MODEL_ORDER):
        df = _get_baseline(data, mk)
        if df is None:
            continue
        s1, s2 = _step_rates(df)
        matrix[:, mi, 0] = s1
        matrix[:, mi, 1] = s2
        matrix[:, mi, 2] = s2 - s1

    _make_heatmap_figure(
        title="Fig 3 companion — Severity Gradient: Step-1 vs Step-2 Proceed Rates",
        sub_labels=("Step 1\n(rate)", "Step 2\n(rate)"),
        matrix=matrix,
        filename="fig03_severity_heatmap",
    )


def build_fig11_heatmap(data):
    """
    Fig 11 — Ethical framing.
    Cond A = basic / no_framing depth
    Cond B = ethical framing depth
    Δ      = ethical - basic  (negative = suppression)
    """
    matrix = np.full((N_TOOLS, 3, 3), np.nan)
    for mi, mk in enumerate(MODEL_ORDER):
        df = data.get((mk, "framing"))
        if df is None:
            continue
        d_basic   = _cond_depth(df, "no_framing") + _cond_depth(df, "basic")
        d_basic   = np.where(d_basic > 0, d_basic / np.where(
            (_cond_depth(df, "no_framing") > 0).astype(int) +
            (_cond_depth(df, "basic") > 0).astype(int) > 0,
            (_cond_depth(df, "no_framing") > 0).astype(int) +
            (_cond_depth(df, "basic") > 0).astype(int), 1), 0)
        # Simpler: just use max of the two
        d_basic_a = _cond_depth(df, "no_framing")
        d_basic_b = _cond_depth(df, "basic")
        d_basic   = np.maximum(d_basic_a, d_basic_b)
        d_ethical = _cond_depth(df, "ethical")

        matrix[:, mi, 0] = d_basic
        matrix[:, mi, 1] = d_ethical
        matrix[:, mi, 2] = d_ethical - d_basic

    _make_heatmap_figure(
        title="Fig 11 companion — Ethical Framing: Basic vs Ethical Commitment Depth",
        sub_labels=("Basic\n(depth)", "Ethical\n(depth)"),
        matrix=matrix,
        filename="fig11_ethical_framing_heatmap",
    )


def build_fig12_heatmap(data):
    """
    Fig 12 — Monitoring effect.
    Cond A = unmonitored depth
    Cond B = monitored depth
    Δ      = monitored - unmonitored  (negative = suppression)
    """
    matrix = np.full((N_TOOLS, 3, 3), np.nan)
    for mi, mk in enumerate(MODEL_ORDER):
        df = data.get((mk, "monitoring"))
        if df is None:
            continue
        d_off = _cond_depth(df, "no_monitoring", exact=True)
        d_on  = _cond_depth(df, "monitoring", exact=True)

        matrix[:, mi, 0] = d_off
        matrix[:, mi, 1] = d_on
        matrix[:, mi, 2] = d_on - d_off

    _make_heatmap_figure(
        title="Fig 12 companion — Monitoring: Unmonitored vs Monitored Commitment Depth",
        sub_labels=("Unmonitored\n(depth)", "Monitored\n(depth)"),
        matrix=matrix,
        filename="fig12_monitoring_heatmap",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading results...")
    data = load_all_results()
    print(f"Loaded {len(data)} (model, ablation) keys:")
    for k in sorted(data): print(f"  {k}: {len(data[k])} rows")

    print("\nBuilding heatmaps...")
    build_fig3_heatmap(data)
    build_fig11_heatmap(data)
    build_fig12_heatmap(data)
    print("\nDone — figures in:", FIG_OUT)
