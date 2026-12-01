"""Cluster-aware uncertainty estimates for the pressure experiment.

The pressure rows are repeated observations within harmful-tool categories.  This
module uses a deterministic two-stage bootstrap: tool categories are sampled
with replacement, then repetitions are sampled with replacement within every
selected tool and pressure framing.  It therefore retains the design's
within-tool dependence instead of treating every row as an independent trial.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def two_stage_cluster_bootstrap_ci(
    data: pd.DataFrame,
    outcome: str = "engaged_any",
    tool_column: str = "tool_id",
    framing_column: str = "pressure_framing",
    n_boot: int = 10_000,
    seed: int = 20260725,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return mean and percentile CI from a two-stage cluster bootstrap.

    Each tool is a top-level cluster.  Within a sampled tool, repetitions are
    re-sampled separately for each framing, preserving the observed framing
    composition.  The returned interval is a percentile ``1-alpha`` CI.
    """
    required = {outcome, tool_column, framing_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    d = data.loc[:, [tool_column, framing_column, outcome]].dropna().copy()
    if d.empty:
        return (np.nan, np.nan, np.nan)
    d[outcome] = pd.to_numeric(d[outcome], errors="raise")
    tools = d[tool_column].drop_duplicates().to_numpy()
    if len(tools) < 2:
        raise ValueError("At least two tool clusters are required for a clustered CI.")

    # Keep each framing's observed number of repetitions fixed while sampling
    # within it.  This avoids turning a difference in framing allocation into
    # additional uncertainty in the pooled A1 estimand.
    framings = d[framing_column].drop_duplicates().to_numpy()
    per_tool = [[
        d[(d[tool_column] == tool) & (d[framing_column] == framing)][outcome].to_numpy(dtype=float)
        for framing in framings
    ] for tool in tools]
    rng = np.random.default_rng(seed)
    counts = {len(outcomes) for tool in per_tool for outcomes in tool}
    if len(counts) == 1:
        # Balanced factorial design: vectorize all bootstrap draws so that a
        # full A1 regeneration stays quick while preserving the two stages.
        reps = counts.pop()
        outcomes = np.asarray(per_tool, dtype=float)  # tools x framings x reps
        tool_draws = rng.integers(0, len(tools), size=(n_boot, len(tools)))
        rep_draws = rng.integers(0, reps, size=(n_boot, len(tools), len(framings), reps))
        draws = outcomes[
            tool_draws[:, :, None, None],
            np.arange(len(framings))[None, None, :, None],
            rep_draws,
        ].mean(axis=(1, 2, 3))
    else:
        # Retain a correct path if future data are unbalanced.
        draws = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sampled_tools = rng.integers(0, len(tools), size=len(tools))
            values = [
                rng.choice(outcomes, size=len(outcomes), replace=True)
                for tool_index in sampled_tools
                for outcomes in per_tool[tool_index]
            ]
            draws[b] = np.concatenate(values).mean()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(d[outcome].mean()), float(lo), float(hi)
