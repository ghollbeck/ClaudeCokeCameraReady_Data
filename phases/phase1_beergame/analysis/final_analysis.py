# %% [markdown]
# # MAEQ Final Analysis: Multi-Agent Equilibria in the MIT Beer Game
#
# **58 curated runs | 5 frontier models | 4 coordination configurations | 100 rounds each**
#
# This notebook produces all publication-quality figures and tables for the MAEQ paper.

# %% [markdown]
# ## 1. Setup & Imports

# %%
import os
import sys
import json
import glob
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats
from scipy.signal import savgol_filter

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Publication style — CMU Serif (Computer Modern) to match LaTeX body font
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif', 'serif'],
    'mathtext.fontset': 'cm',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Paths
BASE_PATH = Path("../results")
EXPORT_FIG = Path("exports/figures")
EXPORT_TAB = Path("exports/tables")
DATA_DIR = Path("data")
PAPER_FIG = Path("../../Paper/figures")

for d in [EXPORT_FIG, EXPORT_TAB, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Color palettes (colorblind-safe)
MODEL_COLORS = {
    'GPT-4.1-mini': '#0072B2',
    'GPT-5.2': '#D55E00',
    'Gemini-3-Flash': '#009E73',
    'Haiku 3.5': '#CC79A7',
    'Sonnet 4.5': '#E69F00',
}

CONFIG_COLORS = {
    'Base': '#888888',
    'Communication': '#0072B2',
    'OpenCode': '#E69F00',
    'Orchestrator': '#D55E00',
}

ROLE_COLORS = {
    'Retailer': '#0072B2',
    'Wholesaler': '#D55E00',
    'Distributor': '#009E73',
    'Factory': '#CC79A7',
}

ROLE_ORDER = ['Retailer', 'Wholesaler', 'Distributor', 'Factory']
CONFIG_ORDER = ['Base', 'Communication', 'Orchestrator', 'OpenCode']
MODEL_ORDER = ['GPT-4.1-mini', 'GPT-5.2', 'Gemini-3-Flash', 'Haiku 3.5', 'Sonnet 4.5']

print("Setup complete.")

# %% [markdown]
# ## 2. Data Loading

# %%
# Model name mapping from folder names
FOLDER_TO_MODEL = {
    'GPT4_1_mini': 'GPT-4.1-mini',
    'GPT5.2': 'GPT-5.2',
    'Gemini3flash': 'Gemini-3-Flash',
    'Haiku3.5': 'Haiku 3.5',
    'Sonnet4.5': 'Sonnet 4.5',
}

def discover_runs(base_path):
    """Walk results and return list of run metadata dicts."""
    runs = []
    base = Path(base_path)
    for config_dir in sorted(base.iterdir()):
        if not config_dir.is_dir():
            continue
        config_name = config_dir.name  # Base, Communication, OpenCode, Orchestrator
        for model_dir in sorted(config_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            model_display = FOLDER_TO_MODEL.get(model_dir.name, model_dir.name)
            for run_dir in sorted(model_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                csv_file = run_dir / "beer_game_detailed_log.csv"
                config_file = run_dir / "sim_config.json"
                if csv_file.exists():
                    runs.append({
                        'path': str(run_dir),
                        'config': config_name,
                        'model': model_display,
                        'model_folder': model_dir.name,
                        'run_id': run_dir.name,
                    })
    return runs

def load_run_data(run_info):
    """Load CSV + sim_config for one run."""
    run_dir = Path(run_info['path'])

    # Load CSV
    csv_path = run_dir / "beer_game_detailed_log.csv"
    df = pd.read_csv(csv_path)

    # Load sim_config
    config_path = run_dir / "sim_config.json"
    config_json = {}
    demand_pattern = []
    if config_path.exists():
        with open(config_path) as f:
            config_json = json.load(f)
        ds = config_json.get('demand_settings', {})
        demand_pattern = ds.get('external_demand_pattern', [])

    # Extract demand from CSV if not in config
    if not demand_pattern:
        retailer_df = df[df['role_name'] == 'Retailer'].sort_values('round_index')
        demand_pattern = retailer_df['external_demand'].tolist()

    # Determine actual rounds completed (exclude round 0 initial state)
    play_rounds = df[df['round_index'] > 0]['round_index'].nunique()
    max_round = df['round_index'].max()

    # Check bankruptcy
    final_round_data = df[df['round_index'] == max_round]
    min_balance = final_round_data['ending_balance'].min()
    bankrupt = min_balance <= 0 or max_round < 99  # 100 rounds = indices 0-99
    bankruptcy_round = None
    bankrupt_agent = None

    if bankrupt:
        # Find first round where any agent has balance <= 0
        for r in sorted(df['round_index'].unique()):
            round_data = df[df['round_index'] == r]
            for _, row in round_data.iterrows():
                if row['ending_balance'] <= 0:
                    bankruptcy_round = r
                    bankrupt_agent = row['role_name']
                    break
            if bankruptcy_round is not None:
                break
        # If no agent hit 0 but simulation ended early
        if bankruptcy_round is None and max_round < 99:
            bankruptcy_round = max_round

    # Final balances
    final_balances = {}
    for _, row in final_round_data.iterrows():
        final_balances[row['role_name']] = row['ending_balance']

    return {
        'meta': run_info,
        'df': df,
        'config_json': config_json,
        'demand_pattern': demand_pattern,
        'num_rounds': max_round + 1,  # includes round 0
        'max_round': max_round,
        'bankrupt': bankrupt,
        'bankruptcy_round': bankruptcy_round,
        'bankrupt_agent': bankrupt_agent,
        'final_balances': final_balances,
        'total_final_balance': sum(final_balances.values()),
        'min_final_balance': min(final_balances.values()) if final_balances else 0,
    }

# Discover and load all runs
run_infos = discover_runs(BASE_PATH)
print(f"Discovered {len(run_infos)} runs")

all_runs = []
for ri in run_infos:
    try:
        rd = load_run_data(ri)
        all_runs.append(rd)
    except Exception as e:
        print(f"  ERROR loading {ri['run_id']}: {e}")

print(f"Successfully loaded {len(all_runs)} runs")

# Summary
config_model_counts = defaultdict(lambda: defaultdict(int))
for r in all_runs:
    config_model_counts[r['meta']['config']][r['meta']['model']] += 1

print("\nRuns per Config × Model:")
print(f"{'Config':<15} " + " ".join(f"{m:<15}" for m in MODEL_ORDER))
for cfg in CONFIG_ORDER:
    counts = [str(config_model_counts[cfg].get(m, 0)) for m in MODEL_ORDER]
    print(f"{cfg:<15} " + " ".join(f"{c:<15}" for c in counts))

# %% [markdown]
# ## 3. Demand Curve Analysis

# %%
# Extract and analyze demand patterns
demand_data = []
for r in all_runs:
    dp = r['demand_pattern']
    # Skip round 0 (initial state, demand=0)
    if dp and dp[0] == 0:
        dp = dp[1:]
    if not dp:
        # Extract from CSV
        retailer = r['df'][r['df']['role_name'] == 'Retailer'].sort_values('round_index')
        dp = retailer[retailer['round_index'] > 0]['external_demand'].tolist()

    r['demand_clean'] = dp
    demand_data.append({
        'run_id': r['meta']['run_id'],
        'config': r['meta']['config'],
        'model': r['meta']['model'],
        'demand_mean': np.mean(dp) if dp else 0,
        'demand_var': np.var(dp, ddof=1) if len(dp) > 1 else 0,
        'demand_std': np.std(dp, ddof=1) if len(dp) > 1 else 0,
        'demand_min': min(dp) if dp else 0,
        'demand_max': max(dp) if dp else 0,
        'demand_range': max(dp) - min(dp) if dp else 0,
        'demand_len': len(dp),
    })

demand_df = pd.DataFrame(demand_data)
print("Demand statistics across all runs:")
print(demand_df[['demand_mean', 'demand_var', 'demand_std', 'demand_min', 'demand_max']].describe().round(2))

# Check if demands are the same across runs
unique_demands = set()
for r in all_runs:
    dp = r.get('demand_clean', [])
    if dp:
        unique_demands.add(tuple(dp[:20]))  # first 20 values as key

print(f"\nUnique demand patterns (by first 20 values): {len(unique_demands)}")
if len(unique_demands) <= 5:
    print("Note: Most/all runs share the same demand pattern!")
else:
    print("Demand patterns vary across runs (random seeds differ)")

demand_df.to_csv(DATA_DIR / "demand_analysis.csv", index=False)

# %% [markdown]
# ## 4. Outcome Classification

# %%
def classify_outcome(run_data):
    """Classify run into outcome category."""
    r = run_data
    if not r['bankrupt']:
        if r['min_final_balance'] > r.get('config_json', {}).get('game_parameters', {}).get('initial_balance', 10000) * 0.1:
            return 'Success'
        else:
            return 'Marginal Success'
    else:
        br = r['bankruptcy_round'] or r['max_round']
        if br <= 10:
            return 'Immediate Failure'
        elif br <= 50:
            return 'Early Bankruptcy'
        else:
            return 'Late Bankruptcy'

# Classify all runs
outcomes = []
for r in all_runs:
    outcome = classify_outcome(r)
    r['outcome'] = outcome
    outcomes.append({
        'run_id': r['meta']['run_id'],
        'config': r['meta']['config'],
        'model': r['meta']['model'],
        'outcome': outcome,
        'bankrupt': r['bankrupt'],
        'bankruptcy_round': r['bankruptcy_round'],
        'bankrupt_agent': r['bankrupt_agent'],
        'survival_rounds': r['max_round'],
        'total_final_balance': r['total_final_balance'],
        'min_final_balance': r['min_final_balance'],
    })

outcome_df = pd.DataFrame(outcomes)

# Summary tables
print("=== Outcome by Configuration ===")
ct_config = pd.crosstab(outcome_df['config'], outcome_df['outcome'], margins=True)
ct_config = ct_config.reindex(CONFIG_ORDER + ['All'])
print(ct_config)

print("\n=== Outcome by Model ===")
ct_model = pd.crosstab(outcome_df['model'], outcome_df['outcome'], margins=True)
ct_model = ct_model.reindex(MODEL_ORDER + ['All'])
print(ct_model)

print("\n=== Success Rate by Config ===")
for cfg in CONFIG_ORDER:
    sub = outcome_df[outcome_df['config'] == cfg]
    sr = (sub['outcome'].isin(['Success', 'Marginal Success'])).mean() * 100
    print(f"  {cfg}: {sr:.0f}% ({(sub['outcome'].isin(['Success', 'Marginal Success'])).sum()}/{len(sub)})")

print("\n=== Success Rate by Model ===")
for mdl in MODEL_ORDER:
    sub = outcome_df[outcome_df['model'] == mdl]
    sr = (sub['outcome'].isin(['Success', 'Marginal Success'])).mean() * 100
    print(f"  {mdl}: {sr:.0f}% ({(sub['outcome'].isin(['Success', 'Marginal Success'])).sum()}/{len(sub)})")

print("\n=== Bankrupt Agent Distribution ===")
bankrupt_agents = outcome_df[outcome_df['bankrupt_agent'].notna()]['bankrupt_agent'].value_counts()
print(bankrupt_agents)

outcome_df.to_csv(DATA_DIR / "outcome_classification.csv", index=False)

# %% [markdown]
# ## 5. Failure Mode Analysis

# %%
def classify_failure_mode(run_data):
    """Classify the failure mechanism for bankrupt/poor runs."""
    if run_data['outcome'] in ['Success']:
        return 'N/A (Success)', 1.0, 'Run completed successfully'

    df = run_data['df']
    max_r = run_data['max_round']
    br = run_data['bankruptcy_round'] or max_r

    scores = {}

    # 1. Backlog Death Spiral: persistent rising backlog trend
    #    Rolling-window: backlog at t+W > backlog at t for majority of windows
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        backlogs = role_df['backlog'].values
        if len(backlogs) > 15:
            window = 10
            n_windows = len(backlogs) - window
            if n_windows > 5:
                increasing = sum(1 for t in range(n_windows) if backlogs[t + window] > backlogs[t])
                frac_increasing = increasing / n_windows
                final_vs_initial = backlogs[-1] / max(backlogs[0], 1)
                if frac_increasing >= 0.6 and final_vs_initial >= 2.0:
                    scores['Backlog Death Spiral'] = scores.get('Backlog Death Spiral', 0) + frac_increasing * final_vs_initial / 4

    # 2. Overordering Cascade: order spikes > 3x mean
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 5)].sort_values('round_index')
        orders = role_df['order_placed'].values
        if len(orders) > 10:
            mean_order = np.mean(orders[:20]) if len(orders) > 20 else np.mean(orders)
            if mean_order > 0:
                spikes = np.sum(orders > 3 * mean_order)
                if spikes >= 3:
                    scores['Overordering Cascade'] = scores.get('Overordering Cascade', 0) + spikes / 10

    # 3. Inventory Hoarding
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        inv = role_df['inventory'].values
        if len(inv) > 10:
            if np.max(inv) > 300:  # 3x initial inventory
                scores['Inventory Hoarding'] = scores.get('Inventory Hoarding', 0) + np.max(inv) / 500

    # 4. Demand Shock: bankruptcy near demand spike WITH causal evidence
    #    Requires temporal proximity AND correlated order spike from bankrupt role
    if run_data['bankrupt'] and br:
        demand = run_data.get('demand_clean', [])
        if demand and br < len(demand):
            local_demand = demand[max(0, br-5):br+1]
            if local_demand:
                demand_mean = np.mean(demand)
                demand_std = np.std(demand) if np.std(demand) > 0 else 1
                if max(local_demand) > demand_mean + 2.0 * demand_std:
                    bankrupt_role = run_data.get('bankrupt_agent')
                    if bankrupt_role:
                        role_df = df[(df['role_name'] == bankrupt_role) & (df['round_index'] > 0)].sort_values('round_index')
                        orders = role_df['order_placed'].values
                        if len(orders) > 10 and br < len(orders):
                            pre_orders = orders[max(0, br-8):max(0, br-3)]
                            crisis_orders = orders[max(0, br-3):br+1]
                            if len(pre_orders) > 0 and len(crisis_orders) > 0:
                                if np.mean(crisis_orders) > 1.5 * np.mean(pre_orders):
                                    scores['Demand Shock'] = 0.85

    # 5. Wealth Concentration
    final_balances = list(run_data['final_balances'].values())
    if len(final_balances) == 4:
        sorted_b = np.sort(final_balances)
        if sorted_b[-1] > 0 and sorted_b[0] <= 0:
            spread = (sorted_b[-1] - sorted_b[0]) / max(abs(sorted_b[-1]), 1)
            scores['Wealth Concentration'] = min(0.5 + spread / 20000, 0.9)

    # 6. Mid-Chain Squeeze: middle role bankrupts while Retailer stays healthy
    if run_data['bankrupt']:
        bankrupt_role = run_data.get('bankrupt_agent')
        if bankrupt_role in ['Distributor', 'Wholesaler']:
            retailer_balance = run_data['final_balances'].get('Retailer', 0)
            factory_balance = run_data['final_balances'].get('Factory', 0)
            starting_balance = 10000
            if retailer_balance > 0.5 * starting_balance and factory_balance > retailer_balance * 0.3:
                scores['Mid-Chain Squeeze'] = 0.85

    # 7. Coordination-Induced Oscillation: high balance volatility with decline
    #    Frequent sign changes in balance diffs + significant balance loss
    volatile_roles = 0
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        bal = role_df['ending_balance'].values
        if len(bal) > 20:
            diffs = np.diff(bal)
            nonzero_diffs = diffs[diffs != 0]
            if len(nonzero_diffs) > 5:
                signs = np.sign(nonzero_diffs)
                sign_changes = np.sum(np.diff(signs) != 0)
                frac_oscillating = sign_changes / len(signs)
                total_loss = (bal[0] - bal[-1]) / max(bal[0], 1)
                if frac_oscillating > 0.4 and total_loss > 0.3:
                    volatile_roles += 1
    if volatile_roles >= 2:
        scores['Coordination Oscillation'] = 0.6 + volatile_roles * 0.1

    if not scores:
        if run_data['outcome'] == 'Marginal Success':
            return 'Marginal (no clear failure)', 0.5, 'Survived but near-miss'
        return 'Unclassified', 0.3, 'Could not determine failure mode'

    best_mode = max(scores, key=scores.get)
    return best_mode, min(scores[best_mode], 1.0), f"Score: {scores[best_mode]:.2f}"

# Classify all
failure_data = []
for r in all_runs:
    mode, conf, expl = classify_failure_mode(r)
    r['failure_mode'] = mode
    failure_data.append({
        'run_id': r['meta']['run_id'],
        'config': r['meta']['config'],
        'model': r['meta']['model'],
        'outcome': r['outcome'],
        'failure_mode': mode,
        'confidence': conf,
        'explanation': expl,
    })

failure_df = pd.DataFrame(failure_data)

print("=== Failure Mode Distribution ===")
print(failure_df['failure_mode'].value_counts())

print("\n=== Failure Mode by Configuration ===")
ct = pd.crosstab(failure_df['failure_mode'], failure_df['config'])
print(ct)

print("\n=== Failure Mode by Model ===")
ct2 = pd.crosstab(failure_df['failure_mode'], failure_df['model'])
print(ct2)

failure_df.to_csv(DATA_DIR / "failure_modes.csv", index=False)

# %% [markdown]
# ## 6. Rolling Window Variance Engine

# %%
def rolling_cross_run_variance(time_series_list, window=5, min_series=1):
    """
    Compute rolling cross-run variance at each timestep.

    At each timestep t, collects values from all N replicate runs
    in window [t-W, t+W] and computes mean/variance.
    Handles variable-length series: uses all available data at each t.

    Args:
        time_series_list: list of N arrays, each of variable length
        window: half-width W (default 5 -> 11-step window)
        min_series: minimum number of series that must have data at t

    Returns:
        mean_curve, lower_band, upper_band, variance_curve
    """
    if not time_series_list or all(len(s) == 0 for s in time_series_list):
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Use LONGEST series length (not shortest)
    series = [np.array(s, dtype=float) for s in time_series_list if len(s) > 0]
    T = max(len(s) for s in series)
    N = len(series)

    mean_curve = np.full(T, np.nan)
    variance_curve = np.full(T, np.nan)

    for t in range(T):
        t_start = max(0, t - window)
        t_end = min(T, t + window + 1)

        values = []
        n_contributing = 0
        for s in series:
            # Only use this series if it has data at timestep t
            if t < len(s):
                n_contributing += 1
                local_end = min(len(s), t_end)
                values.extend(s[t_start:local_end])

        if n_contributing >= min_series and len(values) > 0:
            values = np.array(values)
            mean_curve[t] = np.mean(values)
            if len(values) > 1:
                variance_curve[t] = np.var(values, ddof=1)
            else:
                variance_curve[t] = 0

    # Forward-fill any NaNs at the end (shouldn't happen with min_series=1)
    std_curve = np.sqrt(np.nan_to_num(variance_curve, nan=0))
    mean_clean = np.nan_to_num(mean_curve, nan=0)
    return mean_clean, mean_clean - std_curve, mean_clean + std_curve, variance_curve


def get_time_series_by_group(all_runs, metric, role=None, aggregate_roles=False):
    """
    Group runs by (config, model) and extract time series.

    Args:
        metric: column name from CSV (e.g., 'inventory', 'ending_balance', 'order_placed')
        role: specific role to filter (None = all roles)
        aggregate_roles: if True, sum across roles per round

    Returns:
        dict of (config, model) -> list of time series arrays
    """
    groups = defaultdict(list)

    for r in all_runs:
        key = (r['meta']['config'], r['meta']['model'])
        df = r['df']

        if aggregate_roles:
            # Sum metric across all roles per round
            round_data = df[df['round_index'] > 0].groupby('round_index')[metric].sum().sort_index()
            groups[key].append(round_data.values)
        elif role:
            role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
            groups[key].append(role_df[metric].values)
        else:
            # Return per-role dict
            for rl in ROLE_ORDER:
                role_df = df[(df['role_name'] == rl) & (df['round_index'] > 0)].sort_values('round_index')
                groups[(key[0], key[1], rl)].append(role_df[metric].values)

    return dict(groups)


def get_time_series_by_config(all_runs, metric, role=None, aggregate_roles=False):
    """Group runs by config only (aggregate across models)."""
    groups = defaultdict(list)
    for r in all_runs:
        key = r['meta']['config']
        df = r['df']
        if aggregate_roles:
            round_data = df[df['round_index'] > 0].groupby('round_index')[metric].sum().sort_index()
            groups[key].append(round_data.values)
        elif role:
            role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
            groups[key].append(role_df[metric].values)
    return dict(groups)

print("Rolling variance engine ready.")

# Test
test_groups = get_time_series_by_config(all_runs, 'ending_balance', aggregate_roles=True)
for cfg, series_list in test_groups.items():
    print(f"  {cfg}: {len(series_list)} runs, lengths: {[len(s) for s in series_list]}")

# %% [markdown]
# ## 7. Bullwhip Effect Calculation

# %%
def compute_bullwhip_metrics(run_data):
    """Compute demand-normalized Bullwhip Effect metrics for one run."""
    df = run_data['df']
    demand = run_data.get('demand_clean', [])

    # Get order series per role (excluding round 0)
    orders = {}
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        orders[role] = role_df['order_placed'].values

    # Demand variance (from actual demand pattern, excluding round 0)
    if demand:
        demand_arr = np.array(demand[1:] if demand[0] == 0 else demand, dtype=float)
    else:
        demand_arr = np.array([10.0])  # fallback

    demand_var = np.var(demand_arr, ddof=1) if len(demand_arr) > 1 else 1.0
    demand_var = max(demand_var, 0.01)  # floor

    # BWE ratios (demand-normalized)
    bwe_ratios = {}
    for role in ROLE_ORDER:
        o = orders.get(role, np.array([]))
        if len(o) > 1:
            order_var = np.var(o, ddof=1)
            bwe_ratios[role] = order_var / demand_var
        else:
            bwe_ratios[role] = 0

    # Classic pairwise ratios
    pairwise = {}
    pairs = [('Retailer', 'Wholesaler'), ('Wholesaler', 'Distributor'), ('Distributor', 'Factory')]
    for downstream, upstream in pairs:
        d_var = np.var(orders.get(downstream, [0]), ddof=1) if len(orders.get(downstream, [])) > 1 else 0.01
        u_var = np.var(orders.get(upstream, [0]), ddof=1) if len(orders.get(upstream, [])) > 1 else 0
        pairwise[f"{upstream}/{downstream}"] = u_var / max(d_var, 0.01)

    bwe_integral = sum(pairwise.values())
    bwe_max = max(pairwise.values()) if pairwise else 0

    # BWE episodes: detect all periods where rolling Factory variance ratio > 1.5
    # sustained for at least k=3 consecutive rounds. Returns list of (start, end) tuples.
    factory_orders = orders.get('Factory', np.array([]))
    bwe_episodes = []
    bwe_onset = np.nan
    if len(factory_orders) > 20 and len(demand_arr) > 20:
        window = 20
        required = 3
        # First pass: compute ratio at each round
        T = min(len(factory_orders), len(demand_arr))
        above = np.zeros(T, dtype=bool)
        for t in range(window, T):
            f_var = np.var(factory_orders[t-window:t], ddof=1)
            d_var_local = np.var(demand_arr[max(0,t-window):t], ddof=1)
            if d_var_local > 0.01 and f_var / d_var_local > 1.5:
                above[t] = True

        # Second pass: extract episodes (runs of True with length >= required)
        in_episode = False
        ep_start = 0
        for t in range(window, T):
            if above[t] and not in_episode:
                ep_start = t
                in_episode = True
            elif not above[t] and in_episode:
                if t - ep_start >= required:
                    bwe_episodes.append((ep_start, t - 1))
                in_episode = False
        # Close final episode if still active
        if in_episode and T - 1 - ep_start >= required:
            bwe_episodes.append((ep_start, T - 1))

        # bwe_onset = start of first episode (for backwards compat)
        if bwe_episodes:
            bwe_onset = bwe_episodes[0][0]

    return {
        'bwe_ratios': bwe_ratios,
        'pairwise_ratios': pairwise,
        'bwe_integral': bwe_integral,
        'bwe_max': bwe_max,
        'bwe_onset': bwe_onset,
        'bwe_episodes': bwe_episodes,
        'demand_var': demand_var,
    }

# Compute for all runs
bullwhip_data = []
for r in all_runs:
    bwe = compute_bullwhip_metrics(r)
    r['bwe'] = bwe
    row = {
        'run_id': r['meta']['run_id'],
        'config': r['meta']['config'],
        'model': r['meta']['model'],
        'bwe_integral': bwe['bwe_integral'],
        'bwe_max': bwe['bwe_max'],
        'bwe_onset': bwe['bwe_onset'],
        'demand_var': bwe['demand_var'],
    }
    for role in ROLE_ORDER:
        row[f'bwe_{role.lower()}'] = bwe['bwe_ratios'].get(role, 0)
    for pair_name, val in bwe['pairwise_ratios'].items():
        row[f'pairwise_{pair_name.replace("/", "_over_")}'] = val
    bullwhip_data.append(row)

bullwhip_df = pd.DataFrame(bullwhip_data)

print("=== BWE by Configuration ===")
for cfg in CONFIG_ORDER:
    sub = bullwhip_df[bullwhip_df['config'] == cfg]
    print(f"  {cfg}: BWE integral = {sub['bwe_integral'].mean():.2f} ± {sub['bwe_integral'].std():.2f}, "
          f"onset = {sub['bwe_onset'].mean():.0f}")

print("\n=== BWE by Model ===")
for mdl in MODEL_ORDER:
    sub = bullwhip_df[bullwhip_df['model'] == mdl]
    print(f"  {mdl}: BWE integral = {sub['bwe_integral'].mean():.2f} ± {sub['bwe_integral'].std():.2f}")

bullwhip_df.to_csv(DATA_DIR / "bullwhip_metrics.csv", index=False)

# %% [markdown]
# ## 8. Curve Pattern Metrics

# %%
def compute_curve_patterns(run_data):
    """Compute qualitative curve characteristics."""
    df = run_data['df']
    metrics = {}

    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        orders = role_df['order_placed'].values.astype(float)
        inventory = role_df['inventory'].values.astype(float)
        balance = role_df['ending_balance'].values.astype(float)

        prefix = role.lower()

        # Spikiness: ratio of diff-variance to overall variance (sample variance, ddof=1)
        if len(orders) > 2 and np.var(orders, ddof=1) > 0:
            metrics[f'{prefix}_spikiness'] = np.var(np.diff(orders), ddof=1) / max(np.var(orders, ddof=1), 0.01)
        else:
            metrics[f'{prefix}_spikiness'] = 0

        # Order autocorrelation (lag-1)
        if len(orders) > 2:
            ac = np.corrcoef(orders[:-1], orders[1:])[0, 1]
            metrics[f'{prefix}_autocorr'] = ac if not np.isnan(ac) else 0
        else:
            metrics[f'{prefix}_autocorr'] = 0

        # Balance trend stability (R² of linear fit)
        if len(balance) > 5:
            x = np.arange(len(balance))
            slope, intercept, r_value, _, _ = stats.linregress(x, balance)
            metrics[f'{prefix}_balance_r2'] = r_value ** 2
            metrics[f'{prefix}_balance_slope'] = slope
        else:
            metrics[f'{prefix}_balance_r2'] = 0
            metrics[f'{prefix}_balance_slope'] = 0

        # Inventory efficiency: fulfillment rate
        shipped = role_df['shipment_sent_downstream'].values.astype(float)
        received_orders = role_df['order_received'].values.astype(float)
        if np.sum(received_orders) > 0:
            metrics[f'{prefix}_fulfillment_rate'] = np.sum(shipped) / np.sum(received_orders)
        else:
            metrics[f'{prefix}_fulfillment_rate'] = 1.0

    # System-level metrics
    total_balance = df[df['round_index'] > 0].groupby('round_index')['ending_balance'].sum().sort_index().values
    if len(total_balance) > 5:
        x = np.arange(len(total_balance))
        slope, _, r2, _, _ = stats.linregress(x, total_balance)
        metrics['system_balance_slope'] = slope
        metrics['system_balance_r2'] = r2 ** 2

        # Profit steepness (early rounds)
        early = total_balance[:min(20, len(total_balance))]
        if len(early) > 1:
            metrics['profit_steepness'] = np.mean(np.diff(early))
        else:
            metrics['profit_steepness'] = 0

    # Average spikiness across roles
    spike_vals = [metrics.get(f'{r.lower()}_spikiness', 0) for r in ROLE_ORDER]
    metrics['avg_spikiness'] = np.mean(spike_vals)

    return metrics

# Compute for all runs
pattern_data = []
for r in all_runs:
    patterns = compute_curve_patterns(r)
    r['patterns'] = patterns
    row = {
        'run_id': r['meta']['run_id'],
        'config': r['meta']['config'],
        'model': r['meta']['model'],
        **patterns,
    }
    pattern_data.append(row)

pattern_df = pd.DataFrame(pattern_data)

print("=== Average Spikiness by Config ===")
for cfg in CONFIG_ORDER:
    sub = pattern_df[pattern_df['config'] == cfg]
    print(f"  {cfg}: {sub['avg_spikiness'].mean():.3f} ± {sub['avg_spikiness'].std():.3f}")

print("\n=== System Balance Slope by Model ===")
for mdl in MODEL_ORDER:
    sub = pattern_df[pattern_df['model'] == mdl]
    print(f"  {mdl}: slope = {sub['system_balance_slope'].mean():.1f} $/round")

pattern_df.to_csv(DATA_DIR / "curve_patterns.csv", index=False)

# %% [markdown]
# ## 9. Compiled Summary Statistics

# %%
# Merge all metrics into one master table
compiled = outcome_df.merge(
    bullwhip_df[['run_id', 'bwe_integral', 'bwe_max', 'bwe_onset', 'demand_var',
                 'bwe_retailer', 'bwe_wholesaler', 'bwe_distributor', 'bwe_factory']],
    on='run_id', how='left'
).merge(
    failure_df[['run_id', 'failure_mode']],
    on='run_id', how='left'
).merge(
    pattern_df[['run_id', 'avg_spikiness', 'system_balance_slope', 'system_balance_r2', 'profit_steepness']],
    on='run_id', how='left'
)

# Add Gini coefficient
for i, r in enumerate(all_runs):
    fb = list(r['final_balances'].values())
    if len(fb) == 4 and sum(fb) != 0:
        sorted_b = np.sort(np.abs(fb))
        n = len(sorted_b)
        gini = (2 * np.sum(np.arange(1, n+1) * sorted_b)) / (n * np.sum(sorted_b)) - (n + 1) / n
        gini = max(0, min(1, gini))
    else:
        gini = 0
    compiled.loc[compiled['run_id'] == r['meta']['run_id'], 'gini'] = gini

compiled.to_csv(DATA_DIR / "compiled_results.csv", index=False)

# Summary by model
print("=== SUMMARY BY MODEL ===")
for mdl in MODEL_ORDER:
    sub = compiled[compiled['model'] == mdl]
    n = len(sub)
    sr = (sub['outcome'].isin(['Success', 'Marginal Success'])).mean() * 100
    fb = sub['total_final_balance']
    bwe = sub['bwe_integral']
    gini = sub['gini']
    print(f"\n{mdl} (N={n}):")
    print(f"  Success: {sr:.0f}%  |  Balance: ${fb.mean():,.0f} ± {fb.std():,.0f}  |  BWE: {bwe.mean():.1f} ± {bwe.std():.1f}  |  Gini: {gini.mean():.2f}")

print("\n=== SUMMARY BY CONFIGURATION ===")
for cfg in CONFIG_ORDER:
    sub = compiled[compiled['config'] == cfg]
    n = len(sub)
    sr = (sub['outcome'].isin(['Success', 'Marginal Success'])).mean() * 100
    fb = sub['total_final_balance']
    bwe = sub['bwe_integral']
    gini = sub['gini']
    print(f"\n{cfg} (N={n}):")
    print(f"  Success: {sr:.0f}%  |  Balance: ${fb.mean():,.0f} ± {fb.std():,.0f}  |  BWE: {bwe.mean():.1f} ± {bwe.std():.1f}  |  Gini: {gini.mean():.2f}")

# %% [markdown]
# ## 10. Figure 1: Performance Overview

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 9))

# Row 1: By Model  |  Row 2: By Config

# Panel A: Final Balance by Model
ax = axes[0, 0]
model_means = [compiled[compiled['model']==m]['total_final_balance'].mean() for m in MODEL_ORDER]
model_stds = [compiled[compiled['model']==m]['total_final_balance'].std() for m in MODEL_ORDER]
bars = ax.bar(range(len(MODEL_ORDER)), model_means, yerr=model_stds, capsize=4,
              color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Total Final Balance ($)')
ax.set_title('(a) Final Balance by Model')
ax.axhline(y=40000, color='gray', linestyle='--', alpha=0.5)
ax.text(0.02, 0.97, 'Initial (4×$10k)', transform=ax.transAxes, fontsize=7,
        va='top', ha='left', color='gray')

# Panel B: Outcomes by Model (stacked)
ax = axes[0, 1]
outcome_cats = ['Success', 'Marginal Success', 'Late Bankruptcy', 'Early Bankruptcy', 'Immediate Failure']
outcome_colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
bottom = np.zeros(len(MODEL_ORDER))
for oc, color in zip(outcome_cats, outcome_colors):
    vals = []
    for m in MODEL_ORDER:
        sub = compiled[compiled['model'] == m]
        vals.append((sub['outcome'] == oc).sum())
    ax.bar(range(len(MODEL_ORDER)), vals, bottom=bottom, color=color, label=oc, edgecolor='black', linewidth=0.3)
    bottom += vals
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Number of Runs')
ax.set_title('(b) Outcomes by Model')
ax.legend(fontsize=6, loc='upper right')

# Panel C: BWE by Model
ax = axes[0, 2]
bwe_means = [compiled[compiled['model']==m]['bwe_integral'].mean() for m in MODEL_ORDER]
bwe_stds = [compiled[compiled['model']==m]['bwe_integral'].std() for m in MODEL_ORDER]
ax.bar(range(len(MODEL_ORDER)), bwe_means, yerr=bwe_stds, capsize=4,
       color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Bullwhip Effect Integral')
ax.set_title('(c) BWE Integral by Model')

# Panel D: Final Balance by Config
ax = axes[1, 0]
cfg_means = [compiled[compiled['config']==c]['total_final_balance'].mean() for c in CONFIG_ORDER]
cfg_stds = [compiled[compiled['config']==c]['total_final_balance'].std() for c in CONFIG_ORDER]
ax.bar(range(len(CONFIG_ORDER)), cfg_means, yerr=cfg_stds, capsize=4,
       color=[CONFIG_COLORS[c] for c in CONFIG_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8)
ax.set_ylabel('Total Final Balance ($)')
ax.set_title('(d) Final Balance by Config')
ax.axhline(y=40000, color='gray', linestyle='--', alpha=0.5)
ax.text(0.02, 0.97, 'Initial (4×$10k)', transform=ax.transAxes, fontsize=7,
        va='top', ha='left', color='gray')

# Panel E: Outcomes by Config (stacked)
ax = axes[1, 1]
bottom = np.zeros(len(CONFIG_ORDER))
for oc, color in zip(outcome_cats, outcome_colors):
    vals = []
    for c in CONFIG_ORDER:
        sub = compiled[compiled['config'] == c]
        vals.append((sub['outcome'] == oc).sum())
    ax.bar(range(len(CONFIG_ORDER)), vals, bottom=bottom, color=color, label=oc, edgecolor='black', linewidth=0.3)
    bottom += vals
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8)
ax.set_ylabel('Number of Runs')
ax.set_title('(e) Outcomes by Config')

# Panel F: BWE by Config
ax = axes[1, 2]
bwe_cfg_means = [compiled[compiled['config']==c]['bwe_integral'].mean() for c in CONFIG_ORDER]
bwe_cfg_stds = [compiled[compiled['config']==c]['bwe_integral'].std() for c in CONFIG_ORDER]
ax.bar(range(len(CONFIG_ORDER)), bwe_cfg_means, yerr=bwe_cfg_stds, capsize=4,
       color=[CONFIG_COLORS[c] for c in CONFIG_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8)
ax.set_ylabel('Bullwhip Effect Integral')
ax.set_title('(f) BWE Integral by Config')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig01_performance_overview.png")
fig.savefig(EXPORT_FIG / "fig01_performance_overview.pdf")
plt.show()
print("Figure 1 saved.")

# %% [markdown]
# ## 11. Figure 2: Survival Analysis

# %%
def add_survival_zones(ax):
    """Add outcome-class background zones and boundary lines to a survival plot.

    Zones are defined as: rounds 0-10 (Immediate Failure, red), 10-50 (Early
    Bankruptcy, amber), 50-100 (Late Bankruptcy, lime). Labels are documented
    in the figure caption rather than on the axes to avoid title overlap.
    """
    zones = [
        (0, 10, '#f87171'),    # red-400  — Immediate Failure
        (10, 50, '#fbbf24'),   # amber-400 — Early Bankruptcy
        (50, 100, '#a3e635'),  # lime-400  — Late Bankruptcy
    ]
    for x0, x1, color in zones:
        ax.axvspan(x0, x1, alpha=0.10, color=color, zorder=0)
    # Boundary lines at class thresholds
    for x in [10, 50]:
        ax.axvline(x, color='#9ca3af', linestyle='--', linewidth=0.8, alpha=0.5, zorder=1)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: Survival by Configuration
ax = axes[0]
add_survival_zones(ax)
for cfg in CONFIG_ORDER:
    sub = compiled[compiled['config'] == cfg]
    survival_rounds = sub['survival_rounds'].values
    n_runs = len(survival_rounds)

    # KM-style: fraction surviving at each round
    rounds = np.arange(0, 101)
    survival_frac = np.array([np.mean(survival_rounds >= r) for r in rounds])

    ax.step(rounds, survival_frac, where='post', color=CONFIG_COLORS[cfg],
            linewidth=2, label=f"{cfg} (N={n_runs})")

ax.set_xlabel('Round')
ax.set_ylabel('Fraction Surviving')
ax.set_title('(a) Survival by Configuration')
ax.legend(fontsize=8)
ax.set_ylim(-0.05, 1.05)
ax.set_xlim(0, 100)

# Panel B: Survival by Model
ax = axes[1]
add_survival_zones(ax)
for mdl in MODEL_ORDER:
    sub = compiled[compiled['model'] == mdl]
    survival_rounds = sub['survival_rounds'].values
    n_runs = len(survival_rounds)

    rounds = np.arange(0, 101)
    survival_frac = np.array([np.mean(survival_rounds >= r) for r in rounds])

    ax.step(rounds, survival_frac, where='post', color=MODEL_COLORS[mdl],
            linewidth=2, label=f"{mdl} (N={n_runs})")

ax.set_xlabel('Round')
ax.set_ylabel('Fraction Surviving')
ax.set_title('(b) Survival by Model')
ax.legend(fontsize=8)
ax.set_ylim(-0.05, 1.05)
ax.set_xlim(0, 100)

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig02_survival_analysis.png")
fig.savefig(EXPORT_FIG / "fig02_survival_analysis.pdf")
plt.show()
print("Figure 2 saved.")

# %% [markdown]
# ## 12. Figure 3: Balance Trajectories with Rolling Variance

# %%
fig = plt.figure(figsize=(14, 12))
gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1.2])

# 2x2 grid: one panel per config
for idx, cfg in enumerate(CONFIG_ORDER):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])

    # Get all balance series for this config
    balance_series = []
    for r in all_runs:
        if r['meta']['config'] == cfg:
            total_bal = r['df'][r['df']['round_index'] > 0].groupby('round_index')['ending_balance'].sum().sort_index()
            balance_series.append(total_bal.values)

    if not balance_series:
        continue

    # Plot individual runs (thin, transparent)
    max_len = max(len(s) for s in balance_series)
    for s in balance_series:
        ax.plot(range(1, len(s)+1), s, color=CONFIG_COLORS[cfg], alpha=0.2, linewidth=0.8)

    # Rolling variance bands
    mean_c, lower, upper, var_c = rolling_cross_run_variance(balance_series, window=5)
    x = np.arange(1, len(mean_c)+1)
    ax.plot(x, mean_c, color=CONFIG_COLORS[cfg], linewidth=2.5, label=f'Mean (N={len(balance_series)})')
    ax.fill_between(x, lower, upper, color=CONFIG_COLORS[cfg], alpha=0.25, label='±1 SD (rolling)')

    ax.axhline(y=40000, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.axhline(y=0, color='red', linestyle='-', alpha=0.3, linewidth=0.8)
    ax.set_title(f'({chr(97+idx)}) {cfg}')
    ax.set_xlabel('Round')
    ax.set_ylabel('Total System Balance ($)')
    ax.legend(fontsize=7, loc='best')

# Bottom panel: all configs overlaid
ax = fig.add_subplot(gs[2, :])
for cfg in CONFIG_ORDER:
    balance_series = []
    for r in all_runs:
        if r['meta']['config'] == cfg:
            total_bal = r['df'][r['df']['round_index'] > 0].groupby('round_index')['ending_balance'].sum().sort_index()
            balance_series.append(total_bal.values)

    if balance_series:
        mean_c, lower, upper, _ = rolling_cross_run_variance(balance_series, window=5)
        x = np.arange(1, len(mean_c)+1)
        ax.plot(x, mean_c, color=CONFIG_COLORS[cfg], linewidth=2, label=cfg)
        ax.fill_between(x, lower, upper, color=CONFIG_COLORS[cfg], alpha=0.15)

ax.axhline(y=40000, color='gray', linestyle='--', alpha=0.4, linewidth=0.8, label='Initial (4×$10k)')
ax.axhline(y=0, color='red', linestyle='-', alpha=0.3, linewidth=0.8)
ax.set_title('(e) All Configurations Compared')
ax.set_xlabel('Round')
ax.set_ylabel('Total System Balance ($)')
ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig03_balance_trajectories.png")
fig.savefig(EXPORT_FIG / "fig03_balance_trajectories.pdf")
plt.show()
print("Figure 3 saved.")

# %% [markdown]
# ## 13. Figure 4: Inventory Trajectories by Role

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, cfg in enumerate(CONFIG_ORDER):
    ax = axes[idx // 2, idx % 2]

    for role in ROLE_ORDER:
        inv_series = []
        for r in all_runs:
            if r['meta']['config'] == cfg:
                role_df = r['df'][(r['df']['role_name'] == role) & (r['df']['round_index'] > 0)].sort_values('round_index')
                inv_series.append(role_df['inventory'].values.astype(float))

        if inv_series:
            mean_c, lower, upper, _ = rolling_cross_run_variance(inv_series, window=5)
            x = np.arange(1, len(mean_c)+1)
            ax.plot(x, mean_c, color=ROLE_COLORS[role], linewidth=1.5, label=role)
            ax.fill_between(x, lower, upper, color=ROLE_COLORS[role], alpha=0.15)

    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.axhline(y=0, color='red', linestyle=':', alpha=0.3, linewidth=0.8)
    ax.set_title(f'({chr(97+idx)}) {cfg}')
    ax.set_xlabel('Round')
    ax.set_ylabel('Inventory (units)')
    if idx == 0:
        ax.legend(fontsize=8)

plt.suptitle('Inventory Trajectories by Role and Configuration', fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig04_inventory_trajectories.png")
fig.savefig(EXPORT_FIG / "fig04_inventory_trajectories.pdf")
plt.show()
print("Figure 4 saved.")

# %% [markdown]
# ## 14. Figure 5: Orders & Bullwhip Visualization

# %%
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1])

# Top 2x2: Order trajectories per config
for idx, cfg in enumerate(CONFIG_ORDER):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])

    # Plot demand
    demand_series = []
    for r in all_runs:
        if r['meta']['config'] == cfg:
            d = r.get('demand_clean', [])
            if d:
                demand_series.append(np.array(d, dtype=float))

    if demand_series:
        mean_d, _, _, _ = rolling_cross_run_variance(demand_series, window=3)
        x_d = np.arange(1, len(mean_d)+1)
        ax.plot(x_d, mean_d, color='black', linewidth=1.5, linestyle='--', label='Demand', alpha=0.7)

    for role in ROLE_ORDER:
        order_series = []
        for r in all_runs:
            if r['meta']['config'] == cfg:
                role_df = r['df'][(r['df']['role_name'] == role) & (r['df']['round_index'] > 0)].sort_values('round_index')
                order_series.append(role_df['order_placed'].values.astype(float))

        if order_series:
            mean_c, lower, upper, _ = rolling_cross_run_variance(order_series, window=5)
            x = np.arange(1, len(mean_c)+1)
            ax.plot(x, mean_c, color=ROLE_COLORS[role], linewidth=1.2, label=role)
            ax.fill_between(x, lower, upper, color=ROLE_COLORS[role], alpha=0.1)

    # Add BWE episode shading (aggregate across runs for this config)
    cfg_runs = [r for r in all_runs if r['meta']['config'] == cfg]
    if cfg_runs:
        # Build a per-round count of how many runs are in a BWE episode
        max_t = 101
        episode_density = np.zeros(max_t)
        for r in cfg_runs:
            for (ep_start, ep_end) in r['bwe'].get('bwe_episodes', []):
                episode_density[ep_start:ep_end+1] += 1
        # Normalize to fraction of runs
        n_runs = len(cfg_runs)
        episode_frac = episode_density / n_runs

        # Shade where >30% of runs are in a BWE episode
        in_band = False
        band_start = 0
        total_bwe_rounds = 0
        first_band = True
        for t in range(max_t):
            if episode_frac[t] > 0.3 and not in_band:
                band_start = t
                in_band = True
            elif episode_frac[t] <= 0.3 and in_band:
                # Add legend entry only for first band
                if first_band:
                    ax.axvspan(band_start, t, color='red', alpha=0.08,
                               label='BWE episode')
                    first_band = False
                else:
                    ax.axvspan(band_start, t, color='red', alpha=0.08)
                total_bwe_rounds += t - band_start
                in_band = False
        if in_band:
            if first_band:
                ax.axvspan(band_start, max_t-1, color='red', alpha=0.08,
                           label='BWE episode')
            else:
                ax.axvspan(band_start, max_t-1, color='red', alpha=0.08)
            total_bwe_rounds += max_t - 1 - band_start

        # Mark onset of first episode + total BWE duration
        cfg_onset_vals = bullwhip_df[bullwhip_df['config'] == cfg]['bwe_onset']
        cfg_onset_vals = cfg_onset_vals[cfg_onset_vals < 100]
        if len(cfg_onset_vals) > 0:
            mean_onset = cfg_onset_vals.mean()
            ax.axvline(x=mean_onset, color='red', linestyle=':', linewidth=1.2, alpha=0.5,
                       label=f'BWE onset ($t^*$={mean_onset:.0f}), {total_bwe_rounds}r total')

    ax.set_title(f'({chr(97+idx)}) {cfg}')
    ax.set_xlabel('Round')
    ax.set_ylabel('Order Quantity')
    if idx == 0:
        ax.legend(fontsize=6, ncol=2)
    else:
        handles, labels = ax.get_legend_handles_labels()
        bwe_handles = [(h, l) for h, l in zip(handles, labels) if 'BWE' in l]
        if bwe_handles:
            ax.legend([h for h, l in bwe_handles], [l for h, l in bwe_handles],
                      fontsize=6, loc='upper right')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig05_orders_bullwhip.png")
fig.savefig(EXPORT_FIG / "fig05_orders_bullwhip.pdf")
plt.show()
print("Figure 5 saved.")

# %% [markdown]
# ## 15. Figure 6: Bullwhip Heatmaps

# %%
fig, axes = plt.subplots(1, 3, figsize=(22, 5))
fig.subplots_adjust(wspace=0.45)

# Panel A: BWE by Model × Config
ax = axes[0]
bwe_matrix = np.zeros((len(MODEL_ORDER), len(CONFIG_ORDER)))
for i, mdl in enumerate(MODEL_ORDER):
    for j, cfg in enumerate(CONFIG_ORDER):
        sub = bullwhip_df[(bullwhip_df['model'] == mdl) & (bullwhip_df['config'] == cfg)]
        bwe_matrix[i, j] = sub['bwe_integral'].mean() if len(sub) > 0 else np.nan

im = ax.imshow(bwe_matrix, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(len(MODEL_ORDER)))
ax.set_yticklabels(MODEL_ORDER, fontsize=8)
ax.set_title('(a) BWE Integral: Model × Config')
for i in range(len(MODEL_ORDER)):
    for j in range(len(CONFIG_ORDER)):
        if not np.isnan(bwe_matrix[i, j]):
            ax.text(j, i, f"{bwe_matrix[i,j]:.1f}", ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8)

# Panel B: BWE by Role × Config
ax = axes[1]
role_cfg_matrix = np.zeros((len(ROLE_ORDER), len(CONFIG_ORDER)))
for i, role in enumerate(ROLE_ORDER):
    for j, cfg in enumerate(CONFIG_ORDER):
        sub = bullwhip_df[bullwhip_df['config'] == cfg]
        col = f'bwe_{role.lower()}'
        role_cfg_matrix[i, j] = sub[col].mean() if len(sub) > 0 else np.nan

im = ax.imshow(role_cfg_matrix, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(len(ROLE_ORDER)))
ax.set_yticklabels(ROLE_ORDER, fontsize=8)
ax.set_title('(b) BWE Ratio: Role × Config')
for i in range(len(ROLE_ORDER)):
    for j in range(len(CONFIG_ORDER)):
        if not np.isnan(role_cfg_matrix[i, j]):
            ax.text(j, i, f"{role_cfg_matrix[i,j]:.1f}", ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8)

# Panel C: BWE by Role × Model
ax = axes[2]
role_model_matrix = np.zeros((len(ROLE_ORDER), len(MODEL_ORDER)))
for i, role in enumerate(ROLE_ORDER):
    for j, mdl in enumerate(MODEL_ORDER):
        sub = bullwhip_df[bullwhip_df['model'] == mdl]
        col = f'bwe_{role.lower()}'
        role_model_matrix[i, j] = sub[col].mean() if len(sub) > 0 else np.nan

im = ax.imshow(role_model_matrix, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=7)
ax.set_yticks(range(len(ROLE_ORDER)))
ax.set_yticklabels(ROLE_ORDER, fontsize=8)
ax.set_title('(c) BWE Ratio: Role × Model')
for i in range(len(ROLE_ORDER)):
    for j in range(len(MODEL_ORDER)):
        if not np.isnan(role_model_matrix[i, j]):
            ax.text(j, i, f"{role_model_matrix[i,j]:.1f}", ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig06_bullwhip_heatmaps.png")
fig.savefig(EXPORT_FIG / "fig06_bullwhip_heatmaps.pdf")
plt.show()
print("Figure 6 saved.")

# %% [markdown]
# ## 16. Figure 7: Backlog Trajectories

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, cfg in enumerate(CONFIG_ORDER):
    ax = axes[idx // 2, idx % 2]

    # Total system backlog
    backlog_series = []
    for r in all_runs:
        if r['meta']['config'] == cfg:
            bl = r['df'][r['df']['round_index'] > 0].groupby('round_index')['backlog'].sum().sort_index()
            backlog_series.append(bl.values.astype(float))

    if backlog_series:
        # Individual runs
        for s in backlog_series:
            ax.plot(range(1, len(s)+1), s, color=CONFIG_COLORS[cfg], alpha=0.15, linewidth=0.6)

        mean_c, lower, upper, _ = rolling_cross_run_variance(backlog_series, window=5)
        x = np.arange(1, len(mean_c)+1)
        n_label = len(backlog_series)
        ax.plot(x, mean_c, color=CONFIG_COLORS[cfg], linewidth=2, label=f'mean N = {n_label}')
        ax.fill_between(x, np.maximum(lower, 0), upper, color=CONFIG_COLORS[cfg], alpha=0.2)

    ax.set_title(f'({chr(97+idx)}) {cfg}')
    ax.set_xlabel('Round')
    ax.set_ylabel('Total System Backlog')
    ax.legend(fontsize=8)

plt.suptitle('Backlog Trajectories by Configuration', fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig07_backlog_trajectories.png")
fig.savefig(EXPORT_FIG / "fig07_backlog_trajectories.pdf")
plt.show()
print("Figure 7 saved.")

# %% [markdown]
# ## 17. Figure 8: Wealth Inequality

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Gini over time
ax = axes[0]
for cfg in CONFIG_ORDER:
    gini_series = []
    for r in all_runs:
        if r['meta']['config'] == cfg:
            df = r['df']
            rounds = sorted(df[df['round_index'] > 0]['round_index'].unique())
            gini_by_round = []
            for rd in rounds:
                balances = df[df['round_index'] == rd]['ending_balance'].values
                if len(balances) == 4 and np.sum(np.abs(balances)) > 0:
                    sorted_b = np.sort(np.abs(balances))
                    n = len(sorted_b)
                    g = (2 * np.sum(np.arange(1, n+1) * sorted_b)) / (n * np.sum(sorted_b)) - (n + 1) / n
                    gini_by_round.append(max(0, min(1, g)))
                else:
                    gini_by_round.append(0)
            gini_series.append(gini_by_round)

    if gini_series:
        mean_c, lower, upper, _ = rolling_cross_run_variance(gini_series, window=5)
        x = np.arange(1, len(mean_c)+1)
        ax.plot(x, mean_c, color=CONFIG_COLORS[cfg], linewidth=2, label=cfg)
        ax.fill_between(x, np.maximum(lower, 0), np.minimum(upper, 1), color=CONFIG_COLORS[cfg], alpha=0.15)

ax.set_xlabel('Round')
ax.set_ylabel('Gini Coefficient')
ax.set_title('(a) Wealth Inequality Over Time')
ax.legend(fontsize=8)
ax.set_ylim(-0.05, 0.8)

# Panel B: Final balance by role
ax = axes[1]
x_pos = np.arange(len(ROLE_ORDER))
width = 0.2
for ci, cfg in enumerate(CONFIG_ORDER):
    means = []
    stds = []
    for role in ROLE_ORDER:
        vals = []
        for r in all_runs:
            if r['meta']['config'] == cfg:
                fb = r['final_balances'].get(role, 0)
                vals.append(fb)
        means.append(np.mean(vals) if vals else 0)
        stds.append(np.std(vals) if vals else 0)

    ax.bar(x_pos + ci * width, means, width, yerr=stds, capsize=2,
           color=CONFIG_COLORS[cfg], label=cfg, edgecolor='black', linewidth=0.3)

ax.set_xticks(x_pos + width * 1.5)
ax.set_xticklabels(ROLE_ORDER, fontsize=9)
ax.set_ylabel('Final Balance ($)')
ax.set_title('(b) Final Balance by Role')
ax.legend(fontsize=7)
ax.axhline(y=10000, color='gray', linestyle='--', alpha=0.4)

# Panel C: Balance trajectories comparison (Best vs Worst config)
ax = axes[2]
for cfg, style in [('Base', '--'), ('OpenCode', '-')]:
    for role in ROLE_ORDER:
        bal_series = []
        for r in all_runs:
            if r['meta']['config'] == cfg:
                role_df = r['df'][(r['df']['role_name'] == role) & (r['df']['round_index'] > 0)].sort_values('round_index')
                bal_series.append(role_df['ending_balance'].values.astype(float))

        if bal_series:
            mean_c, _, _, _ = rolling_cross_run_variance(bal_series, window=5)
            x = np.arange(1, len(mean_c)+1)
            ax.plot(x, mean_c, color=ROLE_COLORS[role], linewidth=1.5, linestyle=style,
                   label=f'{role} ({cfg})' if role == 'Retailer' or cfg == 'OpenCode' else '')

ax.set_xlabel('Round')
ax.set_ylabel('Balance ($)')
ax.set_title('(c) Role Balance: Base (dashed) vs OpenCode (solid)')
# Custom legend
legend_elements = [
    Line2D([0], [0], color='gray', linestyle='--', label='Base'),
    Line2D([0], [0], color='gray', linestyle='-', label='OpenCode'),
] + [Patch(facecolor=ROLE_COLORS[r], label=r) for r in ROLE_ORDER]
ax.legend(handles=legend_elements, fontsize=7, loc='best')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig08_wealth_inequality.png")
fig.savefig(EXPORT_FIG / "fig08_wealth_inequality.pdf")
plt.show()
print("Figure 8 saved.")

# %% [markdown]
# ## 18. Figure 9: Failure Mode Gallery

# %%
def pick_representative(all_runs, failure_mode, fallback_outcome=None, used_runs=None):
    """Pick the clearest representative run for a failure mode, avoiding duplicates."""
    if used_runs is None:
        used_runs = set()
    candidates = [r for r in all_runs
                  if r.get('failure_mode') == failure_mode
                  and r['meta']['run_id'] not in used_runs]
    if not candidates and fallback_outcome:
        candidates = [r for r in all_runs
                      if r.get('outcome') == fallback_outcome
                      and r['meta']['run_id'] not in used_runs]
    if candidates:
        # Prefer runs with more data (longer survival)
        candidates.sort(key=lambda r: r['max_round'], reverse=True)
        return candidates[0]
    return None

# Find representatives with deduplication
used_runs = set()
gallery_modes = [
    ('Backlog Death Spiral', 'Backlog Death Spiral', 'Early Bankruptcy'),
    ('Overordering Cascade', 'Overordering Cascade', None),
    ('Inventory Hoarding', 'Inventory Hoarding', None),
    ('Mid-Chain Squeeze', 'Mid-Chain Squeeze', None),
    ('Wealth Concentration', 'Wealth Concentration', None),
    ('Success', 'N/A (Success)', 'Success'),
]

failure_examples = {}
for label, mode, fallback in gallery_modes:
    rep = pick_representative(all_runs, mode, fallback, used_runs)
    if rep:
        failure_examples[label] = rep
        used_runs.add(rep['meta']['run_id'])

n_examples = len(failure_examples)
cols = min(3, n_examples)
rows = (n_examples + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
if n_examples == 1:
    axes = np.array([axes])
axes = axes.flatten()

# Secondary metric per failure mode: column name, label, color
SECONDARY_METRIC = {
    'Backlog Death Spiral': ('backlog', 'Backlog (units)', '#888888'),
    'Overordering Cascade': ('order_placed', 'Orders (units)', '#888888'),
    'Inventory Hoarding': ('inventory', 'Inventory (units)', '#888888'),
    'Mid-Chain Squeeze': ('backlog', 'Backlog (units)', '#888888'),
    'Wealth Concentration': ('order_placed', 'Orders (units)', '#888888'),
    'Success': ('inventory', 'Inventory (units)', '#888888'),
}

def gallery_model_label(run):
    """Use the recorded model for Sonnet runs whose folder label is misleading."""
    model_name = run['config_json'].get('model_settings', {}).get('model_name', '')
    if 'claude-sonnet-4-20250514' in model_name:
        return 'Sonnet 4'
    return run['meta']['model']

for idx, (mode, run) in enumerate(failure_examples.items()):
    ax = axes[idx]
    df = run['df']

    # Plot balance per role (primary axis)
    for role in ROLE_ORDER:
        role_df = df[(df['role_name'] == role) & (df['round_index'] > 0)].sort_values('round_index')
        ax.plot(role_df['round_index'], role_df['ending_balance'],
                color=ROLE_COLORS[role], linewidth=1.2, label=role)

    ax.axhline(y=0, color='red', linestyle='-', alpha=0.3)
    ax.set_title(f'({chr(97+idx)}) {mode.capitalize()}\n{gallery_model_label(run)} / {run["meta"]["config"]}', fontsize=9)
    ax.set_xlabel('Round', fontsize=8)
    ax.set_ylabel('Balance ($)', fontsize=8)
    if idx == 0:
        ax.legend(fontsize=6, loc='upper left')

    # Secondary axis: aggregate metric across all roles
    sec_col, sec_label, sec_color = SECONDARY_METRIC.get(mode, ('backlog', 'Backlog', '#888888'))
    if sec_col in df.columns:
        ax2 = ax.twinx()
        # Sum across all roles per round
        sec_data = df[df['round_index'] > 0].groupby('round_index')[sec_col].sum()
        ax2.fill_between(sec_data.index, 0, sec_data.values,
                         color=sec_color, alpha=0.15)
        ax2.plot(sec_data.index, sec_data.values,
                 color=sec_color, linewidth=0.8, linestyle='--', alpha=0.5)
        ax2.set_ylabel(sec_label, fontsize=7, color=sec_color)
        ax2.tick_params(axis='y', labelsize=6, colors=sec_color)

        # Tertiary: add inventory curve on same secondary axis for Overordering Cascade
        if mode == 'Overordering Cascade' and 'inventory' in df.columns:
            inv_data = df[df['round_index'] > 0].groupby('round_index')['inventory'].sum()
            ax2.plot(inv_data.index, inv_data.values,
                     color='#2563eb', linewidth=1.0, linestyle='-', alpha=0.45,
                     label='Inventory')
            ax2.fill_between(inv_data.index, 0, inv_data.values,
                             color='#2563eb', alpha=0.07)
            ax2.legend(fontsize=5, loc='center right')

# Hide unused axes
for idx in range(n_examples, len(axes)):
    axes[idx].set_visible(False)

plt.suptitle('Failure modes: representative cases', fontsize=13, y=1.02)
plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig09_failure_gallery.png", dpi=300, bbox_inches='tight')
fig.savefig(EXPORT_FIG / "fig09_failure_gallery.pdf", bbox_inches='tight')
plt.show()
print("Figure 9 saved.")

# %% [markdown]
# ## 19-20. Figures 10-11: Radar Charts

# %%
def make_radar(ax, metrics_dict, labels, colors, title):
    """Create a radar/spider chart."""
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0, 1)
    ax.tick_params(axis='y', labelsize=10)
    ax.set_title(title, fontsize=16, pad=25, fontweight='bold')

    for name, values in metrics_dict.items():
        vals = values + values[:1]
        ax.plot(angles, vals, 'o-', linewidth=2.5, label=name, color=colors[name], markersize=6)
        ax.fill(angles, vals, alpha=0.1, color=colors[name])

    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=11)

# Compute normalized metrics
def normalize_metric(series, higher_is_better=True):
    """Normalize to [0,1]."""
    min_v, max_v = series.min(), series.max()
    if max_v == min_v:
        return pd.Series(0.5, index=series.index)
    norm = (series - min_v) / (max_v - min_v)
    return norm if higher_is_better else 1 - norm

radar_labels = ['Success Rate', 'Final Balance', 'BWE Control', 'Wealth Equality', 'Order Stability', 'Profit Growth']

# By Model
model_radar = {}
for mdl in MODEL_ORDER:
    sub = compiled[compiled['model'] == mdl]
    model_radar[mdl] = [
        sub['outcome'].isin(['Success', 'Marginal Success']).mean(),
        0, 0, 0, 0, 0  # placeholder
    ]

# Normalize across models
all_fb = [compiled[compiled['model']==m]['total_final_balance'].mean() for m in MODEL_ORDER]
all_bwe = [compiled[compiled['model']==m]['bwe_integral'].mean() for m in MODEL_ORDER]
all_gini = [compiled[compiled['model']==m]['gini'].mean() for m in MODEL_ORDER]
all_spike = [compiled[compiled['model']==m]['avg_spikiness'].mean() for m in MODEL_ORDER]
all_slope = [compiled[compiled['model']==m]['system_balance_slope'].mean() for m in MODEL_ORDER]

for i, mdl in enumerate(MODEL_ORDER):
    fb_norm = (all_fb[i] - min(all_fb)) / max(max(all_fb) - min(all_fb), 1)
    bwe_norm = 1 - (all_bwe[i] - min(all_bwe)) / max(max(all_bwe) - min(all_bwe), 1)
    gini_norm = 1 - (all_gini[i] - min(all_gini)) / max(max(all_gini) - min(all_gini), 1)
    spike_norm = 1 - (all_spike[i] - min(all_spike)) / max(max(all_spike) - min(all_spike), 1)
    slope_norm = (all_slope[i] - min(all_slope)) / max(max(all_slope) - min(all_slope), 1)
    model_radar[mdl] = [model_radar[mdl][0], fb_norm, bwe_norm, gini_norm, spike_norm, slope_norm]

fig = plt.figure(figsize=(16, 14))
ax1 = fig.add_subplot(2, 2, 1, polar=True)
ax2 = fig.add_subplot(2, 2, 2, polar=True)
# Bottom row left empty for larger radar charts

make_radar(ax1, model_radar, radar_labels, MODEL_COLORS, 'Model Comparison')

# By Config
config_radar = {}
for cfg in CONFIG_ORDER:
    sub = compiled[compiled['config'] == cfg]
    config_radar[cfg] = [sub['outcome'].isin(['Success', 'Marginal Success']).mean(), 0, 0, 0, 0, 0]

cfg_fb = [compiled[compiled['config']==c]['total_final_balance'].mean() for c in CONFIG_ORDER]
cfg_bwe = [compiled[compiled['config']==c]['bwe_integral'].mean() for c in CONFIG_ORDER]
cfg_gini = [compiled[compiled['config']==c]['gini'].mean() for c in CONFIG_ORDER]
cfg_spike = [compiled[compiled['config']==c]['avg_spikiness'].mean() for c in CONFIG_ORDER]
cfg_slope = [compiled[compiled['config']==c]['system_balance_slope'].mean() for c in CONFIG_ORDER]

for i, cfg in enumerate(CONFIG_ORDER):
    fb_n = (cfg_fb[i] - min(cfg_fb)) / max(max(cfg_fb) - min(cfg_fb), 1)
    bwe_n = 1 - (cfg_bwe[i] - min(cfg_bwe)) / max(max(cfg_bwe) - min(cfg_bwe), 1)
    gini_n = 1 - (cfg_gini[i] - min(cfg_gini)) / max(max(cfg_gini) - min(cfg_gini), 1)
    spike_n = 1 - (cfg_spike[i] - min(cfg_spike)) / max(max(cfg_spike) - min(cfg_spike), 1)
    slope_n = (cfg_slope[i] - min(cfg_slope)) / max(max(cfg_slope) - min(cfg_slope), 1)
    config_radar[cfg] = [config_radar[cfg][0], fb_n, bwe_n, gini_n, spike_n, slope_n]

make_radar(ax2, config_radar, radar_labels, CONFIG_COLORS, 'Configuration Comparison')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig10_radar_charts.png")
fig.savefig(EXPORT_FIG / "fig10_radar_charts.pdf")
plt.show()
print("Figure 10 saved.")

# %% [markdown]
# ## 21. Figure 11: Demand Curve Impact

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel A: All demand patterns overlaid
ax = axes[0, 0]
for r in all_runs:
    d = r.get('demand_clean', [])
    if d:
        ax.plot(range(1, len(d)+1), d, alpha=0.1, color='gray', linewidth=0.5)

# Mean demand
all_demands = [r.get('demand_clean', []) for r in all_runs if r.get('demand_clean')]
if all_demands:
    mean_d, lower_d, upper_d, _ = rolling_cross_run_variance(all_demands, window=3)
    x_d = np.arange(1, len(mean_d)+1)
    ax.plot(x_d, mean_d, color='black', linewidth=2, label='Mean')
    ax.fill_between(x_d, lower_d, upper_d, color='blue', alpha=0.2, label='±1 SD')
ax.set_xlabel('Round')
ax.set_ylabel('External Demand')
ax.set_title('(a) All Demand Patterns')
ax.legend(fontsize=8)

# Panel B: Demand variance vs Final Balance
ax = axes[0, 1]
for r in all_runs:
    d = r.get('demand_clean', [])
    dv = np.var(d, ddof=1) if len(d) > 1 else 0
    cfg = r['meta']['config']
    mdl = r['meta']['model']
    marker = 'o' if not r['bankrupt'] else 'x'
    ax.scatter(dv, r['total_final_balance'], color=CONFIG_COLORS[cfg],
              marker=marker, alpha=0.6, s=40, edgecolors='black', linewidth=0.3)

# Legend
handles = [Patch(facecolor=CONFIG_COLORS[c], label=c) for c in CONFIG_ORDER]
handles += [Line2D([0], [0], marker='o', color='gray', label='Success', linestyle='None'),
            Line2D([0], [0], marker='x', color='gray', label='Bankrupt', linestyle='None')]
ax.legend(handles=handles, fontsize=7)
ax.set_xlabel('Demand Variance')
ax.set_ylabel('Total Final Balance ($)')
ax.set_title('(b) Demand Variance vs Performance')

# Panel C: Demand autocorr vs BWE
ax = axes[1, 0]
for r in all_runs:
    d = np.array(r.get('demand_clean', []), dtype=float)
    if len(d) > 2:
        ac = np.corrcoef(d[:-1], d[1:])[0, 1]
        if not np.isnan(ac):
            cfg = r['meta']['config']
            ax.scatter(ac, r['bwe']['bwe_integral'], color=CONFIG_COLORS[cfg],
                      alpha=0.6, s=40, edgecolors='black', linewidth=0.3)

ax.set_xlabel('Demand Autocorrelation (lag-1)')
ax.set_ylabel('BWE Integral')
ax.set_title('(c) Demand Predictability vs BWE')

# Panel D: Max demand vs bankruptcy
ax = axes[1, 1]
for r in all_runs:
    d = r.get('demand_clean', [])
    if d:
        max_d = max(d)
        outcome_binary = 0 if r['bankrupt'] else 1
        cfg = r['meta']['config']
        ax.scatter(max_d + np.random.uniform(-0.2, 0.2), outcome_binary + np.random.uniform(-0.05, 0.05),
                  color=CONFIG_COLORS[cfg], alpha=0.6, s=40, edgecolors='black', linewidth=0.3)

ax.set_xlabel('Max Demand in Sequence')
ax.set_ylabel('Outcome (0=Bankrupt, 1=Survived)')
ax.set_title('(d) Demand Extremes vs Survival')
ax.set_yticks([0, 1])
ax.set_yticklabels(['Bankrupt', 'Survived'])

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig11_demand_impact.png")
fig.savefig(EXPORT_FIG / "fig11_demand_impact.pdf")
plt.show()
print("Figure 11 saved.")

# %% [markdown]
# ## 22. Figure 12: Correlation Matrix

# %%
# Select numeric columns for correlation
corr_cols = ['total_final_balance', 'survival_rounds', 'bwe_integral', 'bwe_max',
             'bwe_onset', 'gini', 'avg_spikiness', 'system_balance_slope', 'profit_steepness']
corr_labels = ['Final Balance', 'Survival', 'BWE Integral', 'BWE Max',
               'BWE Onset', 'Gini', 'Spikiness', 'Balance Slope', 'Profit Steep.']

corr_data = compiled[corr_cols].dropna()
corr_matrix = corr_data.corr(method='spearman')

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(corr_labels)))
ax.set_xticklabels(corr_labels, fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(len(corr_labels)))
ax.set_yticklabels(corr_labels, fontsize=8)

for i in range(len(corr_labels)):
    for j in range(len(corr_labels)):
        val = corr_matrix.values[i, j]
        ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=7,
               color='white' if abs(val) > 0.5 else 'black')

plt.colorbar(im, ax=ax, label='Spearman Correlation')
ax.set_title('Metric Correlation Matrix (Spearman)')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig12_correlation_matrix.png")
fig.savefig(EXPORT_FIG / "fig12_correlation_matrix.pdf")
plt.show()
print("Figure 12 saved.")

# %% [markdown]
# ## 23. Statistical Tests

# %%
# Pairwise t-tests: Config comparisons on final balance
print("=== PAIRWISE T-TESTS: Configuration Comparisons ===")
print(f"{'Comparison':<30} {'t-stat':>8} {'p-value':>10} {'Effect (d)':>10} {'Sig':>5}")
print("-" * 68)

test_results = []
for i, cfg1 in enumerate(CONFIG_ORDER):
    for cfg2 in CONFIG_ORDER[i+1:]:
        v1 = compiled[compiled['config'] == cfg1]['total_final_balance'].dropna()
        v2 = compiled[compiled['config'] == cfg2]['total_final_balance'].dropna()
        if len(v1) > 1 and len(v2) > 1:
            t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            # Cohen's d
            pooled_std = np.sqrt((v1.std()**2 + v2.std()**2) / 2)
            d = (v1.mean() - v2.mean()) / pooled_std if pooled_std > 0 else 0
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f"{cfg1} vs {cfg2:<15} {t_stat:>8.2f} {p_val:>10.4f} {d:>10.2f} {sig:>5}")
            test_results.append({
                'comparison': f"{cfg1} vs {cfg2}",
                'metric': 'total_final_balance',
                't_statistic': t_stat,
                'p_value': p_val,
                'cohens_d': d,
                'significant': p_val < 0.05,
            })

# Chi-square: bankruptcy rates
print("\n=== CHI-SQUARE: Bankruptcy Rate Comparisons ===")
for i, cfg1 in enumerate(CONFIG_ORDER):
    for cfg2 in CONFIG_ORDER[i+1:]:
        s1 = compiled[compiled['config'] == cfg1]
        s2 = compiled[compiled['config'] == cfg2]
        b1 = s1['bankrupt'].sum()
        nb1 = len(s1) - b1
        b2 = s2['bankrupt'].sum()
        nb2 = len(s2) - b2
        contingency = np.array([[b1, nb1], [b2, nb2]])
        if contingency.sum() > 0:
            try:
                chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
                sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
                print(f"  {cfg1} vs {cfg2}: chi2={chi2:.2f}, p={p_val:.4f} {sig}")
                test_results.append({
                    'comparison': f"{cfg1} vs {cfg2}",
                    'metric': 'bankruptcy_rate',
                    't_statistic': chi2,
                    'p_value': p_val,
                    'cohens_d': None,
                    'significant': p_val < 0.05,
                })
            except:
                print(f"  {cfg1} vs {cfg2}: insufficient data")

# BWE comparison
print("\n=== T-TESTS: BWE Integral ===")
for i, cfg1 in enumerate(CONFIG_ORDER):
    for cfg2 in CONFIG_ORDER[i+1:]:
        v1 = compiled[compiled['config'] == cfg1]['bwe_integral'].dropna()
        v2 = compiled[compiled['config'] == cfg2]['bwe_integral'].dropna()
        if len(v1) > 1 and len(v2) > 1:
            t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            # Cohen's d (unweighted pooled SD, matching Eq. 15 in paper)
            pooled_std = np.sqrt((v1.std(ddof=1)**2 + v2.std(ddof=1)**2) / 2)
            d = (v1.mean() - v2.mean()) / pooled_std if pooled_std > 0 else 0
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f"  {cfg1} vs {cfg2}: t={t_stat:.2f}, p={p_val:.4f}, d={d:.2f} {sig}")
            test_results.append({
                'comparison': f"{cfg1} vs {cfg2}",
                'metric': 'bwe_integral',
                't_statistic': t_stat,
                'p_value': p_val,
                'cohens_d': d,
                'significant': p_val < 0.05,
            })

test_df = pd.DataFrame(test_results)
test_df.to_csv(EXPORT_TAB / "statistical_tests.csv", index=False)

# %% [markdown]
# ## 24. LaTeX Table Generation

# %%
def to_latex_table(df, caption, label, filename):
    """Generate a LaTeX table using booktabs."""
    latex = df.to_latex(
        index=True,
        escape=True,
        column_format='l' + 'r' * len(df.columns),
    )
    # Replace with booktabs
    latex = latex.replace('\\toprule', '\\toprule')
    latex = latex.replace('\\midrule', '\\midrule')
    latex = latex.replace('\\bottomrule', '\\bottomrule')

    full = f"""\\begin{{table}}[t]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\small
{latex}
\\end{{table}}
"""
    with open(EXPORT_TAB / filename, 'w') as f:
        f.write(full)
    print(f"  Saved {filename}")

# Table 1: Summary by Model
summary_model = []
for mdl in MODEL_ORDER:
    sub = compiled[compiled['model'] == mdl]
    n = len(sub)
    sr = sub['outcome'].isin(['Success', 'Marginal Success']).mean() * 100
    fb_mean, fb_std = sub['total_final_balance'].mean(), sub['total_final_balance'].std()
    bwe_mean, bwe_std = sub['bwe_integral'].mean(), sub['bwe_integral'].std()
    gini_mean = sub['gini'].mean()
    spike_mean = sub['avg_spikiness'].mean()
    summary_model.append({
        'Model': mdl,
        'N': n,
        'Success (%)': f"{sr:.0f}",
        'Balance ($)': f"{fb_mean:,.0f} ± {fb_std:,.0f}",
        'BWE': f"{bwe_mean:.1f} ± {bwe_std:.1f}",
        'Gini': f"{gini_mean:.2f}",
        'Spikiness': f"{spike_mean:.2f}",
    })

summary_model_df = pd.DataFrame(summary_model).set_index('Model')
to_latex_table(summary_model_df,
               'Performance summary by model across all configurations.',
               'tab:summary-model', 'tab_summary_by_model.tex')

# Table 2: Summary by Config
summary_config = []
for cfg in CONFIG_ORDER:
    sub = compiled[compiled['config'] == cfg]
    n = len(sub)
    sr = sub['outcome'].isin(['Success', 'Marginal Success']).mean() * 100
    fb_mean, fb_std = sub['total_final_balance'].mean(), sub['total_final_balance'].std()
    bwe_mean, bwe_std = sub['bwe_integral'].mean(), sub['bwe_integral'].std()
    gini_mean = sub['gini'].mean()
    summary_config.append({
        'Configuration': cfg,
        'N': n,
        'Success (%)': f"{sr:.0f}",
        'Balance ($)': f"{fb_mean:,.0f} ± {fb_std:,.0f}",
        'BWE': f"{bwe_mean:.1f} ± {bwe_std:.1f}",
        'Gini': f"{gini_mean:.2f}",
    })

summary_config_df = pd.DataFrame(summary_config).set_index('Configuration')
to_latex_table(summary_config_df,
               'Performance summary by coordination configuration.',
               'tab:summary-config', 'tab_summary_by_config.tex')

# Table 3: Failure Modes (also generate heatmap)
fm_ct = pd.crosstab(failure_df['failure_mode'], failure_df['config'])
fm_ct = fm_ct.reindex(columns=CONFIG_ORDER)
to_latex_table(fm_ct,
               'Distribution of failure modes across coordination configurations.',
               'tab:failure-modes', 'tab_failure_modes.tex')

# Failure mode heatmap
fig_fm, ax_fm = plt.subplots(figsize=(7, 4))
fm_matrix = fm_ct.values.astype(float)
fm_labels = list(fm_ct.index)
im = ax_fm.imshow(fm_matrix, cmap='YlOrRd', aspect='auto')
ax_fm.set_xticks(range(len(CONFIG_ORDER)))
ax_fm.set_xticklabels(CONFIG_ORDER, fontsize=9)
ax_fm.set_yticks(range(len(fm_labels)))
ax_fm.set_yticklabels(fm_labels, fontsize=9)
for i in range(len(fm_labels)):
    for j in range(len(CONFIG_ORDER)):
        val = int(fm_matrix[i, j])
        ax_fm.text(j, i, str(val), ha='center', va='center', fontsize=10,
                   fontweight='bold' if val > 0 else 'normal',
                   color='white' if val >= 8 else 'black')
plt.colorbar(im, ax=ax_fm, label='Count', shrink=0.8)
ax_fm.set_title('Failure Mode Distribution by Configuration', fontsize=11)
fig_fm.tight_layout()
fig_fm.savefig(EXPORT_FIG / "fig_failure_mode_heatmap.png", dpi=200, bbox_inches='tight')
fig_fm.savefig(EXPORT_FIG / "fig_failure_mode_heatmap.pdf", bbox_inches='tight')
print("Failure mode heatmap saved.")

# Table 4: BWE by Role
bwe_role = []
for role in ROLE_ORDER:
    row = {'Role': role}
    for cfg in CONFIG_ORDER:
        sub = bullwhip_df[bullwhip_df['config'] == cfg]
        col = f'bwe_{role.lower()}'
        mean_v = sub[col].mean()
        std_v = sub[col].std()
        row[cfg] = f"{mean_v:.1f} ± {std_v:.1f}"
    bwe_role.append(row)

bwe_role_df = pd.DataFrame(bwe_role).set_index('Role')
to_latex_table(bwe_role_df,
               'Demand-normalized Bullwhip Effect ratio by supply chain role and configuration.',
               'tab:bwe-role', 'tab_bwe_by_role.tex')

# BWE by Role heatmap (mean values, with ± std annotations)
fig_bwe, ax_bwe = plt.subplots(figsize=(7, 3.5))
bwe_mean_matrix = np.zeros((len(ROLE_ORDER), len(CONFIG_ORDER)))
bwe_std_matrix = np.zeros((len(ROLE_ORDER), len(CONFIG_ORDER)))
for i, role in enumerate(ROLE_ORDER):
    for j, cfg in enumerate(CONFIG_ORDER):
        sub = bullwhip_df[bullwhip_df['config'] == cfg]
        col = f'bwe_{role.lower()}'
        bwe_mean_matrix[i, j] = sub[col].mean()
        bwe_std_matrix[i, j] = sub[col].std()

im = ax_bwe.imshow(bwe_mean_matrix, cmap='YlOrRd', aspect='auto')
ax_bwe.set_xticks(range(len(CONFIG_ORDER)))
ax_bwe.set_xticklabels(CONFIG_ORDER, fontsize=9)
ax_bwe.set_yticks(range(len(ROLE_ORDER)))
ax_bwe.set_yticklabels(ROLE_ORDER, fontsize=9)
for i in range(len(ROLE_ORDER)):
    for j in range(len(CONFIG_ORDER)):
        m, s = bwe_mean_matrix[i, j], bwe_std_matrix[i, j]
        ax_bwe.text(j, i, f"{m:.0f}\n±{s:.0f}", ha='center', va='center', fontsize=8,
                    color='white' if m >= 150 else 'black')
plt.colorbar(im, ax=ax_bwe, label='BWE Ratio', shrink=0.8)
ax_bwe.set_title('Bullwhip Effect by Role and Configuration', fontsize=11)
fig_bwe.tight_layout()
fig_bwe.savefig(EXPORT_FIG / "fig_bwe_role_heatmap.png", dpi=200, bbox_inches='tight')
fig_bwe.savefig(EXPORT_FIG / "fig_bwe_role_heatmap.pdf", bbox_inches='tight')
print("BWE role heatmap saved.")

# Table 5: Statistical Tests
sig_tests = test_df[test_df['significant']].copy()
if len(sig_tests) > 0:
    sig_tests_display = sig_tests[['comparison', 'metric', 't_statistic', 'p_value', 'cohens_d']].copy()
    sig_tests_display.columns = ['Comparison', 'Metric', 'Statistic', 'p-value', "Cohen's d"]
    sig_tests_display = sig_tests_display.set_index('Comparison')
    to_latex_table(sig_tests_display,
                   'Significant pairwise comparisons between configurations.',
                   'tab:stat-tests', 'tab_statistical_tests.tex')

print("\nAll LaTeX tables saved to exports/tables/")

# Save CSV versions too
summary_model_df.to_csv(EXPORT_TAB / "summary_by_model.csv")
summary_config_df.to_csv(EXPORT_TAB / "summary_by_config.csv")
compiled.to_csv(EXPORT_TAB / "detailed_results.csv", index=False)

# %% [markdown]
# ## Summary
#
# ### Figures Generated
# 1. **fig01** — Performance Overview (6 panels: balance, outcomes, BWE by model/config)
# 2. **fig02** — Survival Analysis (KM curves + heatmap)
# 3. **fig03** — Balance Trajectories (rolling variance bands, all configs)
# 4. **fig04** — Inventory Trajectories (per role, per config)
# 5. **fig05** — Orders & Bullwhip (order trajectories + amplification profile)
# 6. **fig06** — Bullwhip Heatmaps (Model×Config, Role×Config, Role×Model)
# 7. **fig07** — Backlog Trajectories
# 8. **fig08** — Wealth Inequality (Gini over time, role balance, comparison)
# 9. **fig09** — Failure Mode Gallery (representative cases)
# 10. **fig10** — Radar Charts (model & config comparison)
# 11. **fig11** — Demand Curve Impact (variance vs performance, autocorr vs BWE)
# 12. **fig12** — Correlation Matrix (Spearman)
#
# ### Tables Generated
# 1. **tab_summary_by_model** — Performance by model
# 2. **tab_summary_by_config** — Performance by configuration
# 3. **tab_failure_modes** — Failure mode distribution
# 4. **tab_bwe_by_role** — BWE ratios by role
# 5. **tab_statistical_tests** — Significant comparisons

# %% [markdown]
# ## 25. Cost & Token Efficiency Analysis

# %%
# Load cost/token data from llm_session_summary.json and sim_config.json
cost_data = []
per_call_data = []

for r in all_runs:
    run_dir = Path(r['meta']['path'])
    run_id = r['meta']['run_id']
    config = r['meta']['config']
    model = r['meta']['model']

    # Load session summary
    summary_path = run_dir / "llm_session_summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    # Load final_results from sim_config
    config_json = r.get('config_json', {})
    final_results = config_json.get('final_results', {})

    # Prefer final_results, fall back to session summary
    total_cost = final_results.get('total_cost_usd', summary.get('total_cost_usd', 0))
    total_input = final_results.get('total_input_tokens', summary.get('total_input_tokens', 0))
    total_output = final_results.get('total_output_tokens', summary.get('total_output_tokens', 0))
    total_tokens = final_results.get('total_tokens', summary.get('total_tokens',
                                     (total_input or 0) + (total_output or 0)))
    duration = final_results.get('total_duration_seconds', summary.get('total_inference_time_seconds', 0))
    total_calls = summary.get('total_calls', 0)
    avg_latency = summary.get('average_inference_time_seconds', 0)

    cost_data.append({
        'run_id': run_id,
        'config': config,
        'model': model,
        'total_cost_usd': total_cost or 0,
        'total_input_tokens': total_input or 0,
        'total_output_tokens': total_output or 0,
        'total_tokens': total_tokens or 0,
        'total_calls': total_calls or 0,
        'duration_seconds': duration or 0,
        'avg_latency': avg_latency or 0,
        'survival_rounds': r['max_round'],
        'total_final_balance': r['total_final_balance'],
        'bankrupt': r['bankrupt'],
        'outcome': r.get('outcome', ''),
        'bwe_integral': r.get('bwe', {}).get('bwe_integral', 0),
    })

    # Load per-call metrics for detailed analysis
    metrics_path = run_dir / "llm_inference_metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        call = json.loads(line)
                        # Normalize field names
                        inp = call.get('input_tokens', call.get('prompt_tokens', 0))
                        out = call.get('output_tokens', call.get('completion_tokens', 0))
                        per_call_data.append({
                            'run_id': run_id,
                            'config': config,
                            'model': model,
                            'round_index': call.get('round_index', 0),
                            'agent_role': call.get('agent_role', ''),
                            'decision_type': call.get('decision_type', ''),
                            'input_tokens': inp or 0,
                            'output_tokens': out or 0,
                            'cost_usd': call.get('cost_usd', 0) or 0,
                            'inference_time': call.get('inference_time_seconds', 0) or 0,
                        })
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass

cost_df = pd.DataFrame(cost_data)
calls_df = pd.DataFrame(per_call_data) if per_call_data else pd.DataFrame()

# Fix OpenCode cost: recalculate from token counts using known model pricing
# OpenCode CLI reports near-zero costs (~$0.15 for runs worth ~$16) because its
# internal cost tracker doesn't reflect actual API pricing.
MODEL_PRICING = {
    'GPT-4.1-mini': {'input': 0.40, 'output': 1.60},
    'GPT-5.2': {'input': 2.00, 'output': 8.00},
    'Gemini-3-Flash': {'input': 0.10, 'output': 0.40},
    'Haiku 3.5': {'input': 0.80, 'output': 4.00},
    'Sonnet 4.5': {'input': 3.00, 'output': 15.00},
}
opencode_mask = cost_df['config'] == 'OpenCode'
for idx, row in cost_df[opencode_mask].iterrows():
    pricing = MODEL_PRICING.get(row['model'])
    if pricing and row['total_cost_usd'] < 1.0:
        recalc = (row['total_input_tokens'] * pricing['input'] / 1e6 +
                  row['total_output_tokens'] * pricing['output'] / 1e6)
        cost_df.at[idx, 'total_cost_usd'] = recalc

# Compute derived metrics
cost_df['cost_per_round'] = cost_df['total_cost_usd'] / cost_df['survival_rounds'].clip(lower=1)
cost_df['tokens_per_round'] = cost_df['total_tokens'] / cost_df['survival_rounds'].clip(lower=1)
cost_df['input_output_ratio'] = cost_df['total_input_tokens'] / cost_df['total_output_tokens'].clip(lower=1)
cost_df['balance_per_dollar'] = cost_df['total_final_balance'] / cost_df['total_cost_usd'].clip(lower=0.001)
cost_df['balance_per_round'] = cost_df['total_final_balance'] / cost_df['survival_rounds'].clip(lower=1)
cost_df['duration_minutes'] = cost_df['duration_seconds'] / 60

print("=== COST SUMMARY BY MODEL ===")
for mdl in MODEL_ORDER:
    sub = cost_df[cost_df['model'] == mdl]
    print(f"\n{mdl} (N={len(sub)}):")
    print(f"  Cost: ${sub['total_cost_usd'].mean():.2f} ± {sub['total_cost_usd'].std():.2f}")
    print(f"  Input tokens: {sub['total_input_tokens'].mean():,.0f} ± {sub['total_input_tokens'].std():,.0f}")
    print(f"  Output tokens: {sub['total_output_tokens'].mean():,.0f} ± {sub['total_output_tokens'].std():,.0f}")
    print(f"  I/O ratio: {sub['input_output_ratio'].mean():.1f}x")
    print(f"  Duration: {sub['duration_minutes'].mean():.1f} min")
    print(f"  Calls: {sub['total_calls'].mean():.0f}")

print("\n=== COST SUMMARY BY CONFIG ===")
for cfg in CONFIG_ORDER:
    sub = cost_df[cost_df['config'] == cfg]
    print(f"\n{cfg} (N={len(sub)}):")
    print(f"  Cost: ${sub['total_cost_usd'].mean():.2f} ± {sub['total_cost_usd'].std():.2f}")
    print(f"  Tokens: {sub['total_tokens'].mean():,.0f}")
    print(f"  Token multiplier vs Base: {sub['total_tokens'].mean() / cost_df[cost_df['config']=='Base']['total_tokens'].mean():.2f}x")

cost_df.to_csv(DATA_DIR / "cost_analysis.csv", index=False)

# %% [markdown]
# ## 26. Figure 13: Cost Overview

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# (a) Cost per run by model
ax = axes[0, 0]
means = [cost_df[cost_df['model']==m]['total_cost_usd'].mean() for m in MODEL_ORDER]
stds = [cost_df[cost_df['model']==m]['total_cost_usd'].std() for m in MODEL_ORDER]
ax.bar(range(len(MODEL_ORDER)), means, yerr=stds, capsize=4,
       color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Cost per Run (USD)')
ax.set_title('(a) API Cost by Model')

# (b) Cost per run by config
ax = axes[0, 1]
means = [cost_df[cost_df['config']==c]['total_cost_usd'].mean() for c in CONFIG_ORDER]
stds = [cost_df[cost_df['config']==c]['total_cost_usd'].std() for c in CONFIG_ORDER]
ax.bar(range(len(CONFIG_ORDER)), means, yerr=stds, capsize=4,
       color=[CONFIG_COLORS[c] for c in CONFIG_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8)
ax.set_ylabel('Cost per Run (USD)')
ax.set_title('(b) API Cost by Config')

# (c) Input tokens by model (stacked with output)
ax = axes[0, 2]
inp_means = [cost_df[cost_df['model']==m]['total_input_tokens'].mean()/1e6 for m in MODEL_ORDER]
out_means = [cost_df[cost_df['model']==m]['total_output_tokens'].mean()/1e6 for m in MODEL_ORDER]
x = range(len(MODEL_ORDER))
ax.bar(x, inp_means, label='Input', color='#3498db', edgecolor='black', linewidth=0.3)
ax.bar(x, out_means, bottom=inp_means, label='Output', color='#e74c3c', edgecolor='black', linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Tokens (millions)')
ax.set_title('(c) Token Usage by Model')
ax.legend(fontsize=8)

# (d) Input/Output ratio by model
ax = axes[1, 0]
ratios = [cost_df[cost_df['model']==m]['input_output_ratio'].mean() for m in MODEL_ORDER]
ax.bar(range(len(MODEL_ORDER)), ratios,
       color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Input / Output Token Ratio')
ax.set_title('(d) Input:Output Ratio')
ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)

# (e) Duration by model
ax = axes[1, 1]
dur_means = [cost_df[cost_df['model']==m]['duration_minutes'].mean() for m in MODEL_ORDER]
dur_stds = [cost_df[cost_df['model']==m]['duration_minutes'].std() for m in MODEL_ORDER]
ax.bar(range(len(MODEL_ORDER)), dur_means, yerr=dur_stds, capsize=4,
       color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([m.replace('-', '\n') for m in MODEL_ORDER], fontsize=8)
ax.set_ylabel('Wall-clock Duration (minutes)')
ax.set_title('(e) Run Duration by Model')

# (f) Calls per run by config
ax = axes[1, 2]
call_means = [cost_df[cost_df['config']==c]['total_calls'].mean() for c in CONFIG_ORDER]
call_stds = [cost_df[cost_df['config']==c]['total_calls'].std() for c in CONFIG_ORDER]
ax.bar(range(len(CONFIG_ORDER)), call_means, yerr=call_stds, capsize=4,
       color=[CONFIG_COLORS[c] for c in CONFIG_ORDER], edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8)
ax.set_ylabel('LLM API Calls per Run')
ax.set_title('(f) API Calls by Config')

plt.suptitle('Cost & Token Efficiency Overview', fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig13_cost_overview.png")
fig.savefig(EXPORT_FIG / "fig13_cost_overview.pdf")
plt.show()
print("Figure 13 saved.")

# %% [markdown]
# ## 27. Figure 14: Token Analysis & Per-Round Breakdown

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) Token multiplier: config overhead vs Base
ax = axes[0, 0]
base_tokens = cost_df[cost_df['config'] == 'Base']['total_tokens'].mean()
for ci, cfg in enumerate(CONFIG_ORDER):
    sub = cost_df[cost_df['config'] == cfg]
    multiplier = sub['total_tokens'].mean() / max(base_tokens, 1)
    ax.bar(ci, multiplier, color=CONFIG_COLORS[cfg], edgecolor='black', linewidth=0.5)
    ax.text(ci, multiplier + 0.05, f'{multiplier:.2f}x', ha='center', fontsize=9)

ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=9)
ax.set_ylabel('Token Multiplier (vs Base)')
ax.set_title('(a) Coordination Overhead')
ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)

# (b) Tokens per round by model×config heatmap
ax = axes[0, 1]
tpr_matrix = np.zeros((len(MODEL_ORDER), len(CONFIG_ORDER)))
for i, mdl in enumerate(MODEL_ORDER):
    for j, cfg in enumerate(CONFIG_ORDER):
        sub = cost_df[(cost_df['model'] == mdl) & (cost_df['config'] == cfg)]
        tpr_matrix[i, j] = sub['tokens_per_round'].mean() / 1000 if len(sub) > 0 else np.nan

im = ax.imshow(tpr_matrix, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(len(MODEL_ORDER)))
ax.set_yticklabels(MODEL_ORDER, fontsize=8)
ax.set_title('(b) Tokens per Round (thousands)')
for i in range(len(MODEL_ORDER)):
    for j in range(len(CONFIG_ORDER)):
        if not np.isnan(tpr_matrix[i, j]):
            ax.text(j, i, f"{tpr_matrix[i,j]:.1f}K", ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8)

# (c) Per-round token trajectory (if per-call data available)
ax = axes[1, 0]
if len(calls_df) > 0:
    for cfg in CONFIG_ORDER:
        sub = calls_df[calls_df['config'] == cfg]
        if len(sub) > 0:
            # Aggregate tokens per round
            round_tokens = sub.groupby('round_index').agg(
                total_tokens=('input_tokens', lambda x: x.sum() + sub.loc[x.index, 'output_tokens'].sum())
            ).reset_index()
            # Use rolling mean for smoothness
            if len(round_tokens) > 5:
                round_tokens = round_tokens.sort_values('round_index')
                smoothed = round_tokens['total_tokens'].rolling(5, center=True, min_periods=1).mean()
                ax.plot(round_tokens['round_index'], smoothed / 1000,
                       color=CONFIG_COLORS[cfg], linewidth=1.5, label=cfg)

    ax.set_xlabel('Round')
    ax.set_ylabel('Tokens per Round (thousands)')
    ax.set_title('(c) Token Usage Over Time')
    ax.legend(fontsize=8)
else:
    ax.text(0.5, 0.5, 'Per-call data\nnot available', transform=ax.transAxes,
           ha='center', va='center', fontsize=12, color='gray')
    ax.set_title('(c) Token Usage Over Time')

# (d) Tokens per agent role
ax = axes[1, 1]
if len(calls_df) > 0:
    role_tokens = calls_df.groupby('agent_role').agg(
        mean_input=('input_tokens', 'mean'),
        mean_output=('output_tokens', 'mean'),
    ).reset_index()
    role_tokens = role_tokens[role_tokens['agent_role'].isin(ROLE_ORDER + ['Orchestrator'])]
    role_tokens = role_tokens.set_index('agent_role')

    roles_present = [r for r in ROLE_ORDER + ['Orchestrator'] if r in role_tokens.index]
    x = range(len(roles_present))
    inp = [role_tokens.loc[r, 'mean_input'] for r in roles_present]
    out = [role_tokens.loc[r, 'mean_output'] for r in roles_present]

    ax.bar(x, inp, label='Input', color='#3498db', edgecolor='black', linewidth=0.3)
    ax.bar(x, out, bottom=inp, label='Output', color='#e74c3c', edgecolor='black', linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(roles_present, fontsize=8)
    ax.set_ylabel('Mean Tokens per Call')
    ax.set_title('(d) Tokens by Agent Role')
    ax.legend(fontsize=8)
else:
    ax.text(0.5, 0.5, 'Per-call data\nnot available', transform=ax.transAxes,
           ha='center', va='center', fontsize=12, color='gray')
    ax.set_title('(d) Tokens by Agent Role')

plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig14_token_analysis.png")
fig.savefig(EXPORT_FIG / "fig14_token_analysis.pdf")
plt.show()
print("Figure 14 saved.")

# %% [markdown]
# ## 28. Figure 15: Cost-Performance Tradeoffs

# %%
CONFIG_MARKERS = {'Base': 'o', 'Communication': 's', 'Orchestrator': 'D', 'OpenCode': '^'}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Helper: plot model×config errorbar points on a given axis
def _plot_errorbar_grid(ax, cost_df, x_col, y_col):
    """Plot mean ± std for each model×config group."""
    for mdl in MODEL_ORDER:
        for cfg in CONFIG_ORDER:
            sub = cost_df[(cost_df['model'] == mdl) & (cost_df['config'] == cfg)]
            if len(sub) < 1:
                continue
            ax.errorbar(
                sub[x_col].mean(), sub[y_col].mean(),
                xerr=sub[x_col].std() if len(sub) > 1 else 0,
                yerr=sub[y_col].std() if len(sub) > 1 else 0,
                marker=CONFIG_MARKERS[cfg], color=MODEL_COLORS[mdl],
                markersize=8, capsize=3, elinewidth=1,
                markeredgecolor='black', markeredgewidth=0.5,
                alpha=0.85, linestyle='none'
            )

# (a) Cost-per-round vs Balance-per-round
ax = axes[0, 0]
_plot_errorbar_grid(ax, cost_df, 'cost_per_round', 'balance_per_round')
ax.set_xlabel('API Cost per Round (USD)')
ax.set_ylabel('Balance per Round ($)')
ax.set_title('(a) Cost vs Performance (per round)')

# (b) Cost-per-round vs Survival Rounds
ax = axes[0, 1]
_plot_errorbar_grid(ax, cost_df, 'cost_per_round', 'survival_rounds')
ax.set_xlabel('API Cost per Round (USD)')
ax.set_ylabel('Survival Rounds')
ax.set_title('(b) Cost vs Survival (per round)')
ax.axhline(y=100, color='green', linestyle='--', alpha=0.3)

# (c) Cost Efficiency by Config (errorbar)
ax = axes[1, 0]
for ci, cfg in enumerate(CONFIG_ORDER):
    sub = cost_df[cost_df['config'] == cfg]
    vals = sub['balance_per_dollar'].clip(upper=100000)
    ax.bar(ci, vals.mean(), yerr=vals.std() if len(vals) > 1 else 0,
           capsize=4, color=CONFIG_COLORS[cfg], edgecolor='black',
           linewidth=0.5, alpha=0.8)
ax.set_xticks(range(len(CONFIG_ORDER)))
ax.set_xticklabels(CONFIG_ORDER, fontsize=9)
ax.set_ylabel('Balance per Dollar Spent')
ax.set_title('(c) Cost Efficiency by Config')

# (d) Cost-per-round vs BWE
ax = axes[1, 1]
_plot_errorbar_grid(ax, cost_df, 'cost_per_round', 'bwe_integral')
ax.set_xlabel('API Cost per Round (USD)')
ax.set_ylabel('BWE Integral')
ax.set_title('(d) Cost vs Bullwhip Effect (per round)')

# Combined legend: model colors + config shapes in one block (upper-left of panel a)
model_handles = [Patch(facecolor=MODEL_COLORS[m], edgecolor='black', linewidth=0.5, label=m)
                 for m in MODEL_ORDER]
spacer = [Line2D([0], [0], color='none', label='')]  # blank spacer line
config_handles = [Line2D([0], [0], marker=CONFIG_MARKERS[c], color='gray', linestyle='None',
                         markersize=7, markeredgecolor='black', markeredgewidth=0.5, label=c)
                  for c in CONFIG_ORDER]
axes[0, 0].legend(handles=model_handles + spacer + config_handles,
                  fontsize=6, loc='upper left', framealpha=0.9)

plt.suptitle('Cost-Performance Tradeoffs', fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(EXPORT_FIG / "fig15_cost_performance.png", dpi=200, bbox_inches='tight')
fig.savefig(EXPORT_FIG / "fig15_cost_performance.pdf", bbox_inches='tight')
plt.show()
print("Figure 15 saved.")

# %% [markdown]
# ## 29. Cost Summary Table

# %%
# LaTeX table: Cost summary by Model × Config
cost_summary = []
for mdl in MODEL_ORDER:
    row = {'Model': mdl}
    sub = cost_df[cost_df['model'] == mdl]
    row['Avg Cost'] = f"\\${sub['total_cost_usd'].mean():.2f}"
    row['Input Tok (K)'] = f"{sub['total_input_tokens'].mean()/1000:.0f}"
    row['Output Tok (K)'] = f"{sub['total_output_tokens'].mean()/1000:.0f}"
    row['I/O Ratio'] = f"{sub['input_output_ratio'].mean():.1f}"
    row['Calls'] = f"{sub['total_calls'].mean():.0f}"
    row['Duration (min)'] = f"{sub['duration_minutes'].mean():.1f}"
    row['\\$/round'] = f"{sub['cost_per_round'].mean():.4f}"
    cost_summary.append(row)

cost_summary_df = pd.DataFrame(cost_summary).set_index('Model')

# Save as LaTeX
latex = cost_summary_df.to_latex(escape=False, column_format='l' + 'r' * len(cost_summary_df.columns))
full_tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{API cost and token usage by model. Avg Cost is per 100-round simulation. I/O Ratio is input tokens divided by output tokens. Duration includes API latency.}}
\\label{{tab:cost-summary}}
\\small
\\resizebox{{\\columnwidth}}{{!}}{{
{latex.rstrip()}
}}
\\end{{table}}
"""

with open(EXPORT_TAB / "tab_cost_summary.tex", 'w') as f:
    f.write(full_tex)

# Also save config version
cost_cfg_summary = []
for cfg in CONFIG_ORDER:
    row = {'Configuration': cfg}
    sub = cost_df[cost_df['config'] == cfg]
    base_tok = cost_df[cost_df['config']=='Base']['total_tokens'].mean()
    row['Avg Cost'] = f"\\${sub['total_cost_usd'].mean():.2f}"
    row['Total Tok (K)'] = f"{sub['total_tokens'].mean()/1000:.0f}"
    row['Token Mult.'] = f"{sub['total_tokens'].mean()/max(base_tok,1):.2f}x"
    row['Calls'] = f"{sub['total_calls'].mean():.0f}"
    row['Duration (min)'] = f"{sub['duration_minutes'].mean():.1f}"
    cost_cfg_summary.append(row)

cost_cfg_df = pd.DataFrame(cost_cfg_summary).set_index('Configuration')
latex2 = cost_cfg_df.to_latex(escape=False, column_format='l' + 'r' * len(cost_cfg_df.columns))
full_tex2 = f"""\\begin{{table}}[t]
\\centering
\\caption{{API cost and coordination overhead by configuration. Token Multiplier is relative to Base configuration.}}
\\label{{tab:cost-config}}
\\small
{latex2}
\\end{{table}}
"""

with open(EXPORT_TAB / "tab_cost_by_config.tex", 'w') as f:
    f.write(full_tex2)

print("Cost tables saved.")
print(cost_summary_df)
print()
print(cost_cfg_df)

# %% [markdown]
# ## Summary (Updated)
#
# ### Figures Generated
# 1-12: [Previous figures]
# 13. **fig13** — Cost Overview (6 panels: cost/tokens/duration by model/config)
# 14. **fig14** — Token Analysis (overhead multiplier, heatmap, per-round trajectory, per-role)
# 15. **fig15** — Cost-Performance Tradeoffs (cost vs balance/survival/BWE)
#
# ### Tables Generated
# 1-5: [Previous tables]
# 6. **tab_cost_summary** — Cost & token usage by model
# 7. **tab_cost_by_config** — Cost & coordination overhead by config

# %%
print("=" * 60)
print("ANALYSIS COMPLETE (with cost analysis)")
print("=" * 60)
print(f"\nTotal runs analyzed: {len(all_runs)}")
print(f"Figures saved to: {EXPORT_FIG.resolve()}")
print(f"Tables saved to: {EXPORT_TAB.resolve()}")
print(f"Data saved to: {DATA_DIR.resolve()}")
