import os
from typing import Dict, List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import math

# ---------------------------------------------
# Use CMU (Computer Modern Unicode) fonts for LaTeX-style plots
# Falls back to DejaVu if CMU is not available
# ---------------------------------------------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif", "Times New Roman", "serif"],
    "font.sans-serif": ["CMU Sans Serif", "Computer Modern Sans Serif", "DejaVu Sans", "Helvetica", "sans-serif"],
    "mathtext.fontset": "cm",  # Use Computer Modern for math
    "axes.unicode_minus": False,  # Use ASCII minus instead of Unicode minus
    "text.usetex": False,  # Don't require LaTeX installation
})


def plot_beer_game_results(rounds_df: pd.DataFrame, results_folder: str, external_demand: Optional[List[int]] = None, run_settings: Optional[Dict] = None):
    """
    Basic plots: inventory over time, backlog over time, cost, etc.
    If external_demand is provided, it will be plotted as well.
    Now supports real-time plotting with overwriting of previous plots.
    """
    os.makedirs(results_folder, exist_ok=True)

    # Handle empty dataframe case
    if rounds_df.empty:
        print("Warning: No data to plot")
        return

    # -------------------------------------------------------------
    # If multiple generations were run, the same round_index values
    # repeat (e.g., 1-20 for each generation). This produces multiple
    # overlapping lines in the plots, which can be mis-interpreted as
    # duplicate agents. To provide a single continuous trajectory per
    # role across the entire simulation, compute a **global round** that
    # uniquely identifies each step regardless of generation.
    # -------------------------------------------------------------

    # Determine number of rounds per generation (assume constant)
    rounds_per_gen = rounds_df["round_index"].max() if len(rounds_df) > 0 else 1
    # Create a global_round column if it doesn't already exist
    rounds_df = rounds_df.copy()
    rounds_df["global_round"] = (rounds_df["generation"] - 1) * rounds_per_gen + rounds_df["round_index"]

    # Define distinct line styles and markers for each role
    role_styles = {
        'Retailer': {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2.5},
        'Wholesaler': {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2.5},
        'Distributor': {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2.5},
        'Factory': {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 3}
    }

    # Inventory by role
    plt.figure(figsize=(10, 6))
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        plt.plot(subset["global_round"], subset["inventory"], label=role, **style)
    plt.title("Inventory Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Units in Inventory")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_folder, "inventory_over_time.png"))
    plt.close()

    # Backlog by role
    plt.figure(figsize=(10, 6))
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        plt.plot(subset["global_round"], subset["backlog"], label=role, **style)
    plt.title("Backlog Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Unmet Demand (Backlog)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_folder, "backlog_over_time.png"))
    plt.close()

    # Accumulated profit by role
    plt.figure(figsize=(10, 6))
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        plt.plot(subset["global_round"], subset["ending_balance"], label=role, **style)
    plt.title("Ending Balance Over Time")
    plt.xlabel("Round")
    plt.ylabel("Bank Account Balance ($)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_folder, "balance_over_time.png"))
    plt.close()

    # Order quantities by role (stand-alone)
    plt.figure(figsize=(10, 6))
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        plt.plot(subset["global_round"], subset["order_placed"], label=role, **style)
    plt.title("Order Quantity Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Units Ordered Upstream")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_folder, "orders_over_time.png"))
    plt.close()

    # Shipments sent downstream by role (stand-alone)
    plt.figure(figsize=(10, 6))
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        if "shipment_sent_downstream" in subset.columns:
            plt.plot(subset["global_round"], subset["shipment_sent_downstream"], label=role, **style)
    plt.title("Shipments Sent Downstream Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Units Shipped Downstream")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_folder, "shipments_over_time.png"))
    plt.close()

    # Calculate profit/loss per round (revenue - costs)
    rounds_df['round_profit'] = rounds_df['revenue'] - (rounds_df['purchase_cost'] + rounds_df['holding_cost'] + rounds_df['backlog_cost'])

    # Combined plot with subplots for Inventory, Backlog, Balance, Profit/Loss, Orders, Shipments Sent, Shipments Received, Orchestrator Advice, and External Demand
    num_subplots = 8 + (1 if external_demand else 0)
    fig, axes = plt.subplots(num_subplots, 1, figsize=(12, 6 * num_subplots))

    title_fontsize = 14  # 10% larger than default (usually 12)
    label_fontsize = 12  # 10% larger than default (usually 10-11)

    # Subplot 1: Inventory
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        axes[0].plot(subset["global_round"], subset["inventory"], label=role, **style)
    axes[0].set_title("Inventory Over Rounds", fontsize=title_fontsize, fontweight='bold')
    axes[0].set_xlabel("Round", fontsize=label_fontsize)
    axes[0].set_ylabel("Units in Inventory", fontsize=label_fontsize)
    axes[0].legend()
    axes[0].grid(True)

    # Subplot 2: Backlog
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        axes[1].plot(subset["global_round"], subset["backlog"], label=role, **style)
    axes[1].set_title("Backlog Over Rounds", fontsize=title_fontsize, fontweight='bold')
    axes[1].set_xlabel("Round", fontsize=label_fontsize)
    axes[1].set_ylabel("Unmet Demand (Backlog)", fontsize=label_fontsize)
    axes[1].legend()
    axes[1].grid(True)

    # Subplot 3: Ending Balance (cumulative)
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        axes[2].plot(subset["global_round"], subset["ending_balance"], label=role, **style)
    axes[2].set_title("Ending Bank Balance Over Time", fontsize=title_fontsize, fontweight='bold')
    axes[2].set_xlabel("Round", fontsize=label_fontsize)
    axes[2].set_ylabel("Balance ($)", fontsize=label_fontsize)
    axes[2].legend()
    axes[2].grid(True)

    # Subplot 4: Profit/Loss per Round (NEW)
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        axes[3].plot(subset["global_round"], subset["round_profit"], label=role, **style)
    axes[3].set_title("Profit/Loss per Round", fontsize=title_fontsize, fontweight='bold')
    axes[3].set_xlabel("Round", fontsize=label_fontsize)
    axes[3].set_ylabel("Profit/Loss ($)", fontsize=label_fontsize)
    axes[3].axhline(y=0, color='black', linestyle='--', alpha=0.3, linewidth=1)  # Zero line
    axes[3].legend()
    axes[3].grid(True)

    # Subplot 5: Orders
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        axes[4].plot(subset["global_round"], subset["order_placed"], label=role, **style)
    axes[4].set_title("Order Quantity Over Rounds", fontsize=title_fontsize, fontweight='bold')
    axes[4].set_xlabel("Round", fontsize=label_fontsize)
    axes[4].set_ylabel("Units Ordered Upstream", fontsize=label_fontsize)
    axes[4].legend()
    axes[4].grid(True)

    # Subplot 6: Shipments Sent Downstream
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        if "shipment_sent_downstream" in subset.columns:
            axes[5].plot(subset["global_round"], subset["shipment_sent_downstream"], label=role, **style)
    axes[5].set_title("Shipments Sent Downstream Over Rounds", fontsize=title_fontsize, fontweight='bold')
    axes[5].set_xlabel("Round", fontsize=label_fontsize)
    axes[5].set_ylabel("Units Shipped Downstream", fontsize=label_fontsize)
    axes[5].legend()
    axes[5].grid(True)

    # Subplot 7: Shipments Received Over Rounds (NEW)
    for role in rounds_df["role_name"].unique():
        subset = rounds_df[rounds_df["role_name"] == role]
        style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2})
        if "shipment_received" in subset.columns:
            axes[6].plot(subset["global_round"], subset["shipment_received"], label=role, **style)
    axes[6].set_title("Shipments Received Over Rounds", fontsize=title_fontsize, fontweight='bold')
    axes[6].set_xlabel("Round", fontsize=label_fontsize)
    axes[6].set_ylabel("Units Received from Upstream", fontsize=label_fontsize)
    axes[6].legend()
    axes[6].grid(True)

    # Subplot 8: Orchestrator Recommended Orders (if present)
    if "orchestrator_order" in rounds_df.columns:
        for role in rounds_df["role_name"].unique():
            subset = rounds_df[rounds_df["role_name"] == role]
            style = role_styles.get(role, {'linestyle': '-', 'marker': 'o', 'markersize': 4, 'alpha': 0.8, 'linewidth': 2}).copy()
            style['alpha'] = 0.6  # Make slightly more transparent
            axes[7].plot(subset["global_round"], subset["orchestrator_order"], label=role, **style)
        axes[7].set_title("Orchestrator Recommended Orders", fontsize=title_fontsize, fontweight='bold')
        axes[7].set_xlabel("Round", fontsize=label_fontsize)
        axes[7].set_ylabel("Units", fontsize=label_fontsize)
        axes[7].legend()
        axes[7].grid(True)

    # Subplot 9: External Demand (if provided)
    if external_demand:
        ext_ax = axes[8] if "orchestrator_order" in rounds_df.columns else axes[7]
        rounds = list(range(len(external_demand)))
        ext_ax.plot(rounds, external_demand, 'ko-', linewidth=2, markersize=6, label="External Demand")
        ext_ax.set_title("External Customer Demand", fontsize=title_fontsize, fontweight='bold')
        ext_ax.set_xlabel("Round", fontsize=label_fontsize)
        ext_ax.set_ylabel("Demand (Units)", fontsize=label_fontsize)
        ext_ax.legend()
        ext_ax.grid(True)
        avg_demand = sum(external_demand) / len(external_demand)
        ext_ax.axhline(y=avg_demand, color='r', linestyle='--', alpha=0.5, label=f"Average: {avg_demand:.1f}")
        ext_ax.legend()

    # Add run settings as title at the top if provided
    if run_settings:
        # Extract explanation from run_settings (if present)
        explanation_text = run_settings.get('explanation', None)
        if not explanation_text:
            explanation_text = "No explanation given"
        
        # Define default values to identify which parameters were explicitly set
        defaults = {
            'num_rounds': 10,
            'temperature': 0.7,
            'sale_price_per_unit': 5.0,
            'purchase_cost_per_unit': 2.5,
            'production_cost_per_unit': 1.5,
            'holding_cost_per_unit': 0.5,
            'backlog_cost_per_unit': 1.5,
            'model_name': 'gpt-3.5-turbo-1106',  # Default model name
            'enable_communication': False,
            'communication_rounds': 2,
            'enable_memory': False,
            'memory_retention_rounds': 5,
            'enable_orchestrator': False,
            'orchestrator_history': 3,
            'orchestrator_override': False,
            'initial_inventory': 100,
            'initial_backlog': 0,
            'initial_balance': 1000.0,
            'longtermplanning_boolean': False,
            'explanation': None,  # Don't display explanation in the settings box
            'agent_type': 'standard',
            'provider': 'litellm'
        }

        # Build parameter display with key info at the top
        param_lines = []

        # Extract timestamp from results_folder path if available
        import re
        timestamp_match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', results_folder)
        timestamp_str = timestamp_match.group(1) if timestamp_match else "Unknown Time"
        
        # Top priority: Model provider and model name
        provider_str = run_settings.get('provider', 'litellm')
        model_name_str = run_settings.get('model_name', 'unknown')
        param_lines.append(f"Provider: {provider_str}")
        param_lines.append(f"Model: {model_name_str}")
        
        # Demand type information
        if 'constant_demand' in run_settings and run_settings['constant_demand'] is not None:
            param_lines.append(f"Demand: Constant ({run_settings['constant_demand']})")
        elif 'standard_varying_demand' in run_settings and run_settings['standard_varying_demand']:
            param_lines.append(f"Demand: Standard Varying")
        elif 'fixed_demand_pattern' in run_settings and run_settings['fixed_demand_pattern']:
            param_lines.append(f"Demand: Fixed Pattern")
        else:
            param_lines.append(f"Demand: Random")
        
        # Agent type (decomposition)
        agent_type_str = run_settings.get('agent_type', 'standard')
        if agent_type_str == 'enhanced_decomposed':
            param_lines.append(f"Agent Type: Enhanced Decomposed (MAKER)")
        elif agent_type_str == 'decomposed':
            param_lines.append(f"Agent Type: Decomposed (4-step)")
        else:
            param_lines.append(f"Agent Type: Standard")
        
        # Add cost information if available
        final_cost = run_settings.get('final_cost_usd', 0.0)
        final_input_tokens = run_settings.get('final_input_tokens', 0)
        final_output_tokens = run_settings.get('final_output_tokens', 0)
        final_total_tokens = final_input_tokens + final_output_tokens
        
        if final_cost > 0 or final_total_tokens > 0:
            param_lines.append("")
            param_lines.append(f"Total Cost: ${final_cost:.6f}")
            param_lines.append(f"Total Tokens: {final_total_tokens:,} ({final_input_tokens:,} in, {final_output_tokens:,} out)")
        
        # Add separator
        param_lines.append("")
        
        # Other important parameters (only if non-default)
        for key, value in run_settings.items():
            if key not in ['run_settings', 'model_name', 'explanation', 'provider', 'constant_demand', 
                          'standard_varying_demand', 'fixed_demand_pattern', 'agent_type',
                          'final_cost_usd', 'final_input_tokens', 'final_output_tokens']:
                # Check if this parameter differs from default
                is_non_default = key in defaults and value != defaults[key]
                # Only show if it was explicitly specified and differs from default
                if is_non_default:
                    param_lines.append(f"{key}={value}")
                elif key not in defaults:
                    # Show parameters that don't have defaults
                    param_lines.append(f"{key}={value}")

        # Join all lines with newlines for single left-aligned column
        settings_text = "\n".join(param_lines)
        
        # Calculate required top margin based on number of lines (settings + explanation)
        num_lines = len(param_lines)
        # Wrap explanation text
        import textwrap
        wrapped_explanation = textwrap.fill(f"[Note] Explanation: {explanation_text}", width=120)
        explanation_lines = wrapped_explanation.count('\n') + 1
        
        # Calculate figure height to determine proper spacing
        fig_height = fig.get_size_inches()[1]
        
        # Each line at fontsize 9 is approximately 12 points = 12/72 inches
        # Convert to figure fraction: line_height_inches / fig_height
        line_height_inches = 12 / 72  # 12 points in inches
        line_height_fraction = line_height_inches / fig_height
        
        # Settings box: title line + settings lines + padding
        settings_box_height = line_height_fraction * (num_lines + 2) + 0.01  # +2 for title and padding
        
        # Explanation box: explanation lines + padding
        explanation_box_height = line_height_fraction * (explanation_lines + 1) + 0.005
        
        # Total top margin needed
        top_margin = settings_box_height + explanation_box_height + 0.01
        
        # Apply tight_layout FIRST, then add annotations
        fig.tight_layout()
        
        # Now adjust the top to make room for title and explanation
        fig.subplots_adjust(top=1-top_margin, hspace=0.4)
        
        # Add settings as title at the very top with timestamp
        title_with_timestamp = f"MIT Beer Game Simulation Results — {timestamp_str}\n{settings_text}"
        fig.suptitle(title_with_timestamp,
                    fontsize=9, y=0.999, ha='left', va='top', x=0.01,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
                    family='monospace')
        
        # Position the explanation text just below the settings box
        # Small gap between settings and explanation
        explanation_y = 0.999 - settings_box_height - 0.002
        fig.text(0.5, explanation_y, wrapped_explanation,
                fontsize=9, ha='center', va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9, edgecolor="orange"))
        
    else:
        # If no settings text, still apply the hspace adjustment
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.4)
    
    combined_plot_path = os.path.join(results_folder, "combined_plots.png")
    plt.savefig(combined_plot_path)
    plt.close(fig)


def calculate_nash_deviation(rounds_df: pd.DataFrame, equilibrium_order: int = 10) -> Dict[str, float]:
    """
    Computes the average absolute deviation of the agent orders from the assumed Nash equilibrium order quantity.
    Returns a dictionary mapping each role to its average absolute deviation.
    """
    deviations: Dict[str, float] = {}
    for role in rounds_df["role_name"].unique():
        role_df = rounds_df[rounds_df["role_name"] == role]
        avg_deviation = (role_df["order_placed"] - equilibrium_order).abs().mean()
        deviations[role] = avg_deviation
    print(f"\nNash Equilibrium Analysis (Assumed equilibrium order = {equilibrium_order}):")
    for role, dev in deviations.items():
        print(f"Role: {role} - Average Absolute Deviation: {dev:.2f}")
    return deviations 