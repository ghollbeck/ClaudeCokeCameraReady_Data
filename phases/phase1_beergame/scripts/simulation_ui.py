"""
simulation_ui.py — Rich-based terminal output for the inner MIT Beer Game simulation.

Beautifies per-round output: agent financials, cost summaries, round summaries,
provider initialization, and simulation start/end banners.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.align import Align
from rich import box

console = Console()


# ── Runner Status File (per-round updates) ─────────────────────────────────


def update_round_progress(round_index: int, num_rounds: int, cost: float = 0.0):
    """Update runner_status.json with current round progress.

    Called from the game loop after each round completes.
    Only writes if MITBG_STATUS_FILE env var is set (i.e., launched by runner).
    """
    status_file = os.environ.get("MITBG_STATUS_FILE")
    if not status_file:
        return

    path = Path(status_file)
    if not path.exists():
        return

    try:
        data = json.loads(path.read_text())
        data["current_round"] = round_index + 1
        data["total_rounds"] = num_rounds
        data["round_cost"] = round(cost, 6)
        # Atomic-ish write: write to tmp then rename
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.rename(path)
    except (json.JSONDecodeError, OSError):
        pass  # Don't crash the simulation for a status write failure


# ── Simulation Start / End ──────────────────────────────────────────────────


def print_simulation_start(num_rounds: int, model_name: str = "", provider: str = ""):
    """Print a styled simulation start banner."""
    info = Text()
    info.append("MIT BEER GAME SIMULATION", style="bold yellow")
    if model_name:
        info.append(f"\n{provider.upper()}: ", style="dim")
        info.append(model_name, style="bold cyan")
    info.append(f"\n{num_rounds} rounds", style="bold white")
    console.print(Panel(
        Align.center(info),
        border_style="yellow",
        padding=(1, 2),
    ))


def print_simulation_complete():
    """Print simulation complete banner."""
    console.print(Panel(
        "[bold green]SIMULATION COMPLETE[/]",
        border_style="green",
        padding=(0, 2),
    ))


def print_simulation_summary(
    num_rounds: int,
    total_calls: int,
    total_cost: float,
    results_folder: str,
):
    """Print final simulation summary as a styled panel."""
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Key", style="dim", min_width=16)
    table.add_column("Value", style="bold")

    table.add_row("Rounds", str(num_rounds))
    table.add_row("LLM Calls", str(total_calls))
    table.add_row("Total Cost", f"[green]${total_cost:.2f}[/]")
    table.add_row("Results", results_folder)

    console.print(Panel(
        table,
        title="[bold cyan]Simulation Summary[/]",
        border_style="cyan",
        padding=(0, 1),
    ))


# ── Provider Initialization ────────────────────────────────────────────────


def print_provider_init(provider: str, model_name: str, resolved_model: str = "", extra: str = ""):
    """Print provider initialization as a compact line."""
    icons = {
        "anthropic": "🟣",
        "openai": "🟢",
        "bedrock": "☁️ ",
        "opencode": "🔧",
        "gemini": "🔷",
        "ollama": "🦙",
        "litellm": "🔄",
    }
    icon = icons.get(provider, "🔄")

    if resolved_model and resolved_model != model_name:
        line = f"  {icon} [bold]{provider.upper()}[/]: {model_name} → [cyan]{resolved_model}[/]"
    else:
        line = f"  {icon} [bold]{provider.upper()}[/]: [cyan]{resolved_model or model_name}[/]"

    if extra:
        line += f"  [dim]{extra}[/]"

    console.print(line)


def print_cost_logger_init(run_id: str):
    """Print cost logger initialization."""
    console.print(f"  💰 [dim]Cost logging:[/] {run_id}")


# ── Round Output ────────────────────────────────────────────────────────────


def print_round_header(round_index: int, num_rounds: int, demand: int):
    """Print a compact round header."""
    console.print(
        f"\n  [bold blue]Round {round_index + 1}/{num_rounds}[/]"
        f"  [dim]|[/]  Demand: [bold]{demand}[/]"
    )


def print_agent_financials(agents_data: list[dict]):
    """Print agent financials as a compact Rich table.

    agents_data: list of dicts with keys:
        role_name, revenue, holding_cost, backlog_cost, round_profit, balance
    """
    table = Table(
        box=box.SIMPLE,
        padding=(0, 1),
        show_edge=False,
    )
    table.add_column("Agent", style="bold", min_width=12)
    table.add_column("Revenue", justify="right", style="green")
    table.add_column("Holding", justify="right", style="yellow")
    table.add_column("Backlog", justify="right", style="red")
    table.add_column("Profit", justify="right")
    table.add_column("Balance", justify="right", style="cyan")

    for a in agents_data:
        profit = a["round_profit"]
        profit_style = "green" if profit >= 0 else "red"
        table.add_row(
            a["role_name"],
            f"${a['revenue']:.0f}",
            f"${a['holding_cost']:.0f}",
            f"${a['backlog_cost']:.0f}",
            Text(f"${profit:+.0f}", style=profit_style),
            f"${a['balance']:.0f}",
        )

    console.print(table)


def print_round_summary(agents_data: list[dict]):
    """Print round summary (orders, inventory, backlog) as a compact table.

    agents_data: list of dicts with keys:
        role_name, inventory, backlog, order_placed, total_profit
    """
    table = Table(
        box=box.SIMPLE,
        padding=(0, 1),
        show_edge=False,
    )
    table.add_column("Agent", style="bold", min_width=12)
    table.add_column("Inventory", justify="right", style="green")
    table.add_column("Backlog", justify="right", style="red")
    table.add_column("Ordered", justify="right", style="cyan")
    table.add_column("Total Profit", justify="right")

    for a in agents_data:
        profit = a["total_profit"]
        profit_style = "green" if profit >= 0 else "red"
        table.add_row(
            a["role_name"],
            str(int(a["inventory"])),
            str(int(a["backlog"])),
            str(int(a["order_placed"])),
            Text(f"${profit:.0f}", style=profit_style),
        )

    console.print(table)


def print_orders_shipments(orders_received: list, shipments_received: list, agent_names: list[str]):
    """Print orders received and shipments received as a compact inline summary."""
    parts = []
    for i, name in enumerate(agent_names):
        short = name[:3].upper()
        order = orders_received[i] if i < len(orders_received) else "?"
        ship = shipments_received[i] if i < len(shipments_received) else "?"
        parts.append(f"{short}:[cyan]{order}[/]/{ship}")

    console.print(f"  [dim]Orders/Shipments:[/] {' | '.join(parts)}")


# ── Cost Summaries ──────────────────────────────────────────────────────────


def print_cost_pre_round(
    round_index: int,
    total_cost: float,
    elapsed_time: str,
    input_tokens: int,
    output_tokens: int,
):
    """Print pre-round cost summary as a compact line."""
    total_tokens = input_tokens + output_tokens
    console.print(
        f"  [dim]💰 R{round_index + 1}[/]"
        f"  Cost: [green]${total_cost:.4f}[/]"
        f"  Time: [cyan]{elapsed_time}[/]"
        f"  Tokens: [dim]{input_tokens:,}→{output_tokens:,}[/] = {total_tokens:,}"
    )


def print_cost_post_round(
    round_index: int,
    round_cost: float,
    round_tokens: int,
    total_cost: float,
    total_tokens: int,
    elapsed_time: str,
):
    """Print post-round cost summary as a compact line."""
    console.print(
        f"  [dim]💰 R{round_index + 1} done[/]"
        f"  Round: [yellow]${round_cost:.4f}[/] ({round_tokens:,} tok)"
        f"  Total: [green]${total_cost:.4f}[/] ({total_tokens:,} tok)"
        f"  [cyan]{elapsed_time}[/]"
    )
