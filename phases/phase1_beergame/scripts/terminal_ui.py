"""
terminal_ui.py — Rich-based terminal output for the MIT Beer Game runner.

Replaces raw print() formatting with width-adaptive panels, tables,
and progress indicators that look good at any terminal width.
"""

from __future__ import annotations

import time
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.columns import Columns
from rich.align import Align
from rich import box

console = Console()


# ── Banner & Headers ─────────────────────────────────────────────────────────


def print_banner():
    """Print the main application banner."""
    banner = Text()
    banner.append("MIT BEER GAME", style="bold yellow")
    banner.append("  —  ", style="dim")
    banner.append("Automated Configuration Runner", style="bold white")
    console.print(Panel(
        Align.center(banner),
        border_style="yellow",
        padding=(1, 2),
    ))


def print_execution_plan(
    *,
    models: list[dict],
    configurations: list[dict],
    runs_per_config: int,
    num_rounds: int,
    temperature: float,
    batch_id: str,
    batch_tag: str,
    total_runs: int,
    matrix_rows: list[dict] | None = None,
    use_matrix: bool = False,
):
    """Print the execution plan as a compact rich table."""
    # Plan summary
    plan_table = Table(
        show_header=False, box=None, padding=(0, 1),
        title="Execution Plan", title_style="bold cyan",
    )
    plan_table.add_column("Key", style="dim", min_width=16)
    plan_table.add_column("Value", style="bold")

    if use_matrix:
        plan_table.add_row("Matrix rows", str(len(matrix_rows or [])))
    else:
        plan_table.add_row("Models", str(len(models)))
        plan_table.add_row("Configurations", str(len(configurations)))
    plan_table.add_row("Runs per config", str(runs_per_config))
    plan_table.add_row("Rounds per run", str(num_rounds))
    plan_table.add_row("Temperature", str(temperature))
    plan_table.add_row("Batch ID", batch_id)
    plan_table.add_row("Batch Tag", batch_tag or "(none)")
    plan_table.add_row("Total runs", f"[bold green]{total_runs}[/]")

    console.print(Panel(plan_table, border_style="cyan", padding=(0, 1)))

    # Models table
    if use_matrix:
        mtable = Table(
            title="Matrix Rows", box=box.SIMPLE_HEAVY,
            title_style="bold magenta", show_lines=False,
        )
        mtable.add_column("#", style="dim", width=3)
        mtable.add_column("Name", style="bold")
        mtable.add_column("Provider", style="cyan")
        mtable.add_column("Model", style="green")
        for i, row in enumerate(matrix_rows or [], 1):
            mtable.add_row(str(i), row.get("name", "?"), row.get("provider", "?"), row.get("model", "?"))
        console.print(mtable)
    else:
        mtable = Table(
            title="Models", box=box.SIMPLE_HEAVY,
            title_style="bold magenta", show_lines=False,
        )
        mtable.add_column("#", style="dim", width=3)
        mtable.add_column("Model", style="bold")
        mtable.add_column("Provider", style="cyan")
        mtable.add_column("ID", style="green")
        for i, m in enumerate(models, 1):
            mid = m.get("bedrock_alias") or m.get("openai_model") or m.get("gemini_model") or m.get("provider", "")
            mtable.add_row(str(i), m["name"], m.get("provider", "bedrock"), mid)
        console.print(mtable)

        ctable = Table(
            title="Configurations", box=box.SIMPLE_HEAVY,
            title_style="bold magenta", show_lines=False,
        )
        ctable.add_column("#", style="dim", width=3)
        ctable.add_column("Config", style="bold")
        ctable.add_column("Description", style="white")
        for i, c in enumerate(configurations, 1):
            ctable.add_row(str(i), c["name"], c["description"])
        console.print(ctable)


# ── Run Headers ──────────────────────────────────────────────────────────────


def print_run_header(
    *,
    current_run: int,
    total_runs: int,
    model_name: str,
    config_name: str,
    run_number: int,
    runs_per_config: int,
    description: str,
):
    """Print a compact run header panel."""
    info = Table(show_header=False, box=None, padding=(0, 1))
    info.add_column("Key", style="dim", min_width=14)
    info.add_column("Value")

    info.add_row("Model", f"[bold]{model_name}[/]")
    info.add_row("Configuration", f"[bold cyan]{config_name}[/]")
    info.add_row("Run", f"{run_number}/{runs_per_config}")
    info.add_row("Description", description)

    console.print()
    console.print(Panel(
        info,
        title=f"[bold white]RUN {current_run}/{total_runs}[/]",
        border_style="blue",
        padding=(0, 1),
    ))


def print_command(cmd: list[str]):
    """Print the command being executed."""
    console.print(f"  [dim]$[/] [green]{' '.join(cmd)}[/]")
    console.print()


def print_skip(model_name: str, reason: str):
    """Print a skip notice."""
    console.print(f"  [yellow]SKIP[/] {model_name}: {reason}")


# ── Run Results ──────────────────────────────────────────────────────────────


def print_success(duration: float):
    """Print a success result."""
    mins = duration / 60
    console.print(Panel(
        f"[bold green]SUCCESS[/]  —  {duration:.1f}s ({mins:.1f} min)",
        border_style="green",
        padding=(0, 2),
    ))


def print_failure(duration: float, return_code: int, error_message: str = ""):
    """Print a failure result."""
    lines = [f"[bold red]FAILED[/]  —  {duration:.1f}s  |  exit code {return_code}"]
    if error_message:
        # Truncate long error messages
        if len(error_message) > 200:
            error_message = error_message[:200] + "..."
        lines.append(f"[dim]{error_message}[/]")
    console.print(Panel(
        "\n".join(lines),
        border_style="red",
        padding=(0, 2),
    ))


def print_crash_note(signal_name: str, signal_num: int):
    """Print a process crash note."""
    console.print(f"  [bold red]Process killed by {signal_name} (signal {signal_num})[/]")
    if signal_num == 11:
        console.print("  [dim]SIGSEGV may indicate an OpenCode binary crash or native library fault.[/]")


# ── Progress ─────────────────────────────────────────────────────────────────


def print_progress(
    current_run: int,
    total_runs: int,
    successful: int,
    failed: int,
):
    """Print a compact progress bar with stats."""
    pct = current_run / total_runs if total_runs > 0 else 0
    bar_width = min(console.width - 30, 40)
    filled = int(bar_width * pct)
    bar = "[green]" + "█" * filled + "[/][dim]" + "░" * (bar_width - filled) + "[/]"

    parts = [
        f"  {bar} {current_run}/{total_runs}",
        f"  [green]{successful} ok[/]",
    ]
    if failed > 0:
        parts.append(f"[red]{failed} failed[/]")

    console.print("  ".join(parts))


def print_pause(seconds: float):
    """Print a pause notice."""
    console.print(f"  [dim]Pausing {seconds:.0f}s before next run...[/]")


# ── Credential Checks ────────────────────────────────────────────────────────


def print_credential_failure(missing_providers: list[str], provider_env_hints: dict):
    """Print credential pre-flight check failure."""
    table = Table(
        title="Credential Check Failed",
        title_style="bold red",
        box=box.ROUNDED,
        border_style="red",
    )
    table.add_column("Provider", style="bold")
    table.add_column("Required Env Var(s)", style="yellow")
    for prov in missing_providers:
        hint = provider_env_hints.get(prov, "(unknown)")
        table.add_row(prov, hint)
    console.print(table)


def print_credential_warning(missing_providers: list[str]):
    """Print credential warning (when skip-missing-creds is active)."""
    console.print(f"  [yellow]Missing credentials for: {', '.join(missing_providers)}[/]")


# ── Final Summary ────────────────────────────────────────────────────────────


def print_final_summary(
    *,
    total_runs: int,
    completed: int,
    successful: int,
    failed: int,
    total_duration: float,
    stop_requested: bool = False,
    batch_summary_path: str = "",
):
    """Print the final batch summary as a styled table."""
    hours = total_duration / 3600
    mins = total_duration / 60
    avg_mins = (total_duration / completed / 60) if completed > 0 else 0

    table = Table(
        show_header=False, box=None, padding=(0, 1),
    )
    table.add_column("Metric", style="dim", min_width=16)
    table.add_column("Value", style="bold")

    table.add_row("Total runs", str(total_runs))
    table.add_row("Completed", str(completed))
    table.add_row("Successful", f"[green]{successful}[/]")
    if failed > 0:
        table.add_row("Failed", f"[red]{failed}[/]")
    else:
        table.add_row("Failed", f"[green]0[/]")
    table.add_row("Duration", f"{hours:.2f}h ({mins:.1f} min)")
    if completed > 0:
        table.add_row("Avg per run", f"{avg_mins:.1f} min")

    status = "STOPPED" if stop_requested else ("COMPLETED WITH FAILURES" if failed > 0 else "ALL PASSED")
    status_style = "yellow" if stop_requested else ("red" if failed > 0 else "green")

    console.print()
    console.print(Panel(
        table,
        title=f"[bold {status_style}]{status}[/]",
        border_style=status_style,
        padding=(1, 2),
    ))

    if failed > 0:
        console.print(f"  [yellow]Warning: {failed} runs failed. Check logs for details.[/]")
    if stop_requested:
        console.print("  [yellow]Batch stopped early due to --stop-on-failure.[/]")

    if batch_summary_path:
        console.print(f"\n  [dim]Results:[/]  simulation_results/")
        console.print(f"  [dim]Metadata:[/] {batch_summary_path}")


def print_auto_confirm():
    """Print auto-confirm notice."""
    console.print("  [green]Auto-confirm enabled. Starting batch...[/]\n")


def print_dry_run():
    """Print dry-run notice."""
    console.print("  [yellow]DRY RUN — command not executed.[/]")


def print_batch_readme(path: str):
    """Print batch README generation notice."""
    console.print(f"  [dim]Batch README generated: {path}[/]")


def print_batch_readme_error(batch_id: str, error: str):
    """Print batch README generation error."""
    console.print(f"  [yellow]Failed to generate README for {batch_id}: {error}[/]")
