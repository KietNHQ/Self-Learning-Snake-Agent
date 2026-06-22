import os
import sys
import pandas as pd
from rich.console import Console
from rich.table import Table

# Setup pathing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.paths import get_absolute_path

def main():
    console = Console()
    csv_path = get_absolute_path("data", "metrics", "history.csv")
    
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        console.print("[red]No metrics log history found at data/metrics/history.csv.[/red]")
        console.print("[yellow]Please run some agent runs first to compile gameplay records.[/yellow]")
        sys.exit(1)

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        console.print(f"[red]Failed to load CSV: {e}[/red]")
        sys.exit(1)

    console.print("\n[bold cyan]=== SLITHER VISION LEARNING AGENT EVALUATION REPORT ===[/bold cyan]\n")
    
    # Check if there is data
    if df.empty:
        console.print("[yellow]Metrics database is empty.[/yellow]")
        sys.exit(0)

    # Group statistics by Agent name
    grouped = df.groupby("agent")
    
    summary_data = []
    
    # Create Rich Table
    table = Table(title="Agent Performance Statistics Comparison")
    table.add_column("Agent Type", style="cyan")
    table.add_column("Episodes", justify="center")
    table.add_column("Avg Steps", justify="right")
    table.add_column("Avg Reward", justify="right")
    table.add_column("Max Reward", justify="right")
    table.add_column("Avg Survival Time", justify="right")
    table.add_column("Max Survival Time", justify="right")
    table.add_column("Mean FPS", justify="right")

    for agent, group in grouped:
        avg_steps = group["steps"].mean()
        avg_reward = group["reward"].mean()
        max_reward = group["reward"].max()
        avg_survival = group["survival_seconds"].mean()
        max_survival = group["survival_seconds"].max()
        avg_fps = group["fps"].mean()
        episodes_played = len(group)

        table.add_row(
            agent.upper(),
            str(episodes_played),
            f"{avg_steps:.1f}",
            f"{avg_reward:.2f}",
            f"{max_reward:.2f}",
            f"{avg_survival:.1f}s",
            f"{max_survival:.1f}s",
            f"{avg_fps:.1f}"
        )
        
        summary_data.append(
            f"Agent: {agent.upper()}\n"
            f"  Episodes Played:   {episodes_played}\n"
            f"  Average Steps:     {avg_steps:.2f}\n"
            f"  Average Reward:    {avg_reward:.2f}\n"
            f"  Max Reward:        {max_reward:.2f}\n"
            f"  Average Survival:  {avg_survival:.2f}s\n"
            f"  Max Survival:      {max_survival:.2f}s\n"
            f"  Average FPS:       {avg_fps:.2f}\n"
            "------------------------------------------\n"
        )

    console.print(table)
    
    # Write TXT report to disk
    report_path = get_absolute_path("data", "metrics", "evaluation_report.txt")
    report_content = "=== COMPARATIVE AGENTS PERFORMANCE SUMMARY ===\n\n"
    report_content += "".join(summary_data)
    
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        console.print(f"\n[green]Evaluation text report written successfully to:[/green] {report_path}\n")
    except Exception as e:
        console.print(f"[red]Failed to write evaluation report: {e}[/red]")

if __name__ == "__main__":
    main()
