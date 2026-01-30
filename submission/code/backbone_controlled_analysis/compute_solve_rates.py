#!/usr/bin/env python3
"""
Compute agent solve rates per difficulty level.

For each agent-backbone combination, calculates:
- Number solved / total instances per difficulty
- Solve rate percentage

Outputs both a summary table and detailed JSON.
"""

import os
import json
import argparse
from collections import defaultdict


# Difficulty level display names and order
DIFFICULTY_ORDER = [
    ("<15 min fix", "Easy"),
    ("15 min - 1 hour", "Moderate"),
    ("1-4 hours", "Hard"),
    (">4 hours", "Very Hard"),
]

# Agent display names (shorter versions)
AGENT_DISPLAY_NAMES = {
    "20240612_MASAI_gpt4o": "MASAI (GPT-4o)",
    "20240728_sweagent_gpt4o": "SWE-agent (GPT-4o)",
    "20250329_Agentless_GPT-4o-1120": "Agentless (GPT-4o)",
    "20250329_OpenHands_GPT-4o-1120": "OpenHands (GPT-4o)",
    "20240620_sweagent_claude3.5sonnet": "SWE-agent (Claude 3.5)",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "OpenHands (Claude 3.5)",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022": "AutoCodeRover (Claude 3.5)",
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022": "Agentless (Claude 3.5)",
}


def load_dataset(json_path: str) -> dict:
    """Load evaluation dataset JSON."""
    with open(json_path, 'r') as f:
        return json.load(f)


def compute_solve_rates(data: dict, fixed_totals: dict = None) -> dict:
    """
    Compute solve rates per agent per difficulty.

    Args:
        data: The evaluation dataset
        fixed_totals: Optional dict of {difficulty -> total} to use as denominators.
                      If provided, uses these instead of per-agent counts.

    Returns:
        Dict: {agent -> {difficulty -> {solved, total, rate}}}
    """
    # First pass: count totals per difficulty (all unique instance_ids)
    difficulty_totals = defaultdict(set)  # difficulty -> set of instance_ids

    for difficulty, instances in data.items():
        for instance_id in instances.keys():
            difficulty_totals[difficulty].add(instance_id)

    # Convert to counts
    difficulty_counts = {d: len(ids) for d, ids in difficulty_totals.items()}

    # Get list of all agents
    all_agents = set()
    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            all_agents.update(agents.keys())

    # Second pass: count solved per agent per difficulty
    agent_solved = defaultdict(lambda: defaultdict(int))

    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            for agent_name, agent_data in agents.items():
                if agent_data.get("resolved") is True:
                    agent_solved[agent_name][difficulty] += 1

    # Use fixed totals if provided, otherwise use difficulty_counts
    totals_to_use = fixed_totals if fixed_totals else difficulty_counts

    # Compute rates using fixed denominators
    results = {}
    for agent_name in all_agents:
        results[agent_name] = {}
        for difficulty in difficulty_counts.keys():
            solved = agent_solved[agent_name][difficulty]
            total = totals_to_use.get(difficulty, 0)
            rate = (solved / total * 100) if total > 0 else 0.0
            results[agent_name][difficulty] = {
                "solved": solved,
                "total": total,
                "rate": round(rate, 1),
            }

    return results, difficulty_counts


def print_table(gpt4o_rates: dict, claude35_rates: dict, difficulty_counts: dict):
    """Print a formatted table of solve rates."""

    # Combine all agents
    all_agents = {}
    for agent, rates in gpt4o_rates.items():
        all_agents[agent] = ("GPT-4o", rates)
    for agent, rates in claude35_rates.items():
        all_agents[agent] = ("Claude 3.5", rates)

    # Header
    print("\n" + "=" * 100)
    print("AGENT SOLVE RATES BY DIFFICULTY")
    print("=" * 100)

    # Print difficulty totals
    print("\nInstances per difficulty level:")
    for diff_key, diff_name in DIFFICULTY_ORDER:
        count = difficulty_counts.get(diff_key, 0)
        print(f"  {diff_name} ({diff_key}): {count} instances")

    # Table header
    print("\n" + "-" * 100)
    header = f"{'Agent':<35} | {'Easy':<12} | {'Moderate':<12} | {'Hard':<12} | {'Very Hard':<12} | {'Total':<12}"
    print(header)
    print("-" * 100)

    # Sort agents: GPT-4o first, then Claude 3.5
    sorted_agents = sorted(all_agents.items(), key=lambda x: (0 if x[1][0] == "GPT-4o" else 1, x[0]))

    current_backbone = None
    for agent_name, (backbone, rates) in sorted_agents:
        # Print backbone separator
        if backbone != current_backbone:
            if current_backbone is not None:
                print("-" * 100)
            print(f"\n{backbone} Backbone:")
            current_backbone = backbone

        display_name = AGENT_DISPLAY_NAMES.get(agent_name, agent_name[:30])

        # Get stats for each difficulty
        cols = []
        total_solved = 0
        total_instances = 0

        for diff_key, diff_name in DIFFICULTY_ORDER:
            stats = rates.get(diff_key, {"solved": 0, "total": 0, "rate": 0})
            solved = stats["solved"]
            total = stats["total"]
            rate = stats["rate"]
            cols.append(f"{solved}/{total} ({rate}%)")
            total_solved += solved
            total_instances += total

        total_rate = (total_solved / total_instances * 100) if total_instances > 0 else 0
        cols.append(f"{total_solved}/{total_instances} ({total_rate:.1f}%)")

        row = f"{display_name:<35} | {cols[0]:<12} | {cols[1]:<12} | {cols[2]:<12} | {cols[3]:<12} | {cols[4]:<12}"
        print(row)

    print("-" * 100)


def print_latex_table(gpt4o_rates: dict, claude35_rates: dict):
    """Print a LaTeX formatted table."""

    print("\n" + "=" * 80)
    print("LATEX TABLE")
    print("=" * 80)

    print(r"""
\begin{table*}[htbp]
\centering
\caption{Agent Solve Rates by Difficulty Level}
\label{tab:solve-rates}
\begin{tabular}{l|cccc|c}
\toprule
\textbf{Agent} & \textbf{Easy} & \textbf{Moderate} & \textbf{Hard} & \textbf{Very Hard} & \textbf{Total} \\
 & (<15 min) & (15m-1h) & (1-4h) & (>4h) & \\
\midrule
\multicolumn{6}{l}{\textit{GPT-4o Backbone}} \\
""")

    for agent_name, rates in sorted(gpt4o_rates.items()):
        display_name = AGENT_DISPLAY_NAMES.get(agent_name, agent_name[:25])
        cols = []
        total_solved = 0
        total_instances = 0

        for diff_key, _ in DIFFICULTY_ORDER:
            stats = rates.get(diff_key, {"solved": 0, "total": 0, "rate": 0})
            cols.append(f"{stats['rate']}\\%")
            total_solved += stats["solved"]
            total_instances += stats["total"]

        total_rate = (total_solved / total_instances * 100) if total_instances > 0 else 0
        cols.append(f"{total_rate:.1f}\\%")

        print(f"{display_name} & {' & '.join(cols)} \\\\")

    print(r"\midrule")
    print(r"\multicolumn{6}{l}{\textit{Claude 3.5 Sonnet Backbone}} \\")

    for agent_name, rates in sorted(claude35_rates.items()):
        display_name = AGENT_DISPLAY_NAMES.get(agent_name, agent_name[:25])
        cols = []
        total_solved = 0
        total_instances = 0

        for diff_key, _ in DIFFICULTY_ORDER:
            stats = rates.get(diff_key, {"solved": 0, "total": 0, "rate": 0})
            cols.append(f"{stats['rate']}\\%")
            total_solved += stats["solved"]
            total_instances += stats["total"]

        total_rate = (total_solved / total_instances * 100) if total_instances > 0 else 0
        cols.append(f"{total_rate:.1f}\\%")

        print(f"{display_name} & {' & '.join(cols)} \\\\")

    print(r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Compute agent solve rates per difficulty.")
    parser.add_argument(
        "--gpt4o", "-g",
        type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_gpt4o_backbone.json"),
        help="Path to GPT-4o backbone dataset"
    )
    parser.add_argument(
        "--claude35", "-c",
        type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_claude35_backbone.json"),
        help="Path to Claude 3.5 backbone dataset"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=os.path.join(SCRIPT_DIR, "data", "solve_rates_by_difficulty.txt"),
        help="Output path for txt results"
    )
    parser.add_argument(
        "--latex", "-l",
        action="store_true",
        help="Also print LaTeX table"
    )

    args = parser.parse_args()

    # Load datasets
    gpt4o_data = load_dataset(args.gpt4o)
    claude35_data = load_dataset(args.claude35)

    # Compute rates
    gpt4o_rates, gpt4o_diff_counts = compute_solve_rates(gpt4o_data)
    claude35_rates, claude35_diff_counts = compute_solve_rates(claude35_data)

    # Merge difficulty counts (should be similar)
    difficulty_counts = {**gpt4o_diff_counts, **claude35_diff_counts}

    # Capture output for both printing and saving
    import io
    import sys

    # Capture the table output
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()

    print_table(gpt4o_rates, claude35_rates, difficulty_counts)

    if args.latex:
        print_latex_table(gpt4o_rates, claude35_rates)

    output_text = buffer.getvalue()
    sys.stdout = old_stdout

    # Print to stdout
    print(output_text)

    # Save to txt file
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        f.write(output_text)

    print(f"\n[ok] Saved results to: {args.output}")


if __name__ == "__main__":
    main()
