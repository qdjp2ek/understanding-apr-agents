#!/usr/bin/env python3
"""
Use Claude to analyze uniquely solved issues and find semantic patterns.

For each agent's uniquely solved issues, sends problem statements to Claude
to identify what types of problems that agent excels at.
"""

import os
import json
import argparse
from collections import defaultdict
import pandas as pd
from anthropic import Anthropic


# Difficulty level mapping
DIFFICULTY_MAP = {
    "<15 min fix": "Easy",
    "15 min - 1 hour": "Moderate",
    "1-4 hours": "Hard",
    ">4 hours": "Very_Hard",
}

# Agent display names
AGENT_SHORT_NAMES = {
    "20240612_MASAI_gpt4o": "MASAI",
    "20240728_sweagent_gpt4o": "SWE-agent",
    "20250329_Agentless_GPT-4o-1120": "Agentless",
    "20250329_OpenHands_GPT-4o-1120": "OpenHands",
    "20240620_sweagent_claude3.5sonnet": "SWE-agent",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "OpenHands",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022": "AutoCodeRover",
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022": "Agentless",
}


def load_dataset(json_path: str) -> dict:
    with open(json_path, 'r') as f:
        return json.load(f)


def load_swebench_data(parquet_path: str) -> dict:
    """Load SWE-bench data to get issue descriptions."""
    df = pd.read_parquet(parquet_path, engine="pyarrow")

    instance_data = {}
    for _, row in df.iterrows():
        instance_id = row["instance_id"]
        instance_data[instance_id] = {
            "problem_statement": row.get("problem_statement", ""),
            "repo": row.get("repo", ""),
        }
    return instance_data


def get_solved_instances(data: dict) -> dict:
    """Get solved instances per agent per difficulty."""
    solved = defaultdict(lambda: defaultdict(set))
    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            for agent_name, agent_data in agents.items():
                if agent_data.get("resolved") is True:
                    solved[difficulty][agent_name].add(instance_id)
    return solved


def find_unique_solutions(sets_dict: dict) -> dict:
    """Find issues solved ONLY by each agent."""
    unique = {}
    all_agents = list(sets_dict.keys())

    for agent in all_agents:
        agent_solved = sets_dict[agent]
        others_solved = set()
        for other_agent in all_agents:
            if other_agent != agent:
                others_solved.update(sets_dict[other_agent])
        unique[agent] = agent_solved - others_solved

    return unique


def analyze_with_llm(client: Anthropic, agent_name: str, issues: list, instance_data: dict, backbone: str, difficulty: str) -> str:
    """Use Claude to analyze what these issues have in common."""

    if len(issues) == 0:
        return "No uniquely solved issues."

    # Build context with issue descriptions
    issues_text = []
    for instance_id in sorted(issues)[:20]:  # Limit to 20 to avoid token limits
        data = instance_data.get(instance_id, {})
        repo = data.get("repo", "unknown")
        problem = data.get("problem_statement", "No description")
        # Truncate long descriptions
        if len(problem) > 1500:
            problem = problem[:1500] + "..."
        issues_text.append(f"### {instance_id} (repo: {repo})\n{problem}\n")

    issues_combined = "\n---\n".join(issues_text)

    prompt = f"""You are analyzing software bug reports from the SWE-bench benchmark. These are {len(issues)} issues that were uniquely solved by the "{agent_name}" automated program repair agent (using {backbone} backbone) at the {difficulty} difficulty level. "Uniquely solved" means NO OTHER agent in the same comparison group could solve these issues.

Here are the issue descriptions:

{issues_combined}

Based on these issues, provide a concise analysis (2-3 paragraphs):

1. **Common Patterns**: What types of bugs or issues does this agent uniquely excel at? Look for patterns in:
   - Bug categories (e.g., edge cases, type errors, API misuse, configuration issues)
   - Required skills (e.g., understanding specific frameworks, debugging skills, code comprehension)
   - Problem complexity characteristics

2. **Hypothesis**: Why might this particular agent be better at these issues than others? Consider the agent's architecture/approach if relevant.

3. **Summary**: In one sentence, characterize what makes this agent's unique strengths.

Be specific and reference actual issues when making claims."""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.content[0].text


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="LLM analysis of uniquely solved issues.")
    parser.add_argument("--gpt4o", "-g", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_gpt4o_backbone.json"))
    parser.add_argument("--claude35", "-c", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_claude35_backbone.json"))
    parser.add_argument("--parquet", "-p", type=str,
        default="/Users/ic/Desktop/understanding-apr-agents/submission/data/swe-bench-verified.parquet")
    parser.add_argument("--output", "-o", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "unique_solutions_llm_analysis.txt"))
    parser.add_argument("--min-unique", type=int, default=3,
        help="Minimum number of unique issues to trigger LLM analysis")

    args = parser.parse_args()

    # Initialize Anthropic client
    client = Anthropic()

    print("Loading datasets...")
    gpt4o_data = load_dataset(args.gpt4o)
    claude35_data = load_dataset(args.claude35)
    instance_data = load_swebench_data(args.parquet)

    gpt4o_solved = get_solved_instances(gpt4o_data)
    claude35_solved = get_solved_instances(claude35_data)

    output_lines = []
    output_lines.append("=" * 100)
    output_lines.append("LLM ANALYSIS OF UNIQUELY SOLVED ISSUES")
    output_lines.append("=" * 100)
    output_lines.append("")
    output_lines.append("Using Claude claude-sonnet-4-20250514 to analyze patterns in issues that each agent uniquely solves.")
    output_lines.append(f"Minimum unique issues for analysis: {args.min_unique}")
    output_lines.append("")

    # Analyze each backbone
    for backbone_name, solved_data, raw_data in [
        ("GPT-4o", gpt4o_solved, gpt4o_data),
        ("Claude 3.5 Sonnet", claude35_solved, claude35_data)
    ]:
        output_lines.append("=" * 100)
        output_lines.append(f"{backbone_name} BACKBONE")
        output_lines.append("=" * 100)

        for diff_key, diff_name in DIFFICULTY_MAP.items():
            if diff_key not in solved_data:
                continue

            agents_solved = solved_data[diff_key]
            short_names = {AGENT_SHORT_NAMES.get(a, a): s for a, s in agents_solved.items()}
            short_names = {k: v for k, v in short_names.items() if len(v) > 0}

            if len(short_names) < 2:
                continue

            output_lines.append("")
            output_lines.append("-" * 80)
            output_lines.append(f"{diff_name} Tier ({diff_key})")
            output_lines.append("-" * 80)

            unique_solutions = find_unique_solutions(short_names)

            for agent, unique_issues in sorted(unique_solutions.items(), key=lambda x: -len(x[1])):
                output_lines.append("")
                output_lines.append(f"### {agent}: {len(unique_issues)} uniquely solved")

                if len(unique_issues) < args.min_unique:
                    output_lines.append(f"    (Skipping LLM analysis - fewer than {args.min_unique} unique issues)")
                    output_lines.append(f"    Issues: {', '.join(sorted(unique_issues))}")
                    continue

                print(f"  Analyzing {agent} ({backbone_name}, {diff_name})...")

                try:
                    analysis = analyze_with_llm(
                        client, agent, unique_issues, instance_data,
                        backbone_name, diff_name
                    )
                    output_lines.append("")
                    output_lines.append(analysis)
                except Exception as e:
                    output_lines.append(f"    Error during LLM analysis: {e}")

    # Special case: Claude 3.5 + MASAI
    output_lines.append("")
    output_lines.append("=" * 100)
    output_lines.append("SPECIAL CASE: Claude 3.5 Agents + GPT-4o MASAI")
    output_lines.append("=" * 100)

    for diff_key, diff_name in DIFFICULTY_MAP.items():
        if diff_key not in claude35_solved or diff_key not in gpt4o_solved:
            continue

        claude_agents = claude35_solved[diff_key]

        masai_solved_set = None
        for agent_name, solved_set in gpt4o_solved[diff_key].items():
            if "MASAI" in agent_name:
                masai_solved_set = solved_set
                break

        if masai_solved_set is None:
            continue

        combined = {AGENT_SHORT_NAMES.get(a, a): s for a, s in claude_agents.items()}
        combined["MASAI (GPT-4o)"] = masai_solved_set
        combined = {k: v for k, v in combined.items() if len(v) > 0}

        if len(combined) < 2:
            continue

        output_lines.append("")
        output_lines.append("-" * 80)
        output_lines.append(f"{diff_name} Tier ({diff_key})")
        output_lines.append("-" * 80)

        unique_solutions = find_unique_solutions(combined)

        for agent, unique_issues in sorted(unique_solutions.items(), key=lambda x: -len(x[1])):
            output_lines.append("")
            output_lines.append(f"### {agent}: {len(unique_issues)} uniquely solved")

            if len(unique_issues) < args.min_unique:
                output_lines.append(f"    (Skipping LLM analysis - fewer than {args.min_unique} unique issues)")
                if unique_issues:
                    output_lines.append(f"    Issues: {', '.join(sorted(unique_issues))}")
                continue

            print(f"  Analyzing {agent} (Combined, {diff_name})...")

            try:
                analysis = analyze_with_llm(
                    client, agent, unique_issues, instance_data,
                    "Combined (Claude 3.5 + MASAI)", diff_name
                )
                output_lines.append("")
                output_lines.append(analysis)
            except Exception as e:
                output_lines.append(f"    Error during LLM analysis: {e}")

    # Write output
    output_text = "\n".join(output_lines)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        f.write(output_text)

    print(f"\n[ok] Saved to: {args.output}")
    print("\nPreview of analysis:")
    print(output_text[:3000])


if __name__ == "__main__":
    main()
