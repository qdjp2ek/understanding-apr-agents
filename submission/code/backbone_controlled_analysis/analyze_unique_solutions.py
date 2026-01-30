#!/usr/bin/env python3
"""
Analyze uniquely solved issues for each agent in each Venn diagram grouping.

For each agent, finds issues solved ONLY by that agent (not by others in the group),
retrieves issue descriptions, and attempts to identify common patterns.
"""

import os
import json
import argparse
from collections import defaultdict
import pandas as pd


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
            "base_commit": row.get("base_commit", ""),
            "hints_text": row.get("hints_text", ""),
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
    """Find issues solved ONLY by each agent (not by any other)."""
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


def extract_keywords(problem_statement: str) -> list:
    """Extract potential keywords/patterns from problem statement."""
    # Common software terms to look for
    keywords = []

    patterns = [
        "error", "exception", "bug", "fix", "crash", "fail",
        "test", "unittest", "pytest", "assert",
        "import", "module", "package", "dependency",
        "deprecat", "warning", "compat",
        "memory", "performance", "slow", "timeout",
        "unicode", "encoding", "bytes", "string",
        "json", "yaml", "xml", "csv", "parse",
        "http", "request", "response", "api", "url",
        "file", "path", "directory", "permission",
        "database", "sql", "query", "model",
        "async", "await", "thread", "concurrent",
        "type", "annotation", "hint", "mypy",
        "doc", "docstring", "sphinx", "readme",
        "config", "setting", "option", "parameter",
        "cli", "argument", "command",
        "regex", "pattern", "match",
        "date", "time", "datetime", "timezone",
        "list", "dict", "set", "tuple", "array",
        "class", "method", "function", "decorator",
        "inheritance", "override", "abstract",
        "validation", "sanitize", "escape",
        "logging", "debug", "trace",
    ]

    lower_text = problem_statement.lower()
    for pattern in patterns:
        if pattern in lower_text:
            keywords.append(pattern)

    return keywords


def analyze_common_patterns(issues: list, instance_data: dict) -> dict:
    """Analyze what issues have in common."""
    repos = defaultdict(int)
    all_keywords = defaultdict(int)

    for instance_id in issues:
        data = instance_data.get(instance_id, {})

        # Count repos
        repo = data.get("repo", "unknown")
        repos[repo] += 1

        # Extract keywords
        problem = data.get("problem_statement", "")
        keywords = extract_keywords(problem)
        for kw in keywords:
            all_keywords[kw] += 1

    return {
        "repos": dict(repos),
        "keywords": dict(sorted(all_keywords.items(), key=lambda x: -x[1])[:15]),
    }


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Analyze uniquely solved issues.")
    parser.add_argument("--gpt4o", "-g", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_gpt4o_backbone.json"))
    parser.add_argument("--claude35", "-c", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_claude35_backbone.json"))
    parser.add_argument("--parquet", "-p", type=str,
        default="/Users/ic/Desktop/understanding-apr-agents/submission/data/swe-bench-verified.parquet")
    parser.add_argument("--output", "-o", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "unique_solutions_analysis.txt"))

    args = parser.parse_args()

    print("Loading datasets...")
    gpt4o_data = load_dataset(args.gpt4o)
    claude35_data = load_dataset(args.claude35)
    instance_data = load_swebench_data(args.parquet)

    gpt4o_solved = get_solved_instances(gpt4o_data)
    claude35_solved = get_solved_instances(claude35_data)

    output_lines = []
    output_lines.append("=" * 100)
    output_lines.append("UNIQUE SOLUTIONS ANALYSIS")
    output_lines.append("=" * 100)
    output_lines.append("")
    output_lines.append("For each Venn diagram grouping, this shows issues solved ONLY by one agent")
    output_lines.append("(not solved by any other agent in the same grouping).")
    output_lines.append("")

    # Analyze each backbone
    for backbone_name, solved_data, raw_data in [
        ("GPT-4o", gpt4o_solved, gpt4o_data),
        ("Claude 3.5", claude35_solved, claude35_data)
    ]:
        output_lines.append("=" * 100)
        output_lines.append(f"{backbone_name} BACKBONE")
        output_lines.append("=" * 100)

        for diff_key, diff_name in DIFFICULTY_MAP.items():
            if diff_key not in solved_data:
                continue

            agents_solved = solved_data[diff_key]
            short_names = {AGENT_SHORT_NAMES.get(a, a): s for a, s in agents_solved.items()}

            # Filter empty sets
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
                output_lines.append(f"  {agent}: {len(unique_issues)} uniquely solved")

                if len(unique_issues) == 0:
                    output_lines.append("    (none)")
                    continue

                # Analyze patterns
                patterns = analyze_common_patterns(unique_issues, instance_data)

                # Show repos
                if patterns["repos"]:
                    output_lines.append(f"    Repos: {patterns['repos']}")

                # Show top keywords
                if patterns["keywords"]:
                    top_kw = list(patterns["keywords"].items())[:10]
                    kw_str = ", ".join([f"{k}({v})" for k, v in top_kw])
                    output_lines.append(f"    Common keywords: {kw_str}")

                # List individual issues with truncated descriptions
                output_lines.append(f"    Issues:")
                for instance_id in sorted(unique_issues):
                    data = instance_data.get(instance_id, {})
                    problem = data.get("problem_statement", "No description")
                    # Get first line or first 150 chars
                    first_line = problem.split("\n")[0][:150]
                    if len(first_line) < len(problem.split("\n")[0]):
                        first_line += "..."
                    output_lines.append(f"      - {instance_id}")
                    output_lines.append(f"        {first_line}")

    # Special case: Claude 3.5 + MASAI
    output_lines.append("")
    output_lines.append("=" * 100)
    output_lines.append("SPECIAL CASE: Claude 3.5 Agents + GPT-4o MASAI")
    output_lines.append("=" * 100)

    masai_name = "20240612_MASAI_gpt4o"

    for diff_key, diff_name in DIFFICULTY_MAP.items():
        if diff_key not in claude35_solved or diff_key not in gpt4o_solved:
            continue

        claude_agents = claude35_solved[diff_key]

        # Get MASAI
        masai_solved_set = None
        for agent_name, solved_set in gpt4o_solved[diff_key].items():
            if "MASAI" in agent_name:
                masai_solved_set = solved_set
                break

        if masai_solved_set is None:
            continue

        # Combine
        combined = {AGENT_SHORT_NAMES.get(a, a): s for a, s in claude_agents.items()}
        combined["MASAI (GPT-4o)"] = masai_solved_set

        # Filter empty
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
            output_lines.append(f"  {agent}: {len(unique_issues)} uniquely solved")

            if len(unique_issues) == 0:
                output_lines.append("    (none)")
                continue

            patterns = analyze_common_patterns(unique_issues, instance_data)

            if patterns["repos"]:
                output_lines.append(f"    Repos: {patterns['repos']}")

            if patterns["keywords"]:
                top_kw = list(patterns["keywords"].items())[:10]
                kw_str = ", ".join([f"{k}({v})" for k, v in top_kw])
                output_lines.append(f"    Common keywords: {kw_str}")

            output_lines.append(f"    Issues:")
            for instance_id in sorted(unique_issues):
                data = instance_data.get(instance_id, {})
                problem = data.get("problem_statement", "No description")
                first_line = problem.split("\n")[0][:150]
                if len(first_line) < len(problem.split("\n")[0]):
                    first_line += "..."
                output_lines.append(f"      - {instance_id}")
                output_lines.append(f"        {first_line}")

    # Write output
    output_text = "\n".join(output_lines)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        f.write(output_text)

    print(output_text)
    print(f"\n[ok] Saved to: {args.output}")


if __name__ == "__main__":
    main()
