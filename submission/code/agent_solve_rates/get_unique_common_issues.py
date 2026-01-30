import json
import yaml
import os
import argparse
import pandas as pd
from collections import defaultdict


def analyze_solutions(yml_config_path):
    # Load YAML config
    with open(yml_config_path, "r") as f:
        cfg = yaml.safe_load(f)

    input_path = cfg.get("input_path")
    output_path = cfg.get("output_path")
    parquet_path = cfg.get("ground_truth_parquet")

    if not input_path or not output_path or not parquet_path:
        raise ValueError("YAML config must define 'input_path', 'output_path', and 'ground_truth_parquet'")

    # Load dataset JSON
    with open(input_path, "r") as f:
        data = json.load(f)

    # Load ground truth parquet
    df = pd.read_parquet(parquet_path)
    # assume parquet has "instance_id", "patch", "problem_statement" columns
    ground_truth = df.set_index("instance_id")[["patch", "problem_statement"]].to_dict(orient="index")

    results = {}

    for difficulty, issues in data.items():
        agent_to_issues = defaultdict(set)
        issue_to_agents = defaultdict(set)

        for issue_name, agent_data in issues.items():
            for agent_name, agent_info in agent_data.items():
                if agent_info.get("resolved", False):
                    agent_to_issues[agent_name].add(issue_name)
                    issue_to_agents[issue_name].add(agent_name)

        # helper to enrich an issue with ground truth info
        def enrich(instance_id):
            meta = ground_truth.get(instance_id, {})
            return {
                "id": instance_id,
                "patch": meta.get("patch"),
                "problem_statement": meta.get("problem_statement"),
            }

        # Uniquely solved issues
        unique_solutions = {
            agent: [enrich(issue) for issue in agent_to_issues[agent] if len(issue_to_agents[issue]) == 1]
            for agent in agent_to_issues
        }

        # Fully common issues
        if issue_to_agents:
            all_agents = set(agent_to_issues.keys())
            common_issues = [enrich(issue) for issue, solvers in issue_to_agents.items() if solvers == all_agents]
        else:
            common_issues = []

        results[difficulty] = {
            "unique": {
                agent: {
                    "count": len(issues),
                    "issues": issues  # <-- now these are dicts with id/patch/problem_statement
                }
                for agent, issues in unique_solutions.items()
            },
            "common": {
                "count": len(common_issues),
                "issues": common_issues
            }
        }

    # Save results to output_path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as out_f:
        json.dump(results, out_f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze agent resolutions with ground truth enrichment.")
    parser.add_argument("config", help="Path to the YAML config file")
    args = parser.parse_args()

    results = analyze_solutions(args.config)
    print(f"Results written with patch + problem_statement enrichment")
