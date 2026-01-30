#!/usr/bin/env python3
"""
Build evaluation dataset from scratch based on specified agent trajectory folders.

This script reads trajectory data directly from agent folders and creates
a JSON file with difficulty breakdown, similar to evaluation_results_taxonomy_agents_raw.json.

Usage:
    python build_evaluation_dataset.py config_build_dataset.yml
"""

import os
import json
import yaml
import argparse
import pandas as pd
from collections import defaultdict


def load_swebench_parquet(parquet_path: str) -> dict:
    """
    Load SWE-bench Verified data to get difficulty and ground truth patches.

    Returns:
        Dict mapping instance_id -> {difficulty, ground_truth_patch}
    """
    df = pd.read_parquet(parquet_path, engine="pyarrow")

    instance_map = {}
    for _, row in df.iterrows():
        instance_id = row["instance_id"]
        instance_map[instance_id] = {
            "difficulty": row.get("difficulty", "unknown"),
            "ground_truth_patch": row.get("patch", ""),
        }

    return instance_map


def load_agent_results(agent_dir: str, agent_name: str) -> list:
    """
    Load results for a single agent from its trajectory folder.

    Reads from (in order of preference):
    - all_preds.jsonl for patches
    - logs/<instance_id>/patch.diff for patches (fallback)
    - results/results.json for resolved list (primary)
    - logs/<instance_id>/report.json for resolved status (fallback)

    Returns:
        List of dicts with instance_id, agent_patch, resolved
    """
    results = []
    logs_dir = os.path.join(agent_dir, "logs")

    # Load resolved list from results/results.json if it exists
    resolved_set = set()
    results_json_path = os.path.join(agent_dir, "results", "results.json")
    if os.path.exists(results_json_path):
        try:
            with open(results_json_path, 'r') as f:
                results_data = json.load(f)
            resolved_list = results_data.get("resolved", [])
            resolved_set = set(resolved_list)
            print(f"  [info] Loaded {len(resolved_set)} resolved IDs from results.json")
        except Exception as e:
            print(f"  [warn] Failed to load results.json: {e}")

    # Try to load from all_preds.jsonl first
    jsonl_path = os.path.join(agent_dir, "all_preds.jsonl")
    predictions = {}

    if os.path.exists(jsonl_path):
        with open(jsonl_path, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    instance_id = entry.get("instance_id")
                    if instance_id:
                        predictions[instance_id] = entry.get("model_patch", "")
                except json.JSONDecodeError:
                    continue

    # If no all_preds.jsonl or it's empty, scan logs folder directly
    if not predictions and os.path.exists(logs_dir):
        print(f"  [info] No all_preds.jsonl, scanning logs folder...")
        for instance_id in os.listdir(logs_dir):
            instance_log_dir = os.path.join(logs_dir, instance_id)
            if os.path.isdir(instance_log_dir):
                predictions[instance_id] = ""  # Will be filled from patch.diff

    # Process all predictions
    for instance_id, agent_patch in predictions.items():
        # Check resolved status - first from results.json set, then from report.json
        if resolved_set:
            resolved = instance_id in resolved_set
        else:
            resolved = None
            # Fallback: Try to get resolved status from report.json
            report_path = os.path.join(logs_dir, instance_id, "report.json")
            if os.path.exists(report_path):
                try:
                    with open(report_path, 'r') as f:
                        report_data = json.load(f)
                    resolved = report_data.get(instance_id, {}).get("resolved", None)
                except Exception:
                    pass

        # Get patch from patch.diff if not already have it
        if not agent_patch:
            patch_path = os.path.join(logs_dir, instance_id, "patch.diff")
            if os.path.exists(patch_path):
                try:
                    with open(patch_path, 'r') as f:
                        agent_patch = f.read()
                except Exception:
                    pass

        results.append({
            "instance_id": instance_id,
            "agent_patch": agent_patch,
            "resolved": resolved,
        })

    return results


def build_dataset(
    agents: list,
    traj_base_dir: str,
    instance_map: dict,
    output_path: str,
):
    """
    Build the evaluation dataset from agent trajectory folders.

    Args:
        agents: List of dicts with 'name' and 'folder' keys
        traj_base_dir: Base directory containing agent folders
        instance_map: Dict mapping instance_id -> {difficulty, ground_truth_patch}
        output_path: Where to save the output JSON
    """
    # Structure: difficulty -> instance_id -> agent_name -> data
    dataset = defaultdict(lambda: defaultdict(dict))

    stats = {
        'total': 0,
        'resolved': 0,
        'by_agent': defaultdict(lambda: {'total': 0, 'resolved': 0}),
        'by_difficulty': defaultdict(lambda: {'total': 0, 'resolved': 0}),
    }

    for agent_info in agents:
        agent_name = agent_info['name']
        agent_folder = agent_info.get('folder', agent_name)
        agent_dir = os.path.join(traj_base_dir, agent_folder)

        if not os.path.exists(agent_dir):
            print(f"[skip] Agent folder not found: {agent_dir}")
            continue

        print(f"Processing {agent_name}...")
        agent_results = load_agent_results(agent_dir, agent_name)

        for result in agent_results:
            instance_id = result["instance_id"]

            # Get metadata from parquet
            meta = instance_map.get(instance_id, {})
            difficulty = meta.get("difficulty", "unknown")
            ground_truth = meta.get("ground_truth_patch", "")

            # Add to dataset
            dataset[difficulty][instance_id][agent_name] = {
                "resolved": result["resolved"],
                "agent_patch": result["agent_patch"],
                "ground_truth_patch": ground_truth,
            }

            # Update stats
            stats['total'] += 1
            stats['by_agent'][agent_name]['total'] += 1
            stats['by_difficulty'][difficulty]['total'] += 1

            if result["resolved"]:
                stats['resolved'] += 1
                stats['by_agent'][agent_name]['resolved'] += 1
                stats['by_difficulty'][difficulty]['resolved'] += 1

        print(f"  Added {stats['by_agent'][agent_name]['total']} entries "
              f"({stats['by_agent'][agent_name]['resolved']} resolved)")

    # Convert to regular dict for JSON
    dataset = {diff: dict(instances) for diff, instances in dataset.items()}

    # Save dataset
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)

    print(f"\n[ok] Saved dataset to: {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total entries: {stats['total']}")
    print(f"Total resolved: {stats['resolved']}")

    print("\nBy Agent:")
    for agent, counts in sorted(stats['by_agent'].items()):
        print(f"  {agent}: {counts['total']} total, {counts['resolved']} resolved")

    print("\nBy Difficulty:")
    for diff, counts in sorted(stats['by_difficulty'].items()):
        print(f"  {diff}: {counts['total']} total, {counts['resolved']} resolved")

    return dataset, stats


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description="Build evaluation dataset from agent trajectory folders."
    )
    parser.add_argument(
        "config",
        type=str,
        nargs='?',
        default=os.path.join(SCRIPT_DIR, "config_build_dataset.yml"),
        help="Path to config YAML file"
    )

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Config not found: {args.config}")
        return 1

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Resolve paths relative to script directory
    parquet_path = config.get("parquet_path")
    if parquet_path and not os.path.isabs(parquet_path):
        parquet_path = os.path.join(SCRIPT_DIR, parquet_path)

    traj_base_dir = config.get("traj_base_dir", "/Users/ic/Desktop/all_traj_data")

    output_path = config.get("output_path", "data/evaluation_results.json")
    if not os.path.isabs(output_path):
        output_path = os.path.join(SCRIPT_DIR, output_path)

    agents = config.get("agents", [])

    if not agents:
        print("No agents specified in config!")
        return 1

    # Load SWE-bench data
    print(f"Loading SWE-bench data from {parquet_path}...")
    if not os.path.exists(parquet_path):
        print(f"Error: Parquet file not found: {parquet_path}")
        return 1

    instance_map = load_swebench_parquet(parquet_path)
    print(f"  Loaded {len(instance_map)} instances")

    # Build dataset
    print(f"\nBuilding dataset with {len(agents)} agents...")
    build_dataset(agents, traj_base_dir, instance_map, output_path)

    return 0


if __name__ == '__main__':
    exit(main())
