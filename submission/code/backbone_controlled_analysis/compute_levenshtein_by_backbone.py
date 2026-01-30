#!/usr/bin/env python3
"""
Compute Levenshtein edit distance between agent and developer patches,
with analysis controlled by backbone LLM.

This script computes edit distances separately for:
- GPT-4o backbone patches
- Claude 3.5 Sonnet backbone patches

Results are grouped by difficulty level for comparison.
"""

import sys
import os
import json
import yaml
import statistics
import matplotlib.pyplot as plt
from collections import defaultdict
from multiprocessing import Pool, cpu_count

try:
    from rapidfuzz.distance import Levenshtein
    USE_RAPIDFUZZ = True
except ImportError:
    print("WARNING: rapidfuzz not found. Install with: pip install rapidfuzz")
    print("Falling back to slower pure Python implementation.")
    USE_RAPIDFUZZ = False


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein distance between two strings."""
    if USE_RAPIDFUZZ:
        return Levenshtein.distance(a, b)
    else:
        if a == b:
            return 0
        if len(a) < len(b):
            a, b = b, a
        previous_row = range(len(b) + 1)
        for i, ca in enumerate(a):
            current_row = [i + 1]
            for j, cb in enumerate(b):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (ca != cb)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]


def compute_distance_pair(args):
    """Helper function for parallel processing."""
    agent_patch, gt_patch = args
    return levenshtein_distance(agent_patch, gt_patch)


def collect_resolved_records_by_backbone(data: dict, backbone: str) -> dict:
    """
    Collect resolved records, grouping by both agent and difficulty.

    Returns:
        Dict: {difficulty -> {agent -> [(agent_patch, gt_patch), ...]}}
    """
    records = defaultdict(lambda: defaultdict(list))

    for difficulty, instances in data.items():
        if not isinstance(instances, dict):
            continue
        for instance_id, agents in instances.items():
            if not isinstance(agents, dict):
                continue
            for agent_name, record in agents.items():
                if not isinstance(record, dict):
                    continue
                if record.get("resolved") is not True:
                    continue

                agent_patch = record.get("agent_patch", "")
                gt_patch = record.get("ground_truth_patch", "")

                if not agent_patch or not gt_patch:
                    continue

                records[difficulty][agent_name].append((agent_patch, gt_patch))

    return records


def compute_distances(records: dict, use_parallel: bool = True) -> dict:
    """
    Compute Levenshtein distances for all records.

    Returns:
        Dict: {difficulty -> {agent -> [distances]}}
    """
    distances = defaultdict(lambda: defaultdict(list))

    for difficulty, agent_records in records.items():
        for agent_name, pairs in agent_records.items():
            if not pairs:
                continue

            if use_parallel and len(pairs) > 10:
                num_processes = max(1, int(cpu_count() * 0.75))
                with Pool(processes=num_processes) as pool:
                    dists = pool.map(compute_distance_pair, pairs)
                distances[difficulty][agent_name] = dists
            else:
                dists = [levenshtein_distance(a, g) for a, g in pairs]
                distances[difficulty][agent_name] = dists

    return distances


def summarize_distances(distances: dict) -> dict:
    """Compute summary statistics for distances."""
    summaries = {}

    for difficulty, agent_dists in distances.items():
        summaries[difficulty] = {}
        for agent, dists in agent_dists.items():
            if not dists:
                continue
            summaries[difficulty][agent] = {
                "count": len(dists),
                "mean": statistics.mean(dists),
                "median": statistics.median(dists),
                "stdev": statistics.stdev(dists) if len(dists) > 1 else 0.0,
                "min": min(dists),
                "max": max(dists),
                "q1": statistics.quantiles(dists, n=4)[0] if len(dists) >= 4 else min(dists),
                "q3": statistics.quantiles(dists, n=4)[2] if len(dists) >= 4 else max(dists),
            }

    return summaries


def plot_comparison(gpt4o_distances: dict, claude35_distances: dict, output_path: str):
    """
    Plot comparison of Levenshtein distances between backbones.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Flatten all distances for each backbone
    gpt4o_all = []
    claude35_all = []

    for diff, agent_dists in gpt4o_distances.items():
        for agent, dists in agent_dists.items():
            gpt4o_all.extend(dists)

    for diff, agent_dists in claude35_distances.items():
        for agent, dists in agent_dists.items():
            claude35_all.extend(dists)

    # Left plot: Overall comparison
    ax1 = axes[0]
    data_to_plot = []
    labels = []

    if gpt4o_all:
        data_to_plot.append(gpt4o_all)
        labels.append(f"GPT-4o\n(n={len(gpt4o_all)})")
    if claude35_all:
        data_to_plot.append(claude35_all)
        labels.append(f"Claude 3.5\n(n={len(claude35_all)})")

    if data_to_plot:
        bp = ax1.boxplot(data_to_plot, labels=labels, patch_artist=True)
        colors = ['#4CAF50', '#2196F3']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

    ax1.set_ylabel("Levenshtein Edit Distance (characters)")
    ax1.set_title("Overall Edit Distance by Backbone")
    ax1.grid(True, alpha=0.3)

    # Right plot: By difficulty
    ax2 = axes[1]
    difficulties = ['<15 min fix', '15 min - 1 hour', '1-4 hours', '>4 hours']
    x_pos = range(len(difficulties))
    width = 0.35

    gpt4o_medians = []
    claude35_medians = []

    for diff in difficulties:
        gpt4o_dists = []
        claude35_dists = []

        if diff in gpt4o_distances:
            for dists in gpt4o_distances[diff].values():
                gpt4o_dists.extend(dists)

        if diff in claude35_distances:
            for dists in claude35_distances[diff].values():
                claude35_dists.extend(dists)

        gpt4o_medians.append(statistics.median(gpt4o_dists) if gpt4o_dists else 0)
        claude35_medians.append(statistics.median(claude35_dists) if claude35_dists else 0)

    bars1 = ax2.bar([x - width/2 for x in x_pos], gpt4o_medians, width,
                    label='GPT-4o', color='#4CAF50', alpha=0.7)
    bars2 = ax2.bar([x + width/2 for x in x_pos], claude35_medians, width,
                    label='Claude 3.5', color='#2196F3', alpha=0.7)

    ax2.set_xlabel("Difficulty")
    ax2.set_ylabel("Median Edit Distance")
    ax2.set_title("Median Edit Distance by Difficulty")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([d.replace(' ', '\n') for d in difficulties], fontsize=9)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[ok] Saved comparison plot to: {output_path}")


def main():
    # Get the directory where this script is located
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    if len(sys.argv) < 2:
        print("Usage: python compute_levenshtein_by_backbone.py <config.yml>")
        sys.exit(1)

    config_path = sys.argv[1]
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Resolve paths relative to the script directory
    gpt4o_path = config.get("gpt4o_data_path")
    if gpt4o_path and not os.path.isabs(gpt4o_path):
        gpt4o_path = os.path.join(SCRIPT_DIR, gpt4o_path)

    claude35_path = config.get("claude35_data_path")
    if claude35_path and not os.path.isabs(claude35_path):
        claude35_path = os.path.join(SCRIPT_DIR, claude35_path)

    output_dir = config.get("output_dir", "data/results")
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(SCRIPT_DIR, output_dir)

    use_parallel = config.get("use_parallel", True)

    os.makedirs(output_dir, exist_ok=True)

    results = {}

    # Process GPT-4o data
    if gpt4o_path and os.path.exists(gpt4o_path):
        print(f"\nProcessing GPT-4o backbone data...")
        with open(gpt4o_path, 'r') as f:
            gpt4o_data = json.load(f)

        gpt4o_records = collect_resolved_records_by_backbone(gpt4o_data, "gpt4o")
        gpt4o_distances = compute_distances(gpt4o_records, use_parallel)
        gpt4o_summaries = summarize_distances(gpt4o_distances)

        results["gpt4o"] = {
            "summaries": gpt4o_summaries,
            "distances": {d: {a: list(dists) for a, dists in ad.items()}
                          for d, ad in gpt4o_distances.items()},
        }

        print(f"  Found {sum(len(dists) for ad in gpt4o_distances.values() for dists in ad.values())} resolved patches")

    # Process Claude 3.5 data
    if claude35_path and os.path.exists(claude35_path):
        print(f"\nProcessing Claude 3.5 Sonnet backbone data...")
        with open(claude35_path, 'r') as f:
            claude35_data = json.load(f)

        claude35_records = collect_resolved_records_by_backbone(claude35_data, "claude35")
        claude35_distances = compute_distances(claude35_records, use_parallel)
        claude35_summaries = summarize_distances(claude35_distances)

        results["claude35"] = {
            "summaries": claude35_summaries,
            "distances": {d: {a: list(dists) for a, dists in ad.items()}
                          for d, ad in claude35_distances.items()},
        }

        print(f"  Found {sum(len(dists) for ad in claude35_distances.values() for dists in ad.values())} resolved patches")

    # Save results
    results_path = os.path.join(output_dir, "levenshtein_results_by_backbone.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[ok] Saved results to: {results_path}")

    # Generate comparison plot
    if "gpt4o" in results and "claude35" in results:
        plot_path = os.path.join(output_dir, "levenshtein_comparison_by_backbone.png")
        plot_comparison(
            {d: {a: dists for a, dists in ad.items()}
             for d, ad in results["gpt4o"]["distances"].items()},
            {d: {a: dists for a, dists in ad.items()}
             for d, ad in results["claude35"]["distances"].items()},
            plot_path,
        )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for backbone, data in results.items():
        print(f"\n{backbone.upper()} Backbone:")
        all_dists = []
        for diff, agents in data["distances"].items():
            for agent, dists in agents.items():
                all_dists.extend(dists)

        if all_dists:
            print(f"  Total resolved patches: {len(all_dists)}")
            print(f"  Mean edit distance: {statistics.mean(all_dists):.1f}")
            print(f"  Median edit distance: {statistics.median(all_dists):.1f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
