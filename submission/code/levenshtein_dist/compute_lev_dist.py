#!/usr/bin/env python3
import sys
import os
import json
import yaml
import statistics
import matplotlib.pyplot as plt
from collections import defaultdict
from multiprocessing import Pool, cpu_count

# Using rapidfuzz for fast Levenshtein distance
# Install with: pip install rapidfuzz
try:
    from rapidfuzz.distance import Levenshtein
    USE_RAPIDFUZZ = True
except ImportError:
    print("WARNING: rapidfuzz not found. Install with: pip install rapidfuzz")
    print("Falling back to slower pure Python implementation.")
    USE_RAPIDFUZZ = False


# ----------------------------
# Utility: Levenshtein distance
# ----------------------------
def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein distance between two strings."""
    if USE_RAPIDFUZZ:
        return Levenshtein.distance(a, b)
    else:
        # Fallback to pure Python (slower)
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


# ----------------------------
# Collect resolved entries per agent (handles 3-level JSON)
# ----------------------------
def collect_resolved_records(data):
    """
    Collect all (agent_patch, ground_truth_patch) pairs grouped by agent_id.
    Supports structure: time_bucket -> issue_id -> agent_id -> record.
    """
    agent_records = defaultdict(list)

    for time_bucket, issues in data.items():
        if not isinstance(issues, dict):
            continue
        for issue_id, issue_data in issues.items():
            if not isinstance(issue_data, dict):
                continue
            for agent_id, record in issue_data.items():
                if not isinstance(record, dict):
                    continue
                if record.get("resolved") is not True:
                    continue  # only resolved
                agent_patch = record.get("agent_patch")
                gt_patch = record.get("ground_truth_patch")
                if not agent_patch or not gt_patch:
                    continue
                agent_records[agent_id].append((agent_patch, gt_patch))
    return agent_records


# ----------------------------
# Compute metrics per agent (with parallel processing)
# ----------------------------
def compute_agent_metrics(agent_records, use_parallel=True):
    """
    Compute Levenshtein distances for all agent patches.
    Uses parallel processing for faster computation when there are many patches.
    """
    agent_distances = defaultdict(list)
    
    for agent_id, pairs in agent_records.items():
        if not pairs:
            continue
            
        # Use parallel processing if we have many pairs and it's enabled
        if use_parallel and len(pairs) > 10:
            # Use 75% of available cores to avoid overloading
            num_processes = max(1, int(cpu_count() * 0.75))
            with Pool(processes=num_processes) as pool:
                distances = pool.map(compute_distance_pair, pairs)
            agent_distances[agent_id] = distances
        else:
            # For small datasets, overhead of multiprocessing isn't worth it
            distances = []
            for agent_patch, gt_patch in pairs:
                dist = levenshtein_distance(agent_patch, gt_patch)
                distances.append(dist)
            agent_distances[agent_id] = distances
    
    return agent_distances


def summarize_metrics(agent_distances):
    summaries = {}
    for agent, distances in agent_distances.items():
        if not distances:
            continue
        summaries[agent] = {
            "count": len(distances),
            "mean": statistics.mean(distances),
            "median": statistics.median(distances),
            "stdev": statistics.stdev(distances) if len(distances) > 1 else 0.0,
            "min": min(distances),
            "max": max(distances),
        }
    return summaries


# ----------------------------
# Plotting
# ----------------------------
def plot_boxplot(agent_distances, plot_path):
    if not agent_distances:
        print("WARNING: No resolved patches found — nothing to plot.")
        return

    agents = list(agent_distances.keys())
    data = [agent_distances[a] for a in agents]

    plt.figure(figsize=(10, 6))
    plt.boxplot(data, labels=agents, patch_artist=True)
    plt.title("Levenshtein Distance per Agent (Resolved Patches)")
    plt.xlabel("Agent")
    plt.ylabel("Levenshtein Edit Distance")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Box plot saved to: {plot_path}")


# ----------------------------
# Main
# ----------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python compute_patch_metrics.py <config.yml>")
        sys.exit(1)

    config_path = sys.argv[1]
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    input_path = config.get("input_path")
    metrics_output_path = config.get("output_path")
    plot_output_path = config.get("plot_output_path")
    use_parallel = config.get("use_parallel", True)  # Enable by default

    if not input_path or not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        sys.exit(1)

    if not plot_output_path:
        base_dir = os.path.dirname(metrics_output_path)
        plot_output_path = os.path.join(base_dir, "levenshtein_boxplot.png")

    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)

    print(f"Loading data from {input_path}...")
    with open(input_path, "r") as f:
        data = json.load(f)

    # ---- Step 1 ----
    print("Collecting resolved records...")
    agent_records = collect_resolved_records(data)
    total = sum(len(v) for v in agent_records.values())
    print(f"Found {total} resolved entries across {len(agent_records)} agents.")

    # ---- Step 2 ----
    print("Computing Levenshtein distances...")
    if use_parallel and total > 10:
        print(f"Using parallel processing with {max(1, int(cpu_count() * 0.75))} workers")
    agent_distances = compute_agent_metrics(agent_records, use_parallel=use_parallel)
    summaries = summarize_metrics(agent_distances)
    print("Distance computation complete.")

    # ---- Step 3 ----
    print(f"Writing metrics to {metrics_output_path}...")
    with open(metrics_output_path, "w") as out:
        out.write("=== Patch Similarity Metrics (Levenshtein Distance) ===\n\n")
        for agent, stats in summaries.items():
            out.write(f"Agent: {agent}\n")
            out.write(f"  Count: {stats['count']}\n")
            out.write(f"  Mean: {stats['mean']:.2f}\n")
            out.write(f"  Median: {stats['median']:.2f}\n")
            out.write(f"  StdDev: {stats['stdev']:.2f}\n")
            out.write(f"  Min: {stats['min']}\n")
            out.write(f"  Max: {stats['max']}\n")
            out.write(f"  All distances: {agent_distances[agent]}\n\n")

    print(f"Metrics written to: {metrics_output_path}")

    # ---- Step 4 ----
    print("Generating box plot...")
    plot_boxplot(agent_distances, plot_output_path)
    
    print("\nDone!")


if __name__ == "__main__":
    main()