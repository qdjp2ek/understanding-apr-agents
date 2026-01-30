#!/usr/bin/env python3
"""
Analyze Samples x Temperature Grid Experiment Results

Displays results with issues as rows, split by samples (15 vs 40),
with temperature columns (0.2, 0.6, 1.0) under each sample size.

Usage:
    python analyze_grid_results.py
    python analyze_grid_results.py --results_dir /path/to/results
    python analyze_grid_results.py --issue django__django-16560
"""

import os
import argparse
from pathlib import Path
from collections import defaultdict

def count_nonempty_verified(folder_path, max_samples):
    """Count non-empty verified JSONL files (= successful reproductions)."""
    nonempty = 0
    folder = Path(folder_path)

    if not folder.exists():
        return None

    for i in range(max_samples):
        f = folder / f"output_{i}_processed_reproduction_test_verified.jsonl"
        if f.exists() and f.stat().st_size > 0:
            nonempty += 1

    return nonempty

def get_grid_experiments(issue_dir):
    """Find grid experiment folders and parse their parameters."""
    exps = {}

    for folder in issue_dir.iterdir():
        if not folder.is_dir():
            continue

        name = folder.name
        # Pattern: reproduction_test_samples_temp_<TEMP>_<SAMPLES>_samples_sonnet
        if "reproduction_test_samples_temp_" in name and "_samples_sonnet" in name:
            try:
                # Extract temperature and samples
                parts = name.split("_")
                # Find temp value (after "temp")
                temp_idx = parts.index("temp") + 1
                temp = float(parts[temp_idx])

                # Find samples value (before last "samples")
                # Format: ...temp_X.X_YY_samples_sonnet
                samples = int(parts[temp_idx + 1])

                key = (samples, temp)
                exps[key] = folder
            except (ValueError, IndexError):
                continue

    return exps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", type=str, help="Specific issue to analyze")
    parser.add_argument("--results_dir", type=str, default="results",
                       help="Results directory (default: results)")
    args = parser.parse_args()

    # Determine results directory path
    if os.path.isabs(args.results_dir):
        results_dir = Path(args.results_dir)
    else:
        # Check if running from script directory or repo root
        script_dir = Path(__file__).parent
        results_dir = script_dir / args.results_dir

        # If not found, try from Agentless repo
        if not results_dir.exists():
            agentless_dir = Path("/Users/ic/Desktop/Agentless-repro-tests")
            results_dir = agentless_dir / args.results_dir

    if not results_dir.exists():
        print(f"ERROR: Results directory not found: {results_dir}")
        return

    print(f"Analyzing results from: {results_dir}\n")

    # Configuration
    samples_list = [15, 40]
    temp_list = [0.2, 0.6, 1.0]

    # Collect results
    all_results = []

    for issue_dir in sorted(results_dir.iterdir()):
        if not issue_dir.is_dir() or "__" not in issue_dir.name:
            continue
        if args.issue and args.issue != issue_dir.name:
            continue

        exps = get_grid_experiments(issue_dir)
        if not exps:
            continue

        result = {"issue": issue_dir.name}

        # Get counts for all configurations
        for samples in samples_list:
            for temp in temp_list:
                key = (samples, temp)
                if key in exps:
                    count = count_nonempty_verified(exps[key], samples)
                    if count is not None:
                        result[key] = count

        # Only include if we have at least some data
        if len(result) > 1:
            all_results.append(result)

    if not all_results:
        print("No results found.")
        return

    # Print table header
    print("## Samples x Temperature Grid Results")
    print(f"(Format: successes/total samples)\n")

    # Build header
    header = "| Issue |"
    separator = "|---|"

    for samples in samples_list:
        header += f" s={samples} T=0.2 | s={samples} T=0.6 | s={samples} T=1.0 |"
        separator += "---|---|---|"

    print(header)
    print(separator)

    # Print results for each issue
    totals = {(s, t): 0 for s in samples_list for t in temp_list}
    total_possible = {(s, t): 0 for s in samples_list for t in temp_list}

    for result in all_results:
        row = f"| {result['issue']} |"

        for samples in samples_list:
            for temp in temp_list:
                key = (samples, temp)
                if key in result:
                    count = result[key]
                    totals[key] += count
                    total_possible[key] += samples
                    row += f" {count}/{samples} |"
                else:
                    row += " - |"

        print(row)

    # Print totals row
    print(separator)
    row = "| **TOTAL** |"
    for samples in samples_list:
        for temp in temp_list:
            key = (samples, temp)
            total = totals[key]
            possible = total_possible[key]
            row += f" **{total}/{possible}** |"
    print(row)

    # Print summary statistics
    print("\n## Summary Statistics\n")

    for samples in samples_list:
        print(f"### Samples = {samples}\n")
        for temp in temp_list:
            key = (samples, temp)
            total = totals[key]
            possible = total_possible[key]
            pct = (total / possible * 100) if possible > 0 else 0
            num_issues = possible // samples if samples > 0 else 0
            print(f"- **T={temp}**: {total}/{possible} ({pct:.1f}%) across {num_issues} issues")
        print()

    # Find best configuration
    print("### Best Configuration\n")
    best_key = max(totals.keys(), key=lambda k: totals[k])
    best_samples, best_temp = best_key
    best_total = totals[best_key]
    best_possible = total_possible[best_key]
    best_pct = (best_total / best_possible * 100) if best_possible > 0 else 0

    print(f"**Samples={best_samples}, Temperature={best_temp}**: {best_total}/{best_possible} ({best_pct:.1f}%)")

    # Compare by temperature (averaged across samples)
    print("\n### By Temperature (averaged across samples)\n")
    temp_totals = defaultdict(int)
    temp_possible = defaultdict(int)

    for (samples, temp), count in totals.items():
        temp_totals[temp] += count
        temp_possible[temp] += total_possible[(samples, temp)]

    for temp in sorted(temp_list):
        total = temp_totals[temp]
        possible = temp_possible[temp]
        pct = (total / possible * 100) if possible > 0 else 0
        print(f"- **T={temp}**: {total}/{possible} ({pct:.1f}%)")

    # Compare by samples (averaged across temperatures)
    print("\n### By Samples (averaged across temperatures)\n")
    samples_totals = defaultdict(int)
    samples_possible = defaultdict(int)

    for (samples, temp), count in totals.items():
        samples_totals[samples] += count
        samples_possible[samples] += total_possible[(samples, temp)]

    for samples in sorted(samples_list):
        total = samples_totals[samples]
        possible = samples_possible[samples]
        pct = (total / possible * 100) if possible > 0 else 0
        print(f"- **S={samples}**: {total}/{possible} ({pct:.1f}%)")

if __name__ == "__main__":
    main()
