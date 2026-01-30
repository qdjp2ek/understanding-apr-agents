#!/usr/bin/env python3
"""
Compare Default vs Localized: count non-empty verified files out of 30.
Whichever has more non-empty files = more successful reproductions = wins.

Usage:
    python compare_default_vs_loc.py
    python compare_default_vs_loc.py --issue django__django-16560
"""

import os
import argparse
from pathlib import Path
from collections import defaultdict

def count_nonempty_verified(folder_path, max_samples=30):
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

def get_experiments(issue_dir):
    """Find experiment folders."""
    exps = {}
    for folder in issue_dir.iterdir():
        if not folder.is_dir():
            continue
        name = folder.name
        if "default" in name and "temp_0.8_30_samples" in name:
            exps["Default"] = folder
        elif "localized_0-0" in name and "temp_0.8_30_samples" in name:
            exps["Loc_0-0"] = folder
        elif "localized_1-1" in name and "temp_0.8_30_samples" in name:
            exps["Loc_1-1"] = folder
        elif "localized_2-2" in name and "temp_0.8_30_samples" in name:
            exps["Loc_2-2"] = folder
        elif "localized_3-3" in name and "temp_0.8_30_samples" in name:
            exps["Loc_3-3"] = folder
    return exps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", type=str, help="Specific issue")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    all_results = []
    exp_order = ["Default", "Loc_0-0", "Loc_1-1", "Loc_2-2", "Loc_3-3"]

    for issue_dir in sorted(results_dir.iterdir()):
        if not issue_dir.is_dir() or "__" not in issue_dir.name:
            continue
        if args.issue and args.issue != issue_dir.name:
            continue

        exps = get_experiments(issue_dir)
        if not exps:
            continue

        result = {"issue": issue_dir.name}
        for exp_name, exp_path in exps.items():
            count = count_nonempty_verified(exp_path)
            if count is not None:
                result[exp_name] = count

        if len(result) > 1:
            all_results.append(result)

    if not all_results:
        print("No results found.")
        return

    # Get available experiments
    available = set()
    for r in all_results:
        available.update(k for k in r.keys() if k != "issue")
    exp_types = [e for e in exp_order if e in available]

    # Print table
    print("\n## Default vs Localized (non-empty/30 = successful reproductions)\n")
    print("| Issue | " + " | ".join(exp_types) + " | Winner |")
    print("|" + "|".join(["---"] * (len(exp_types) + 2)) + "|")

    totals = {e: 0 for e in exp_types}
    wins = defaultdict(int)

    for r in all_results:
        row = f"| {r['issue']} |"

        best_exps = []
        best_count = -1

        for exp in exp_types:
            if exp in r:
                count = r[exp]
                totals[exp] += count
                row += f" {count}/30 |"
                if count > best_count:
                    best_count = count
                    best_exps = [exp]
                elif count == best_count and count > 0:
                    best_exps.append(exp)
            else:
                row += " - |"

        # Determine winner
        if len(best_exps) > 0 and best_count > 0:
            if len(best_exps) == 1:
                # Single winner
                winner = best_exps[0]
                wins[winner] += 1
                row += f" {winner} |"
            elif "Default" in best_exps:
                # Tie includes Default - mark as Tie
                wins["Tie"] += 1
                row += " Tie |"
            else:
                # Multiple localization approaches tied (all beat Default)
                # Count as win for all tied localization approaches
                winner_str = "/".join(best_exps)
                for exp in best_exps:
                    wins[exp] += 1
                row += f" {winner_str} |"
        else:
            row += " - |"
        print(row)

    # Totals
    print("|" + "|".join(["---"] * (len(exp_types) + 2)) + "|")
    row = "| **TOTAL** |"
    for exp in exp_types:
        row += f" **{totals[exp]}** |"
    row += " |"
    print(row)

    # Summary
    print("\n## Summary\n")
    for exp in exp_types:
        print(f"- **{exp}**: {totals[exp]} total True, {wins[exp]} issue wins")

    if exp_types:
        winner = max(exp_types, key=lambda e: totals[e])
        print(f"\n**Overall Winner: {winner}** ({totals[winner]} total reproductions)")

if __name__ == "__main__":
    main()
