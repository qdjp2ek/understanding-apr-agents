#!/usr/bin/env python3
"""
Compute overfitting rate for SWE-bench agents.

Overfitting = agent's patch passes their own reproducer/tests but fails ground-truth tests.

This script combines:
1. Resolution results (from results/results.json in each model dir)
2. Reproducer analysis (whether agent attempted/succeeded at reproduction)
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset


# Map our model directory names to trajectory data paths and short names
MODEL_CONFIGS = {
    "20240620_sweagent_claude3.5sonnet": {
        "path": "/Users/ic/Desktop/all_traj_data/20240620_sweagent_claude3.5sonnet",
        "short_name": "claude35",
    },
    "20240728_sweagent_gpt4o": {
        "path": "/Users/ic/Desktop/all_traj_data/20240728_sweagent_gpt4o",
        "short_name": "gpt4o",
    },
}

MODEL_PATHS = {k: v["path"] for k, v in MODEL_CONFIGS.items()}


def load_difficulty_map():
    """Load SWE-bench_Verified dataset and create instance_id -> difficulty mapping."""
    dataset = load_dataset('princeton-nlp/SWE-bench_Verified', split='test')
    difficulty_map = {}
    for item in dataset:
        diff = item['difficulty']
        if diff == '<15 min fix':
            difficulty_map[item['instance_id']] = 'easy'
        elif diff == '15 min - 1 hour':
            difficulty_map[item['instance_id']] = 'moderate'
        elif diff == '1-4 hours':
            difficulty_map[item['instance_id']] = 'hard'
        else:
            difficulty_map[item['instance_id']] = 'very_hard'
    return difficulty_map


def load_resolution_results(model_path: Path) -> dict:
    """Load resolution results from results/results.json.

    Note: results.json typically only has 'resolved' list.
    We compute 'unresolved' from all trajectories minus resolved.
    """
    results_file = model_path / "results" / "results.json"
    if not results_file.exists():
        return None

    with open(results_file) as f:
        data = json.load(f)

    resolved = set(data.get('resolved', []))
    no_generation = set(data.get('no_generation', []))
    no_logs = set(data.get('no_logs', []))

    # Get all trajectory IDs from trajs directory
    trajs_dir = model_path / "trajs"
    all_tasks = set()
    if trajs_dir.exists():
        for f in trajs_dir.glob("*.traj"):
            all_tasks.add(f.stem)

    # Unresolved = all tasks - resolved - no_generation - no_logs
    unresolved = all_tasks - resolved - no_generation - no_logs

    return {
        'resolved': resolved,
        'unresolved': unresolved,
        'no_generation': no_generation,
        'no_logs': no_logs
    }


def load_reproducer_results(reproducer_dir: Path, model_name: str) -> dict:
    """Load reproducer analysis results."""
    model_dir = reproducer_dir / model_name
    if not model_dir.exists():
        return {}

    results = {}
    for f in model_dir.glob("*.json"):
        with open(f) as fp:
            data = json.load(fp)
            results[data['traj_id']] = data
    return results


def compute_stats(results: list, difficulty_map: dict) -> dict:
    """Compute statistics for a list of combined results."""

    stats = {
        'overall': defaultdict(int),
        'by_difficulty': {
            'easy': defaultdict(int),
            'moderate': defaultdict(int),
            'hard': defaultdict(int),
            'very_hard': defaultdict(int)
        },
        'overfitting_issues': [],  # List of issue IDs that overfit
        'overfitting_issues_by_difficulty': {
            'easy': [],
            'moderate': [],
            'hard': [],
            'very_hard': []
        }
    }

    for r in results:
        traj_id = r['traj_id']
        diff = difficulty_map.get(traj_id, 'unknown')

        # Update overall stats
        stats['overall']['total'] += 1
        if r['resolved']:
            stats['overall']['resolved'] += 1

        if r.get('reproducer_attempted'):
            stats['overall']['reproducer_attempted'] += 1
            if r['resolved']:
                stats['overall']['reproducer_attempted_and_resolved'] += 1
            else:
                stats['overall']['reproducer_attempted_and_unresolved'] += 1

        if r.get('issue_reproduced'):
            stats['overall']['issue_reproduced'] += 1
            if r['resolved']:
                stats['overall']['issue_reproduced_and_resolved'] += 1
            else:
                stats['overall']['issue_reproduced_and_unresolved'] += 1

        if r.get('fix_verified'):
            stats['overall']['fix_verified'] += 1
            if r['resolved']:
                stats['overall']['fix_verified_and_resolved'] += 1
            else:
                stats['overall']['fix_verified_and_unresolved'] += 1
                # TRUE OVERFITTING: agent reproduced issue AND verified fix, but ground-truth failed
                if r.get('issue_reproduced'):
                    stats['overfitting_issues'].append(traj_id)

        # Update difficulty stats
        if diff in stats['by_difficulty']:
            stats['by_difficulty'][diff]['total'] += 1
            if r['resolved']:
                stats['by_difficulty'][diff]['resolved'] += 1

            if r.get('reproducer_attempted'):
                stats['by_difficulty'][diff]['reproducer_attempted'] += 1
                if r['resolved']:
                    stats['by_difficulty'][diff]['reproducer_attempted_and_resolved'] += 1
                else:
                    stats['by_difficulty'][diff]['reproducer_attempted_and_unresolved'] += 1

            if r.get('issue_reproduced'):
                stats['by_difficulty'][diff]['issue_reproduced'] += 1
                if r['resolved']:
                    stats['by_difficulty'][diff]['issue_reproduced_and_resolved'] += 1
                else:
                    stats['by_difficulty'][diff]['issue_reproduced_and_unresolved'] += 1

            if r.get('fix_verified'):
                stats['by_difficulty'][diff]['fix_verified'] += 1
                if r['resolved']:
                    stats['by_difficulty'][diff]['fix_verified_and_resolved'] += 1
                else:
                    stats['by_difficulty'][diff]['fix_verified_and_unresolved'] += 1
                    # TRUE OVERFITTING: requires both issue_reproduced AND fix_verified
                    if r.get('issue_reproduced'):
                        stats['overfitting_issues_by_difficulty'][diff].append(traj_id)

    return stats


def print_stats(stats: dict, model_name: str, file=None):
    """Print statistics in a readable format."""
    def output(msg=""):
        print(msg)
        if file:
            file.write(msg + "\n")

    output("=" * 70)
    output(f"MODEL: {model_name}")
    output("=" * 70)

    overall = stats['overall']
    total = overall['total']

    if total == 0:
        output("No data available\n")
        return

    resolved = overall['resolved']
    repro_attempted = overall['reproducer_attempted']
    repro_attempted_resolved = overall['reproducer_attempted_and_resolved']
    repro_attempted_unresolved = overall['reproducer_attempted_and_unresolved']
    issue_reproduced = overall['issue_reproduced']
    issue_reproduced_resolved = overall['issue_reproduced_and_resolved']
    issue_reproduced_unresolved = overall['issue_reproduced_and_unresolved']

    fix_verified = overall['fix_verified']
    fix_verified_resolved = overall['fix_verified_and_resolved']
    fix_verified_unresolved = overall['fix_verified_and_unresolved']

    # Overfit = issue_reproduced AND fix_verified AND NOT resolved
    overfit_count = len(stats.get('overfitting_issues', []))

    output(f"\nOVERALL (n={total}):")
    output(f"  Agent claims resolved (fix verified): {fix_verified}/{total} ({100*fix_verified/total:.1f}%)")
    output(f"  Ground truth resolved: {resolved}/{total} ({100*resolved/total:.1f}%)")
    output(f"  OVERFIT RATE: {overfit_count}/{total} ({100*overfit_count/total:.1f}%)")

    output(f"\n  Additional stats:")
    output(f"    Reproducer attempted: {repro_attempted}/{total} ({100*repro_attempted/total:.1f}%)")
    output(f"    Issue reproduced: {issue_reproduced}/{total} ({100*issue_reproduced/total:.1f}%)")

    output(f"\nBY DIFFICULTY:")
    for diff in ['easy', 'moderate', 'hard', 'very_hard']:
        d = stats['by_difficulty'][diff]
        dt = d['total']
        if dt == 0:
            continue
        dr = d['resolved']
        dv = d['fix_verified']
        # Overfit = issue_reproduced AND fix_verified AND NOT resolved
        diff_overfit = len(stats.get('overfitting_issues_by_difficulty', {}).get(diff, []))

        output(f"  {diff.replace('_', ' ').title()} (n={dt}):")
        output(f"    Agent claims resolved (fix verified): {dv}/{dt} ({100*dv/dt:.1f}%)")
        output(f"    Ground truth resolved: {dr}/{dt} ({100*dr/dt:.1f}%)")
        output(f"    OVERFIT RATE: {diff_overfit}/{dt} ({100*diff_overfit/dt:.1f}%)")

    # Print overfitting issues list
    overfit_issues = stats.get('overfitting_issues', [])
    if overfit_issues:
        output(f"\nOVERFITTING ISSUES ({len(overfit_issues)} total):")
        for diff in ['easy', 'moderate', 'hard', 'very_hard']:
            diff_issues = stats.get('overfitting_issues_by_difficulty', {}).get(diff, [])
            if diff_issues:
                output(f"  {diff.replace('_', ' ').title()} ({len(diff_issues)}):")
                for issue_id in sorted(diff_issues):
                    output(f"    - {issue_id}")

    output()


def main():
    parser = argparse.ArgumentParser(description="Compute overfitting rate for SWE-bench agents")
    parser.add_argument("--reproducer-dir", type=str, default=None,
                        help="Directory containing reproducer analysis results")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for stats")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Specific models to analyze")

    args = parser.parse_args()

    # Default paths
    script_dir = Path(__file__).parent
    if args.reproducer_dir is None:
        args.reproducer_dir = script_dir / "data" / "reproducer_analysis"
    if args.output is None:
        args.output = script_dir / "results" / "overfit_stats.json"

    reproducer_dir = Path(args.reproducer_dir)
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SWE-bench_Verified difficulty data...")
    difficulty_map = load_difficulty_map()

    models_to_analyze = args.models or list(MODEL_PATHS.keys())
    all_stats = {}

    for model_name in models_to_analyze:
        if model_name not in MODEL_PATHS:
            print(f"Warning: Unknown model {model_name}, skipping")
            continue

        model_path = Path(MODEL_PATHS[model_name])

        # Load resolution results
        resolution = load_resolution_results(model_path)
        if resolution is None:
            print(f"Warning: No results.json for {model_name}, skipping")
            continue

        # Load reproducer analysis
        reproducer_results = load_reproducer_results(reproducer_dir, model_name)

        # Combine results
        combined = []
        all_tasks = resolution['resolved'] | resolution['unresolved']

        for traj_id in all_tasks:
            entry = {
                'traj_id': traj_id,
                'resolved': traj_id in resolution['resolved'],
                'reproducer_attempted': None,
                'issue_reproduced': None,
                'fix_verified': None
            }

            if traj_id in reproducer_results:
                repro = reproducer_results[traj_id]
                entry['reproducer_attempted'] = repro.get('issue_reproducer_attempted')
                entry['issue_reproduced'] = repro.get('issue_reproduced')
                entry['fix_verified'] = repro.get('fix_verified_against_reproducer')

            combined.append(entry)

        # Compute stats
        stats = compute_stats(combined, difficulty_map)
        all_stats[model_name] = stats

        # Get short name for output files
        short_name = MODEL_CONFIGS.get(model_name, {}).get("short_name", model_name)

        # Save individual txt file for this model
        model_txt_path = output_dir / f"overfit_sweagent_{short_name}.txt"
        with open(model_txt_path, 'w') as txt_file:
            print_stats(stats, model_name, file=txt_file)
        print(f"  Saved: {model_txt_path}")

        # Save individual json file for this model
        model_json_path = output_dir / f"overfit_sweagent_{short_name}.json"

        # Convert defaultdicts to regular dicts for JSON serialization
        def convert_stats(s):
            if isinstance(s, defaultdict):
                return dict(s)
            elif isinstance(s, dict):
                return {k: convert_stats(v) for k, v in s.items()}
            return s

        with open(model_json_path, 'w') as f:
            json.dump(convert_stats(stats), f, indent=2)
        print(f"  Saved: {model_json_path}")


if __name__ == "__main__":
    main()
