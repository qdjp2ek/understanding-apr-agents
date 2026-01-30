#!/usr/bin/env python3
"""
Compute overfitting rate for Agentless agents.

Overfitting detection:
- Look for "Issue resolved" in `3_2_4_run_reproduction_tests` key in .traj files
- 3_2_4 = post-patch reproduction test (verifies fix works after applying patch)
- If this string appears but the issue is NOT resolved in ground truth, it's an overfit

Usage:
    python compute_overfit_agentless.py [--model gpt4o|claude35|all]
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset


AGENTLESS_MODELS = {
    "gpt4o": {
        "name": "Agentless GPT-4o-1120",
        "path": Path("/Users/ic/Desktop/all_traj_data/20250329_Agentless_GPT-4o-1120"),
        "file_ext": ".traj",
        "file_format": "json",
    },
    "claude35": {
        "name": "Agentless Claude-3.5-Sonnet (Oct)",
        "path": Path("/Users/ic/Desktop/all_traj_data/other/20250329_Agentless_Claude-3.5-Sonnet(Oct)"),
        "file_ext": ".traj",
        "file_format": "json",
    },
}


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


def load_resolved_set(model_path: Path) -> set:
    """Load resolved instance IDs from results/results.json."""
    results_file = model_path / "results" / "results.json"
    if not results_file.exists():
        return set()

    with open(results_file) as f:
        data = json.load(f)
    return set(data.get('resolved', []))


def load_attempted_set(model_path: Path) -> set:
    """Load instance IDs that have non-empty patches from all_preds.jsonl.

    An issue is considered "attempted" if the agent generated a non-empty patch for it.
    """
    preds_file = model_path / "all_preds.jsonl"
    if not preds_file.exists():
        return None  # Will fall back to counting .traj files

    attempted = set()
    with open(preds_file) as f:
        for line in f:
            data = json.loads(line.strip())
            instance_id = data.get('instance_id')
            model_patch = data.get('model_patch', '')
            # Count as attempted if patch is non-empty
            if instance_id and model_patch and model_patch.strip():
                attempted.add(instance_id)

    return attempted


def check_issue_reproduced_json(traj_path: Path) -> bool:
    """Check if JSON traj file contains 'Issue reproduced' in 3_2_2_run_reproduction_tests.

    3_2_2_run_reproduction_tests = runs reproducer on ORIGINAL code (before patch)
    'Issue reproduced' means the bug was successfully confirmed to exist.
    """
    try:
        with open(traj_path) as f:
            data = json.load(f)

        key = '3_2_2_run_reproduction_tests'
        if key not in data:
            return False

        value = data[key]
        if isinstance(value, list):
            full_text = ''.join(str(v) for v in value)
        elif isinstance(value, str):
            full_text = value
        else:
            return False

        return 'Issue reproduced' in full_text
    except (json.JSONDecodeError, KeyError):
        return False


def check_fix_verified_json(traj_path: Path) -> bool:
    """Check if JSON traj file contains 'Issue resolved' in 3_2_4_run_reproduction_tests.

    3_2_4_run_reproduction_tests = runs reproducer on PATCHED code (after patch)
    'Issue resolved' means the fix was verified to work.
    """
    try:
        with open(traj_path) as f:
            data = json.load(f)

        key = '3_2_4_run_reproduction_tests'
        if key not in data:
            return False

        value = data[key]
        if isinstance(value, list):
            full_text = ''.join(str(v) for v in value)
        elif isinstance(value, str):
            full_text = value
        else:
            return False

        return 'Issue resolved' in full_text
    except (json.JSONDecodeError, KeyError):
        return False


def analyze_model(model_key: str, model_info: dict, difficulty_map: dict, output_dir: Path):
    """Analyze a single Agentless model."""
    model_name = model_info["name"]
    model_path = model_info["path"]
    file_ext = model_info.get("file_ext", ".traj")
    file_format = model_info.get("file_format", "json")

    print(f"\n{'='*70}")
    print(f"Analyzing {model_name}...")
    print(f"{'='*70}")

    # Check if this model supports overfit analysis
    if file_format == "text":
        print(f"  Note: {model_name} logs don't contain reproduction test execution output.")
        print(f"  Overfit analysis based on reproduction tests is not available for this model.")
        return None

    resolved_set = load_resolved_set(model_path)
    print(f"  Ground truth resolved: {len(resolved_set)}")

    # Load attempted set from all_preds.jsonl (non-empty patches)
    attempted_set = load_attempted_set(model_path)
    if attempted_set:
        print(f"  Attempted (non-empty patches): {len(attempted_set)}")
    else:
        print(f"  Note: all_preds.jsonl not found, will count all .traj files as attempted")

    trajs_dir = model_path / "trajs"
    if not trajs_dir.exists():
        print(f"Error: trajs directory not found at {trajs_dir}")
        return None

    # Collect stats - structure matches SWE-agent format
    stats = {
        'overall': {
            'total': 0,
            'resolved': 0,  # ground truth resolved
            'reproducer_attempted': 0,  # issues with non-empty patches
            'reproducer_attempted_and_resolved': 0,
            'reproducer_attempted_and_unresolved': 0,
            'issue_reproduced': 0,  # agent claims resolved (repro tests passed)
            'issue_reproduced_and_resolved': 0,
            'issue_reproduced_and_unresolved': 0,
            'fix_verified': 0,  # 3_2_4: post-patch test shows "Issue resolved"
            'fix_verified_and_resolved': 0,
            'fix_verified_and_unresolved': 0,
        },
        'by_difficulty': {
            'easy': {'total': 0, 'resolved': 0, 'reproducer_attempted': 0, 'reproducer_attempted_and_resolved': 0, 'reproducer_attempted_and_unresolved': 0, 'issue_reproduced': 0, 'issue_reproduced_and_resolved': 0, 'issue_reproduced_and_unresolved': 0, 'fix_verified': 0, 'fix_verified_and_resolved': 0, 'fix_verified_and_unresolved': 0},
            'moderate': {'total': 0, 'resolved': 0, 'reproducer_attempted': 0, 'reproducer_attempted_and_resolved': 0, 'reproducer_attempted_and_unresolved': 0, 'issue_reproduced': 0, 'issue_reproduced_and_resolved': 0, 'issue_reproduced_and_unresolved': 0, 'fix_verified': 0, 'fix_verified_and_resolved': 0, 'fix_verified_and_unresolved': 0},
            'hard': {'total': 0, 'resolved': 0, 'reproducer_attempted': 0, 'reproducer_attempted_and_resolved': 0, 'reproducer_attempted_and_unresolved': 0, 'issue_reproduced': 0, 'issue_reproduced_and_resolved': 0, 'issue_reproduced_and_unresolved': 0, 'fix_verified': 0, 'fix_verified_and_resolved': 0, 'fix_verified_and_unresolved': 0},
            'very_hard': {'total': 0, 'resolved': 0, 'reproducer_attempted': 0, 'reproducer_attempted_and_resolved': 0, 'reproducer_attempted_and_unresolved': 0, 'issue_reproduced': 0, 'issue_reproduced_and_resolved': 0, 'issue_reproduced_and_unresolved': 0, 'fix_verified': 0, 'fix_verified_and_resolved': 0, 'fix_verified_and_unresolved': 0},
        },
        'overfitting_issues': [],
        'overfitting_issues_by_difficulty': {
            'easy': [],
            'moderate': [],
            'hard': [],
            'very_hard': [],
        }
    }

    for traj_file in sorted(trajs_dir.glob(f"*{file_ext}")):
        instance_id = traj_file.stem
        difficulty = difficulty_map.get(instance_id, 'unknown')

        stats['overall']['total'] += 1

        # Check if this issue was actually attempted (non-empty patch)
        is_attempted = attempted_set is None or instance_id in attempted_set
        if is_attempted:
            stats['overall']['reproducer_attempted'] += 1

        # Check issue_reproduced (3_2_2: pre-patch test confirms bug exists)
        # Check fix_verified (3_2_4: post-patch test confirms fix works)
        issue_reproduced = check_issue_reproduced_json(traj_file) if file_format == "json" else False
        fix_verified = check_fix_verified_json(traj_file) if file_format == "json" else False
        gt_resolved = instance_id in resolved_set

        if gt_resolved:
            stats['overall']['resolved'] += 1
            if is_attempted:
                stats['overall']['reproducer_attempted_and_resolved'] += 1
        elif is_attempted:
            stats['overall']['reproducer_attempted_and_unresolved'] += 1

        if issue_reproduced:
            stats['overall']['issue_reproduced'] += 1
            if gt_resolved:
                stats['overall']['issue_reproduced_and_resolved'] += 1
            else:
                stats['overall']['issue_reproduced_and_unresolved'] += 1

        if fix_verified:
            stats['overall']['fix_verified'] += 1
            if gt_resolved:
                stats['overall']['fix_verified_and_resolved'] += 1
            else:
                stats['overall']['fix_verified_and_unresolved'] += 1
                stats['overfitting_issues'].append(instance_id)
                if difficulty in stats['overfitting_issues_by_difficulty']:
                    stats['overfitting_issues_by_difficulty'][difficulty].append(instance_id)

        if difficulty in stats['by_difficulty']:
            stats['by_difficulty'][difficulty]['total'] += 1
            if gt_resolved:
                stats['by_difficulty'][difficulty]['resolved'] += 1
            if is_attempted:
                stats['by_difficulty'][difficulty]['reproducer_attempted'] += 1
                if gt_resolved:
                    stats['by_difficulty'][difficulty]['reproducer_attempted_and_resolved'] += 1
                else:
                    stats['by_difficulty'][difficulty]['reproducer_attempted_and_unresolved'] += 1
            if issue_reproduced:
                stats['by_difficulty'][difficulty]['issue_reproduced'] += 1
                if gt_resolved:
                    stats['by_difficulty'][difficulty]['issue_reproduced_and_resolved'] += 1
                else:
                    stats['by_difficulty'][difficulty]['issue_reproduced_and_unresolved'] += 1
            if fix_verified:
                stats['by_difficulty'][difficulty]['fix_verified'] += 1
                if gt_resolved:
                    stats['by_difficulty'][difficulty]['fix_verified_and_resolved'] += 1
                else:
                    stats['by_difficulty'][difficulty]['fix_verified_and_unresolved'] += 1

    # Print results
    output_lines = []
    def output(msg=""):
        print(msg)
        output_lines.append(msg)

    overall = stats['overall']
    attempted = overall['reproducer_attempted']
    overfit_count = overall['fix_verified_and_unresolved']

    output("=" * 70)
    output(f"{model_name.upper()} OVERFIT ANALYSIS")
    output("=" * 70)
    output(f"\nMethod: Check for 'Issue resolved' in 3_2_4_run_reproduction_tests (post-patch test)")
    output(f"\nOVERALL (n={overall['total']}, attempted={attempted}):")
    output(f"  Agent claims resolved (repro tests): {overall['fix_verified']}/{attempted} ({100*overall['fix_verified']/attempted:.1f}%)")
    output(f"  Ground truth resolved: {overall['resolved']}/{attempted} ({100*overall['resolved']/attempted:.1f}%)")
    output(f"  OVERFIT RATE: {overfit_count}/{attempted} ({100*overfit_count/attempted:.1f}%)")

    output(f"\nBY DIFFICULTY:")
    for diff in ['easy', 'moderate', 'hard', 'very_hard']:
        d = stats['by_difficulty'][diff]
        if d['reproducer_attempted'] == 0:
            continue
        diff_attempted = d['reproducer_attempted']
        diff_overfit = d['fix_verified_and_unresolved']
        output(f"  {diff.replace('_', ' ').title()} (n={d['total']}, attempted={diff_attempted}):")
        output(f"    Agent claims resolved: {d['fix_verified']}/{diff_attempted} ({100*d['fix_verified']/diff_attempted:.1f}%)")
        output(f"    Ground truth resolved: {d['resolved']}/{diff_attempted} ({100*d['resolved']/diff_attempted:.1f}%)")
        output(f"    OVERFIT RATE: {diff_overfit}/{diff_attempted} ({100*diff_overfit/diff_attempted:.1f}%)")

    if stats['overfitting_issues']:
        output(f"\nOVERFITTING ISSUES ({len(stats['overfitting_issues'])} total):")
        for diff in ['easy', 'moderate', 'hard', 'very_hard']:
            diff_issues = stats['overfitting_issues_by_difficulty'].get(diff, [])
            if diff_issues:
                output(f"  {diff.replace('_', ' ').title()} ({len(diff_issues)}):")
                for issue_id in sorted(diff_issues):
                    output(f"    - {issue_id}")

    output()

    # Save results
    txt_path = output_dir / f"overfit_agentless_{model_key}.txt"
    with open(txt_path, 'w') as f:
        f.write('\n'.join(output_lines))

    json_path = output_dir / f"overfit_agentless_{model_key}.json"
    with open(json_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"Results saved to:")
    print(f"  {txt_path}")
    print(f"  {json_path}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Compute overfitting rate for Agentless agents")
    parser.add_argument("--model", type=str, choices=['gpt4o', 'claude35', 'all'], default='all',
                        help="Which model to analyze")
    args = parser.parse_args()

    print("Loading SWE-bench_Verified difficulty data...")
    difficulty_map = load_difficulty_map()

    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    models_to_analyze = [args.model] if args.model != 'all' else list(AGENTLESS_MODELS.keys())

    for model_key in models_to_analyze:
        if model_key in AGENTLESS_MODELS:
            analyze_model(model_key, AGENTLESS_MODELS[model_key], difficulty_map, output_dir)


if __name__ == "__main__":
    main()
