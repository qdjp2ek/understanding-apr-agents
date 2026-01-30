#!/usr/bin/env python3
"""
Compute issue pass rate by number of Fail_to_Pass tests.

Splits issues into two categories:
- <= 1 Fail_to_Pass test
- > 1 Fail_to_Pass tests

And computes resolution rate for each agent/backbone combination.

Usage:
    python compute_pass_rate_by_tests.py
"""

import json
import ast
from pathlib import Path
from datasets import load_dataset


# Model configurations: (name, path, backbone)
MODELS = [
    ("SWE-agent Claude 3.5", "/Users/ic/Desktop/all_traj_data/20240620_sweagent_claude3.5sonnet", "Claude 3.5"),
    ("SWE-agent GPT-4o", "/Users/ic/Desktop/all_traj_data/20240728_sweagent_gpt4o", "GPT-4o"),
    ("Agentless Claude 3.5", "/Users/ic/Desktop/all_traj_data/other/20250329_Agentless_Claude-3.5-Sonnet(Oct)", "Claude 3.5"),
    ("Agentless GPT-4o", "/Users/ic/Desktop/all_traj_data/20250329_Agentless_GPT-4o-1120", "GPT-4o"),
    ("OpenHands Claude 3.5", "/Users/ic/Desktop/all_traj_data/20241029_OpenHands-CodeAct-2.1-sonnet-20241022", "Claude 3.5"),
    ("OpenHands GPT-4o", "/Users/ic/Desktop/all_traj_data/20250329_OpenHands_GPT-4o-1120", "GPT-4o"),
    ("AutoCodeRover Claude 3.5", "/Users/ic/Desktop/all_traj_data/20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022", "Claude 3.5"),
    ("MASAI GPT-4o", "/Users/ic/Desktop/all_traj_data/20240612_MASAI_gpt4o", "GPT-4o"),
]


def load_fail_to_pass_counts():
    """Load SWE-bench_Verified and count Fail_to_Pass tests per instance."""
    dataset = load_dataset('princeton-nlp/SWE-bench_Verified', split='test')

    counts = {}
    for item in dataset:
        instance_id = item['instance_id']
        fail_to_pass = item['FAIL_TO_PASS']

        # Parse the string representation of the list
        try:
            if isinstance(fail_to_pass, str):
                tests = ast.literal_eval(fail_to_pass)
            else:
                tests = fail_to_pass
            count = len(tests) if tests else 0
        except (ValueError, SyntaxError):
            count = 0

        counts[instance_id] = count

    return counts


def load_resolved_set(model_path: Path) -> set:
    """Load resolved instance IDs from results/results.json."""
    results_file = model_path / "results" / "results.json"
    if not results_file.exists():
        return set()

    with open(results_file) as f:
        data = json.load(f)
    return set(data.get('resolved', []))


def load_attempted_set(model_path: Path) -> set:
    """Load all attempted instance IDs (from trajs or all_preds.jsonl)."""
    # Try all_preds.jsonl first (for Agentless)
    preds_file = model_path / "all_preds.jsonl"
    if preds_file.exists():
        attempted = set()
        with open(preds_file) as f:
            for line in f:
                data = json.loads(line.strip())
                instance_id = data.get('instance_id')
                model_patch = data.get('model_patch', '')
                if instance_id and model_patch and model_patch.strip():
                    attempted.add(instance_id)
        return attempted

    # Fall back to trajs directory
    trajs_dir = model_path / "trajs"
    if trajs_dir.exists():
        return set(f.stem for f in trajs_dir.glob("*.traj"))

    return set()


def main():
    print("Loading SWE-bench_Verified Fail_to_Pass counts...")
    fail_to_pass_counts = load_fail_to_pass_counts()

    # Split instances into categories
    single_test = set(iid for iid, count in fail_to_pass_counts.items() if count <= 1)
    multi_test = set(iid for iid, count in fail_to_pass_counts.items() if count > 1)

    print(f"Total instances: {len(fail_to_pass_counts)}")
    print(f"  <= 1 Fail_to_Pass test: {len(single_test)}")
    print(f"  > 1 Fail_to_Pass tests: {len(multi_test)}")
    print()

    # Results storage
    results = {
        'by_model': {},
        'by_backbone': {'Claude 3.5': {'single': {}, 'multi': {}}, 'GPT-4o': {'single': {}, 'multi': {}}}
    }

    print("=" * 90)
    print(f"{'Model':<35} {'<= 1 Test':<25} {'> 1 Tests':<25}")
    print("=" * 90)

    for model_name, model_path, backbone in MODELS:
        model_path = Path(model_path)

        resolved = load_resolved_set(model_path)
        attempted = load_attempted_set(model_path)

        if not attempted:
            print(f"{model_name:<35} No data found")
            continue

        # Filter to attempted instances
        single_attempted = single_test & attempted
        multi_attempted = multi_test & attempted

        single_resolved = single_test & resolved
        multi_resolved = multi_test & resolved

        single_rate = len(single_resolved) / len(single_attempted) * 100 if single_attempted else 0
        multi_rate = len(multi_resolved) / len(multi_attempted) * 100 if multi_attempted else 0

        print(f"{model_name:<35} {len(single_resolved):>3}/{len(single_attempted):<4} ({single_rate:>5.1f}%)        {len(multi_resolved):>3}/{len(multi_attempted):<4} ({multi_rate:>5.1f}%)")

        results['by_model'][model_name] = {
            'backbone': backbone,
            'single_test': {'resolved': len(single_resolved), 'attempted': len(single_attempted), 'rate': single_rate},
            'multi_test': {'resolved': len(multi_resolved), 'attempted': len(multi_attempted), 'rate': multi_rate}
        }

        # Aggregate by backbone
        if backbone not in results['by_backbone']:
            results['by_backbone'][backbone] = {'single': {'resolved': 0, 'attempted': 0}, 'multi': {'resolved': 0, 'attempted': 0}}

    print("=" * 90)

    # Aggregate by backbone
    print("\n" + "=" * 60)
    print("AGGREGATED BY BACKBONE")
    print("=" * 60)

    backbone_stats = {}
    for model_name, model_path, backbone in MODELS:
        model_path = Path(model_path)
        resolved = load_resolved_set(model_path)
        attempted = load_attempted_set(model_path)

        if not attempted:
            continue

        if backbone not in backbone_stats:
            backbone_stats[backbone] = {
                'single_resolved': 0, 'single_attempted': 0,
                'multi_resolved': 0, 'multi_attempted': 0,
                'models': []
            }

        single_attempted_set = single_test & attempted
        multi_attempted_set = multi_test & attempted

        backbone_stats[backbone]['single_resolved'] += len(single_test & resolved)
        backbone_stats[backbone]['single_attempted'] += len(single_attempted_set)
        backbone_stats[backbone]['multi_resolved'] += len(multi_test & resolved)
        backbone_stats[backbone]['multi_attempted'] += len(multi_attempted_set)
        backbone_stats[backbone]['models'].append(model_name)

    print(f"\n{'Backbone':<20} {'<= 1 Test':<25} {'> 1 Tests':<25}")
    print("-" * 70)
    for backbone, stats in backbone_stats.items():
        single_rate = stats['single_resolved'] / stats['single_attempted'] * 100 if stats['single_attempted'] else 0
        multi_rate = stats['multi_resolved'] / stats['multi_attempted'] * 100 if stats['multi_attempted'] else 0
        print(f"{backbone:<20} {stats['single_resolved']:>3}/{stats['single_attempted']:<5} ({single_rate:>5.1f}%)       {stats['multi_resolved']:>3}/{stats['multi_attempted']:<5} ({multi_rate:>5.1f}%)")
        print(f"  Models: {', '.join(stats['models'])}")

    # Save results
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "pass_rate_by_tests.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Save text version
    txt_file = output_dir / "pass_rate_by_tests.txt"
    with open(txt_file, 'w') as f:
        f.write("PASS RATE BY NUMBER OF FAIL_TO_PASS TESTS\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Total SWE-bench_Verified instances: {len(fail_to_pass_counts)}\n")
        f.write(f"  <= 1 Fail_to_Pass test: {len(single_test)}\n")
        f.write(f"  > 1 Fail_to_Pass tests: {len(multi_test)}\n\n")
        f.write("=" * 90 + "\n")
        f.write(f"{'Model':<35} {'<= 1 Test':<25} {'> 1 Tests':<25}\n")
        f.write("=" * 90 + "\n")

        for model_name, data in results['by_model'].items():
            s = data['single_test']
            m = data['multi_test']
            f.write(f"{model_name:<35} {s['resolved']:>3}/{s['attempted']:<4} ({s['rate']:>5.1f}%)        {m['resolved']:>3}/{m['attempted']:<4} ({m['rate']:>5.1f}%)\n")

        f.write("=" * 90 + "\n")

    print(f"\nResults saved to {output_file}")
    print(f"Text results saved to {txt_file}")


if __name__ == "__main__":
    main()
