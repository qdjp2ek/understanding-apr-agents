#!/usr/bin/env python3
"""
Hunk analysis for GPT-4o patches from SWE-agent trajectories.
"""

import json
from unidiff import PatchSet
from collections import defaultdict
from datasets import load_dataset
from unidiff.errors import UnidiffParseError
from pathlib import Path

# Path to GPT-4o predictions
PREDS_FILE = "/Users/ic/Desktop/all_traj_data/20240728_sweagent_gpt4o/all_preds.jsonl"
RESULTS_FILE = "/Users/ic/Desktop/all_traj_data/20240728_sweagent_gpt4o/results/results.json"

DIFFICULTY_LEVELS = {"<15 min fix": "easy", "15 min - 1 hour": "moderate", "1-4 hours": "hard", ">4 hours": "very hard"}
PATCH_SOURCES = ["agent_patch", "ground_truth_patch"]
PATCH_CATEGORIES = ['overall', 'easy', 'moderate', 'hard', 'very hard', 'resolved']


def load_predictions(preds_file):
    """Load predictions from JSONL file."""
    preds = {}
    with open(preds_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            preds[data['instance_id']] = data['model_patch']
    return preds


def load_resolved_instances(results_file):
    """Load list of resolved instance IDs."""
    with open(results_file, 'r') as f:
        data = json.load(f)
    return set(data.get('resolved', []))


def get_hunks_count(diff):
    """Analyze diff and return hunk statistics."""
    if not diff or diff.strip() == '':
        return 0, 0, 0, 0, 0, 0

    diff_size = len(diff.split("\n"))
    hunk_count = 0
    files_set = set()
    hunk_sizes = []
    avg_hunk_size = 0
    new_files_count = 0
    reproduce_files_count = 0

    try:
        patchset = PatchSet.from_string(diff)
    except UnidiffParseError as e:
        print(f"Error parsing diff: {e}")
        return hunk_count, len(files_set), diff_size, avg_hunk_size, new_files_count, reproduce_files_count

    for patched_file in patchset:
        if patched_file.is_added_file:
            new_files_count += 1
            if "reproduce" in patched_file.path.lower() or "test" in patched_file.path.lower():
                reproduce_files_count += 1
        files_set.add(patched_file.path)
        hunk_count += len(patched_file)
        for hunk in patched_file:
            hunk_sizes.append(len(hunk))

    if hunk_count != 0:
        avg_hunk_size = sum(hunk_sizes) / hunk_count
    files_count = len(files_set)

    return hunk_count, files_count, diff_size, avg_hunk_size, new_files_count, reproduce_files_count


def get_instance_difficulty(swe_verified):
    """Map instance_id to difficulty level."""
    instance_difficulty = {}
    for sample in swe_verified:
        instance_difficulty[sample['instance_id']] = DIFFICULTY_LEVELS.get(sample['difficulty'], 'unknown')
    return instance_difficulty


def get_ground_truth_patches(swe_verified):
    """Get ground truth patches from dataset."""
    gt_patches = {}
    for sample in swe_verified:
        gt_patches[sample['instance_id']] = sample['patch']
    return gt_patches


def main():
    print("Loading SWE-bench_Verified dataset...")
    swe_verified = load_dataset("princeton-nlp/SWE-bench_Verified", split='test')
    instance_difficulty = get_instance_difficulty(swe_verified)
    gt_patches = get_ground_truth_patches(swe_verified)

    print("Loading GPT-4o predictions...")
    agent_patches = load_predictions(PREDS_FILE)
    resolved = load_resolved_instances(RESULTS_FILE)

    print(f"Loaded {len(agent_patches)} agent patches")
    print(f"Resolved: {len(resolved)} instances")

    # Initialize stats
    stats = {
        'agent_patch': {cat: defaultdict(list) for cat in PATCH_CATEGORIES},
        'ground_truth_patch': {cat: defaultdict(list) for cat in PATCH_CATEGORIES}
    }

    skipped = 0
    processed = 0

    for instance_id, agent_patch in agent_patches.items():
        if instance_id not in instance_difficulty:
            skipped += 1
            continue

        difficulty = instance_difficulty[instance_id]
        gt_patch = gt_patches.get(instance_id, '')
        is_resolved = instance_id in resolved

        # Analyze agent patch
        agent_stats = get_hunks_count(agent_patch)
        gt_stats = get_hunks_count(gt_patch)

        for patch_type, patch_stats in [('agent_patch', agent_stats), ('ground_truth_patch', gt_stats)]:
            hunks_count, files_count, diff_size, avg_hunk_size, new_files, repro_files = patch_stats

            for cat in PATCH_CATEGORIES:
                if (cat == 'overall') or \
                   (cat == difficulty) or \
                   (cat == 'resolved' and is_resolved):
                    stats[patch_type][cat]['hunks_count'].append(hunks_count)
                    stats[patch_type][cat]['files_count'].append(files_count)
                    stats[patch_type][cat]['diff_sizes'].append(diff_size)
                    stats[patch_type][cat]['avg_hunks_sizes'].append(avg_hunk_size)
                    stats[patch_type][cat]['new_files_counts'].append(new_files)
                    stats[patch_type][cat]['reproduce_files_count'].append(repro_files)

        processed += 1

    print(f"\nProcessed: {processed}, Skipped: {skipped}")

    # Print results
    print("\n" + "=" * 70)
    print("GPT-4o (SWE-agent) HUNK ANALYSIS")
    print("=" * 70)

    for patch_type in PATCH_SOURCES:
        print(f"\n----- {patch_type.upper()} -----")
        for cat in PATCH_CATEGORIES:
            if stats[patch_type][cat]['diff_sizes']:
                n = len(stats[patch_type][cat]['diff_sizes'])
                print(f"\n  {cat.upper()} (n={n})")
                print(f"    Avg diff size (lines):  {sum(stats[patch_type][cat]['diff_sizes'])/n:.1f}")
                print(f"    Avg files in diff:      {sum(stats[patch_type][cat]['files_count'])/n:.2f}")
                print(f"    Avg hunks in diff:      {sum(stats[patch_type][cat]['hunks_count'])/n:.2f}")
                print(f"    Avg hunk size:          {sum(stats[patch_type][cat]['avg_hunks_sizes'])/n:.2f}")
                print(f"    Avg new files:          {sum(stats[patch_type][cat]['new_files_counts'])/n:.2f}")
                print(f"    Avg reproduce files:    {sum(stats[patch_type][cat]['reproduce_files_count'])/n:.2f}")

    # Save to JSON
    output_path = Path(__file__).parent / "results" / "gpt4o_hunk_stats.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert defaultdicts to regular dicts
    output_stats = {}
    for patch_type in stats:
        output_stats[patch_type] = {}
        for cat in stats[patch_type]:
            output_stats[patch_type][cat] = dict(stats[patch_type][cat])

    with open(output_path, 'w') as f:
        json.dump(output_stats, f, indent=2)
    print(f"\nStats saved to {output_path}")


if __name__ == "__main__":
    main()
