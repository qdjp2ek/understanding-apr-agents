#!/usr/bin/env python3
"""
Hunk analysis for all agent patches from SWE-agent trajectories.
"""

import json
from unidiff import PatchSet
from collections import defaultdict
from datasets import load_dataset
from unidiff.errors import UnidiffParseError
from pathlib import Path

BASE_DATA_DIR = Path("/Users/ic/Desktop/all_traj_data")

AGENTS = [
    "20240612_MASAI_gpt4o",
    "20240620_sweagent_claude3.5sonnet",
    "20240728_sweagent_gpt4o",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022",
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022",
]

DIFFICULTY_LEVELS = {"<15 min fix": "easy", "15 min - 1 hour": "moderate", "1-4 hours": "hard", ">4 hours": "very hard"}
PATCH_SOURCES = ["agent_patch", "ground_truth_patch"]
PATCH_CATEGORIES = ['overall', 'easy', 'moderate', 'hard', 'very hard', 'resolved']


def load_predictions(preds_file):
    """Load predictions from JSONL file."""
    preds = {}
    with open(preds_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            preds[data['instance_id']] = data.get('model_patch', '')
    return preds


def load_resolved_instances(results_file):
    """Load list of resolved instance IDs."""
    if not results_file.exists():
        return set()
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


def analyze_agent(agent_name, agent_dir, instance_difficulty, gt_patches):
    """Analyze patches for a single agent."""
    preds_file = agent_dir / "all_preds.jsonl"
    results_file = agent_dir / "results" / "results.json"

    if not preds_file.exists():
        print(f"  Skipping {agent_name}: no all_preds.jsonl")
        return None

    agent_patches = load_predictions(preds_file)
    resolved = load_resolved_instances(results_file)

    # Initialize stats
    stats = {
        'agent_patch': {cat: defaultdict(list) for cat in PATCH_CATEGORIES},
        'ground_truth_patch': {cat: defaultdict(list) for cat in PATCH_CATEGORIES}
    }

    for instance_id, agent_patch in agent_patches.items():
        if instance_id not in instance_difficulty:
            continue

        difficulty = instance_difficulty[instance_id]
        gt_patch = gt_patches.get(instance_id, '')
        is_resolved = instance_id in resolved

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

    return {
        'stats': stats,
        'n_patches': len(agent_patches),
        'n_resolved': len(resolved)
    }


def print_agent_stats(agent_name, result, file=None):
    """Print stats for a single agent."""
    def output(msg=""):
        print(msg)
        if file:
            file.write(msg + "\n")

    stats = result['stats']
    output(f"\n{'='*70}")
    output(f"AGENT: {agent_name}")
    output(f"Patches: {result['n_patches']}, Resolved: {result['n_resolved']}")
    output('='*70)

    for patch_type in PATCH_SOURCES:
        output(f"\n----- {patch_type.upper()} -----")
        for cat in PATCH_CATEGORIES:
            if stats[patch_type][cat]['diff_sizes']:
                n = len(stats[patch_type][cat]['diff_sizes'])
                output(f"\n  {cat.upper()} (n={n})")
                output(f"    Avg diff size (lines):  {sum(stats[patch_type][cat]['diff_sizes'])/n:.1f}")
                output(f"    Avg files in diff:      {sum(stats[patch_type][cat]['files_count'])/n:.2f}")
                output(f"    Avg hunks in diff:      {sum(stats[patch_type][cat]['hunks_count'])/n:.2f}")
                output(f"    Avg hunk size:          {sum(stats[patch_type][cat]['avg_hunks_sizes'])/n:.2f}")
                output(f"    Avg new files:          {sum(stats[patch_type][cat]['new_files_counts'])/n:.2f}")
                output(f"    Avg reproduce files:    {sum(stats[patch_type][cat]['reproduce_files_count'])/n:.2f}")


def main():
    print("Loading SWE-bench_Verified dataset...")
    swe_verified = load_dataset("princeton-nlp/SWE-bench_Verified", split='test')
    instance_difficulty = get_instance_difficulty(swe_verified)
    gt_patches = get_ground_truth_patches(swe_verified)

    all_results = {}

    # Open text file for output
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_file = open(output_dir / "all_agents_hunk_stats.txt", 'w')

    for agent_name in AGENTS:
        agent_dir = BASE_DATA_DIR / agent_name
        if not agent_dir.exists():
            print(f"Skipping {agent_name}: directory not found")
            continue

        print(f"Analyzing {agent_name}...")
        result = analyze_agent(agent_name, agent_dir, instance_difficulty, gt_patches)

        if result:
            all_results[agent_name] = result
            print_agent_stats(agent_name, result, file=txt_file)

    txt_file.close()

    # Save to JSON
    json_output = {}
    for agent_name, result in all_results.items():
        json_output[agent_name] = {
            'n_patches': result['n_patches'],
            'n_resolved': result['n_resolved'],
            'stats': {}
        }
        for patch_type in result['stats']:
            json_output[agent_name]['stats'][patch_type] = {}
            for cat in result['stats'][patch_type]:
                json_output[agent_name]['stats'][patch_type][cat] = dict(result['stats'][patch_type][cat])

    json_path = output_dir / "all_agents_hunk_stats.json"
    with open(json_path, 'w') as f:
        json.dump(json_output, f, indent=2)

    print(f"\nStats saved to:")
    print(f"  {output_dir / 'all_agents_hunk_stats.txt'}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
