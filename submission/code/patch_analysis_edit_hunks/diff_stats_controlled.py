#!/usr/bin/env python3
"""
Controlled hunk analysis comparing agents with the same backbone.
Uses common attempted instances (where all agents generated a patch).
Shows breakdown by: All, Resolved, Easy, Moderate, Hard, Very Hard
"""

import json
import argparse
from unidiff import PatchSet
from collections import defaultdict
from datasets import load_dataset
from unidiff.errors import UnidiffParseError
from pathlib import Path

BASE_DATA_DIR = Path("/Users/ic/Desktop/all_traj_data")

# Alternative data source for SWE-agent Claude 3.5 (patches stored in backbone analysis)
BACKBONE_EVAL_FILE = Path("/Users/ic/Desktop/understanding-apr-agents/submission/code/backbone_controlled_analysis/data/evaluation_results_claude35_backbone.json")

BACKBONES = {
    "gpt4o": [
        "20240612_MASAI_gpt4o",
        "20240728_sweagent_gpt4o",
        "20250329_Agentless_GPT-4o-1120",
        "20250329_OpenHands_GPT-4o-1120",
    ],
    "claude35sonnet": [
        "20240620_sweagent_claude3.5sonnet",
        "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
        "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022",
        "20241202_agentless-1.5_claude-3.5-sonnet-20241022",
    ]
}

DIFFICULTY_LEVELS = {
    "<15 min fix": "easy",
    "15 min - 1 hour": "moderate",
    "1-4 hours": "hard",
    ">4 hours": "very hard"
}

CATEGORIES = ['all', 'resolved', 'easy', 'moderate', 'hard', 'very hard']


def load_predictions(preds_file):
    """Load predictions from JSONL file."""
    preds = {}
    if not preds_file.exists():
        return preds
    with open(preds_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            patch = data.get('model_patch', '')
            if patch and patch.strip():
                preds[data['instance_id']] = patch
    return preds


def load_predictions_from_backbone_eval(agent_name):
    """Load predictions from backbone evaluation JSON file (alternative source)."""
    preds = {}
    if not BACKBONE_EVAL_FILE.exists():
        return preds

    with open(BACKBONE_EVAL_FILE, 'r') as f:
        data = json.load(f)

    # Data structure: {difficulty: {instance_id: {agent: {resolved, agent_patch}}}}
    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            if agent_name in agents:
                patch = agents[agent_name].get('agent_patch', '')
                if patch and patch.strip():
                    preds[instance_id] = patch
    return preds


def load_resolved_from_backbone_eval(agent_name):
    """Load resolved instance IDs from backbone evaluation JSON file."""
    resolved = set()
    if not BACKBONE_EVAL_FILE.exists():
        return resolved

    with open(BACKBONE_EVAL_FILE, 'r') as f:
        data = json.load(f)

    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            if agent_name in agents:
                if agents[agent_name].get('resolved', False):
                    resolved.add(instance_id)
    return resolved


def load_resolved(results_file):
    """Load resolved instance IDs."""
    if not results_file.exists():
        return set()
    with open(results_file, 'r') as f:
        data = json.load(f)
    return set(data.get('resolved', []))


def get_patch_stats(diff):
    """
    Analyze a patch and return stats.
    Returns: (hunks, files_edited, diff_size, avg_hunk_size, files_added, reproducer_files)
    """
    if not diff or diff.strip() == '':
        return 0, 0, 0, 0, 0, 0

    diff_size = len(diff.split("\n"))
    hunk_count = 0
    files_edited = 0
    files_added = 0
    reproducer_files = 0
    hunk_sizes = []

    try:
        patchset = PatchSet.from_string(diff)
    except UnidiffParseError:
        return 0, 0, diff_size, 0, 0, 0

    for pf in patchset:
        if pf.is_added_file:
            files_added += 1
            path_lower = pf.path.lower()
            if "reproduce" in path_lower or "test_" in path_lower or "_test" in path_lower:
                reproducer_files += 1
        else:
            files_edited += 1

        hunk_count += len(pf)
        for hunk in pf:
            hunk_sizes.append(len(hunk))

    avg_hunk_size = sum(hunk_sizes) / hunk_count if hunk_count else 0
    return hunk_count, files_edited, diff_size, avg_hunk_size, files_added, reproducer_files


def compute_averages(stats_list):
    """Compute averages from a list of stat dicts."""
    if not stats_list:
        return None

    n = len(stats_list)
    return {
        'n': n,
        'diff_size': sum(s['diff_size'] for s in stats_list) / n,
        'files_edited': sum(s['files_edited'] for s in stats_list) / n,
        'files_added': sum(s['files_added'] for s in stats_list) / n,
        'reproducer_files': sum(s['reproducer_files'] for s in stats_list) / n,
        'hunks': sum(s['hunks'] for s in stats_list) / n,
        'hunk_size': sum(s['hunk_size'] for s in stats_list) / n,
    }


def print_agent_table(agent_name, agent_avgs, gt_avgs, file=None):
    """Print table for a single agent with all categories as rows."""
    def output(msg=""):
        print(msg)
        if file:
            file.write(msg + "\n")

    # Shorten agent name
    name = agent_name.replace('20240612_', '').replace('20240728_', '').replace('20250329_', '')
    name = name.replace('20241029_', '').replace('20241108_', '').replace('20241202_', '').replace('20240620_', '')

    output(f"\n{'='*112}")
    output(f"AGENT: {name}")
    output(f"{'='*112}")
    output(f"{'Category':<15} {'# Tasks':>8} {'Diff Size':>12} {'Files Edit':>12} {'Files Add':>10} {'Repro Files':>12} {'# Hunks':>10} {'Hunk Size':>12}")
    output(f"{'-'*112}")

    for cat in CATEGORIES:
        if cat in agent_avgs and agent_avgs[cat]:
            r = agent_avgs[cat]
            output(f"{cat.capitalize():<15} {r['n']:>8} {r['diff_size']:>12.1f} {r['files_edited']:>12.2f} {r['files_added']:>10.2f} {r['reproducer_files']:>12.2f} {r['hunks']:>10.2f} {r['hunk_size']:>12.2f}")

    output(f"{'-'*112}")
    output("Ground Truth:")
    for cat in CATEGORIES:
        if cat in gt_avgs and gt_avgs[cat]:
            r = gt_avgs[cat]
            output(f"{cat.capitalize():<15} {r['n']:>8} {r['diff_size']:>12.1f} {r['files_edited']:>12.2f} {r['files_added']:>10.2f} {r['reproducer_files']:>12.2f} {r['hunks']:>10.2f} {r['hunk_size']:>12.2f}")


def analyze_backbone(backbone_name, agents, instance_difficulty, gt_patches, output_file=None):
    """Analyze all agents for a given backbone."""
    def output(msg=""):
        print(msg)
        if output_file:
            output_file.write(msg + "\n")

    output(f"\n{'#'*100}")
    output(f"# BACKBONE: {backbone_name.upper()}")
    output(f"{'#'*100}")

    # Load predictions and resolved sets for all agents
    all_preds = {}
    all_resolved = {}
    for agent in agents:
        preds_file = BASE_DATA_DIR / agent / "all_preds.jsonl"
        results_file = BASE_DATA_DIR / agent / "results" / "results.json"
        preds = load_predictions(preds_file)
        resolved = load_resolved(results_file)
        source = ""

        # Try alternative source if regular predictions not found
        if not preds and BACKBONE_EVAL_FILE.exists():
            preds = load_predictions_from_backbone_eval(agent)
            if preds:
                resolved = load_resolved_from_backbone_eval(agent)
                source = " (from backbone eval)"

        if preds:
            all_preds[agent] = preds
            all_resolved[agent] = resolved
            output(f"  {agent}: {len(preds)} patches, {len(resolved)} resolved{source}")
        else:
            output(f"  {agent}: SKIPPED (no predictions file)")

    if len(all_preds) < 2:
        output("  Not enough agents with predictions, skipping backbone")
        return None

    # Find common attempted instances
    common_instances = set.intersection(*[set(p.keys()) for p in all_preds.values()])
    output(f"\n  Common attempted instances: {len(common_instances)}")

    # Collect stats per agent
    all_agent_results = {}
    gt_results = {cat: [] for cat in CATEGORIES}

    for agent, preds in all_preds.items():
        resolved = all_resolved[agent]
        agent_stats = {cat: [] for cat in CATEGORIES}

        for inst_id in common_instances:
            difficulty = instance_difficulty.get(inst_id, 'unknown')
            is_resolved = inst_id in resolved
            agent_patch = preds.get(inst_id, '')
            gt_patch = gt_patches.get(inst_id, '')

            # Agent stats
            stats = get_patch_stats(agent_patch)
            entry = {
                'diff_size': stats[2],
                'files_edited': stats[1],
                'files_added': stats[4],
                'reproducer_files': stats[5],
                'hunks': stats[0],
                'hunk_size': stats[3],
            }

            # Add to 'all' category
            agent_stats['all'].append(entry)

            # Add to 'resolved' if resolved
            if is_resolved:
                agent_stats['resolved'].append(entry)

            # Add to difficulty category
            if difficulty in agent_stats:
                agent_stats[difficulty].append(entry)

        # Compute averages for this agent
        agent_avgs = {}
        for cat in CATEGORIES:
            agent_avgs[cat] = compute_averages(agent_stats[cat])
        all_agent_results[agent] = agent_avgs

    # Ground truth stats (only need to compute once)
    for inst_id in common_instances:
        difficulty = instance_difficulty.get(inst_id, 'unknown')
        gt_patch = gt_patches.get(inst_id, '')
        stats = get_patch_stats(gt_patch)
        entry = {
            'diff_size': stats[2],
            'files_edited': stats[1],
            'files_added': stats[4],
            'reproducer_files': stats[5],
            'hunks': stats[0],
            'hunk_size': stats[3],
        }
        gt_results['all'].append(entry)
        if difficulty in gt_results:
            gt_results[difficulty].append(entry)

    # For GT resolved, use intersection of all agents' resolved
    common_resolved = set.intersection(*[all_resolved[a] for a in all_preds.keys()])
    for inst_id in common_resolved:
        if inst_id in common_instances:
            gt_patch = gt_patches.get(inst_id, '')
            stats = get_patch_stats(gt_patch)
            entry = {
                'diff_size': stats[2],
                'files_edited': stats[1],
                'files_added': stats[4],
                'reproducer_files': stats[5],
                'hunks': stats[0],
                'hunk_size': stats[3],
            }
            gt_results['resolved'].append(entry)

    gt_avgs = {}
    for cat in CATEGORIES:
        gt_avgs[cat] = compute_averages(gt_results[cat])

    # Print results for each agent
    for agent in all_preds:
        print_agent_table(agent, all_agent_results[agent], gt_avgs, file=output_file)

    return {
        'agents': all_agent_results,
        'ground_truth': gt_avgs,
        'common_instances': len(common_instances)
    }


def main():
    parser = argparse.ArgumentParser(description="Controlled hunk analysis by backbone")
    parser.add_argument("--backbone", type=str, choices=['gpt4o', 'claude35sonnet', 'all'], default='all',
                        help="Which backbone to analyze")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results")
    args = parser.parse_args()

    # Default output directory
    if args.output_dir is None:
        args.output_dir = Path(__file__).parent / "results"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("Loading SWE-bench_Verified dataset...")
    swe_verified = load_dataset("princeton-nlp/SWE-bench_Verified", split='test')
    instance_difficulty = {s['instance_id']: DIFFICULTY_LEVELS.get(s['difficulty'], 'unknown') for s in swe_verified}
    gt_patches = {s['instance_id']: s['patch'] for s in swe_verified}

    # Open output file
    txt_file = open(output_dir / "controlled_hunk_stats.txt", 'w')

    all_results = {}

    backbones_to_analyze = [args.backbone] if args.backbone != 'all' else list(BACKBONES.keys())

    for backbone in backbones_to_analyze:
        if backbone in BACKBONES:
            result = analyze_backbone(backbone, BACKBONES[backbone], instance_difficulty, gt_patches, output_file=txt_file)
            if result:
                all_results[backbone] = result

    txt_file.close()

    # Save JSON
    json_path = output_dir / "controlled_hunk_stats.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n\nResults saved to:")
    print(f"  {output_dir / 'controlled_hunk_stats.txt'}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
