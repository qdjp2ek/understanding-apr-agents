#!/usr/bin/env python3
"""
Create Venn diagrams using venny4py showing overlap of solved instances.

Generates diagrams split by:
- Model backbone (GPT-4o vs Claude 3.5)
- Difficulty tier (Easy, Moderate, Hard, Very Hard)
"""

import os
import json
import argparse
from collections import defaultdict
from venny4py.venny4py import venny4py
from venn import venn


# Difficulty level mapping
DIFFICULTY_MAP = {
    "<15 min fix": "Easy",
    "15 min - 1 hour": "Moderate",
    "1-4 hours": "Hard",
    ">4 hours": "Very_Hard",
}

# Agent display names
AGENT_SHORT_NAMES = {
    "20240612_MASAI_gpt4o": "MASAI",
    "20240728_sweagent_gpt4o": "SWE-agent",
    "20250329_Agentless_GPT-4o-1120": "Agentless",
    "20250329_OpenHands_GPT-4o-1120": "OpenHands",
    "20240620_sweagent_claude3.5sonnet": "SWE-agent",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "OpenHands",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022": "AutoCodeRover",
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022": "Agentless",
}


def load_dataset(json_path: str) -> dict:
    with open(json_path, 'r') as f:
        return json.load(f)


def get_solved_instances(data: dict) -> dict:
    solved = defaultdict(lambda: defaultdict(set))
    for difficulty, instances in data.items():
        for instance_id, agents in instances.items():
            for agent_name, agent_data in agents.items():
                if agent_data.get("resolved") is True:
                    solved[difficulty][agent_name].add(instance_id)
    return solved


def get_tier_total(data: dict, difficulty: str) -> int:
    if difficulty in data:
        return len(data[difficulty])
    return 0


def create_venn5_plot(sets_dict, title, output_path, total_instances=None):
    """Create 5-set Venn diagram using venn package."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 10))
    venn(sets_dict, ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [ok] Saved 5-set Venn: {output_path}")


def create_venn_diagram(sets_dict, title, output_dir, filename, total_instances=None):
    """Create Venn diagram using venny4py (2-4 sets) or UpSet plot (5+ sets)."""
    import tempfile
    import shutil

    # Filter empty sets
    sets_dict = {k: v for k, v in sets_dict.items() if len(v) > 0}
    n = len(sets_dict)

    if n < 2:
        print(f"  [skip] Less than 2 agents with solved instances")
        return

    os.makedirs(output_dir, exist_ok=True)
    dst = os.path.join(output_dir, filename)

    # Use venn package for 5-6 sets
    if n > 4:
        print(f"  Creating {n}-set Venn diagram...")
        create_venn5_plot(sets_dict, title, dst, total_instances)
        return

    # Use venny4py for 2-4 sets
    print(f"  Creating Venn diagram with {n} sets...")

    with tempfile.TemporaryDirectory() as tmpdir:
        venny4py(
            sets=sets_dict,
            out=tmpdir + '/',
            ext='png',
            dpi=150,
            size=5,
        )

        # venny4py creates "Venn_N.png" where N is the number of sets
        src = os.path.join(tmpdir, f"Venn_{n}.png")

        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"  [ok] Saved: {dst}")
        else:
            # Try finding any Venn*.png file
            venn_files = [f for f in os.listdir(tmpdir) if f.startswith('Venn') and f.endswith('.png')]
            if venn_files:
                src = os.path.join(tmpdir, venn_files[0])
                shutil.copy(src, dst)
                print(f"  [ok] Saved: {dst}")
            else:
                print(f"  [error] venny4py did not create output file. Files in tmpdir: {os.listdir(tmpdir)}")


def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Create Venn diagrams of solved instances.")
    parser.add_argument("--gpt4o", "-g", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_gpt4o_backbone.json"))
    parser.add_argument("--claude35", "-c", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "evaluation_results_claude35_backbone.json"))
    parser.add_argument("--output-dir", "-o", type=str,
        default=os.path.join(SCRIPT_DIR, "data", "venn_diagrams"))

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading datasets...")
    gpt4o_data = load_dataset(args.gpt4o)
    claude35_data = load_dataset(args.claude35)

    gpt4o_solved = get_solved_instances(gpt4o_data)
    claude35_solved = get_solved_instances(claude35_data)

    for backbone_name, solved_data, raw_data in [
        ("GPT4o", gpt4o_solved, gpt4o_data),
        ("Claude35", claude35_solved, claude35_data)
    ]:
        print(f"\n{'='*60}")
        print(f"{backbone_name} Backbone")
        print(f"{'='*60}")

        for diff_key, diff_name in DIFFICULTY_MAP.items():
            if diff_key not in solved_data:
                print(f"\n  [skip] No data for {diff_name}")
                continue

            agents_solved = solved_data[diff_key]
            total_in_tier = get_tier_total(raw_data, diff_key)

            short_names = {AGENT_SHORT_NAMES.get(a, a): s for a, s in agents_solved.items()}

            print(f"\n  {diff_name} ({diff_key}) - {total_in_tier} total instances:")
            for name, solved_set in sorted(short_names.items(), key=lambda x: -len(x[1])):
                print(f"    {name}: {len(solved_set)} solved")

            filename = f"venn_{backbone_name}_{diff_name}.png"

            create_venn_diagram(short_names, f"{backbone_name} - {diff_name}",
                              args.output_dir, filename, total_in_tier)

    # Special case: Claude 3.5 agents + GPT-4o MASAI
    print(f"\n{'='*60}")
    print("Special Case: Claude 3.5 + GPT-4o MASAI")
    print(f"{'='*60}")

    masai_name = "20240612_MASAI_gpt4o"

    for diff_key, diff_name in DIFFICULTY_MAP.items():
        if diff_key not in claude35_solved or diff_key not in gpt4o_solved:
            print(f"\n  [skip] No data for {diff_name}")
            continue

        # Get Claude 3.5 agents
        claude_agents = claude35_solved[diff_key]

        # Get MASAI from GPT-4o
        masai_solved_set = None
        for agent_name, solved_set in gpt4o_solved[diff_key].items():
            if "MASAI" in agent_name:
                masai_solved_set = solved_set
                break

        if masai_solved_set is None:
            print(f"\n  [skip] No MASAI data for {diff_name}")
            continue

        # Combine: Claude 3.5 agents + MASAI
        combined = {AGENT_SHORT_NAMES.get(a, a): s for a, s in claude_agents.items()}
        combined["MASAI (GPT-4o)"] = masai_solved_set

        total_in_tier = get_tier_total(claude35_data, diff_key)

        print(f"\n  {diff_name} - {total_in_tier} total instances:")
        for name, solved_set in sorted(combined.items(), key=lambda x: -len(x[1])):
            print(f"    {name}: {len(solved_set)} solved")

        filename = f"venn_Claude35_plus_MASAI_{diff_name}.png"
        create_venn_diagram(combined, f"Claude 3.5 + MASAI - {diff_name}",
                          args.output_dir, filename, total_in_tier)

    print(f"\n{'='*60}")
    print(f"[done] All diagrams saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
