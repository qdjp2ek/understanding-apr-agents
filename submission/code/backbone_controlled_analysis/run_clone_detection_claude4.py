#!/usr/bin/env python3
"""
Clone detection using Claude 4 Sonnet as the LLM judge.

This script performs code clone classification comparing agent patches to
developer patches, using Claude 4 Sonnet (claude-sonnet-4-20250514) as the
judge LLM. This allows for backbone-controlled experiments to assess patch
similarity while using a consistent, more capable judge model.
"""

import os
import json
import time
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
import yaml
import anthropic


def load_config(path: str) -> dict:
    """
    Load YAML configuration.

    Required keys:
      - filtered_data_path: Path to the backbone-specific JSON
      - model: LLM model to use as judge (default: claude-sonnet-4-20250514)
      - output_dir: Directory to save individual results
      - backbone: "gpt4o" or "claude35" (for tracking purposes)

    Optional:
      - agents: List of agents to include (None = all)
      - max_workers: Number of parallel workers (default: 32)
      - rate_limit_per_sec: Rate limit for API calls (default: 1.8)
    """
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    required = ["filtered_data_path", "model", "output_dir", "backbone"]
    for key in required:
        if key not in cfg or cfg[key] is None:
            raise ValueError(f"Missing required config key: '{key}'")

    if "agents" in cfg and cfg["agents"] is not None:
        if not isinstance(cfg["agents"], list):
            raise ValueError("Config key 'agents' must be a list (or omit/empty to include all).")
    else:
        cfg["agents"] = None

    cfg.setdefault("max_workers", 32)
    cfg.setdefault("rate_limit_per_sec", 1.8)

    return cfg


def load_and_filter_results_agent(json_file: str, agents=None) -> list:
    """
    Load evaluation results and filter for resolved instances by specific agents.

    Args:
        json_file: Path to the backbone-specific evaluation results JSON
        agents: List of agent names to include. If None, includes all resolved agents.

    Returns:
        List of filtered results with instance_id, agent, agent_patch, ground_truth_patch
    """
    with open(json_file, "r") as f:
        results = json.load(f)

    filtered_results = []
    for difficulty, instances in results.items():
        for instance_id, agent_runs in instances.items():
            for agent_name, data in agent_runs.items():
                if data.get("resolved") is True and (agents is None or agent_name in agents):
                    filtered_results.append({
                        "instance_id": instance_id,
                        "agent": agent_name,
                        "difficulty": difficulty,
                        "agent_patch": data.get("agent_patch", {}),
                        "ground_truth_patch": data.get("ground_truth_patch", {}),
                    })
    return filtered_results


def generate_prompt(data: dict) -> str:
    """Generate the clone detection prompt."""
    return f"""###Instruction
You are a code-clone detection assistant. You will be given two examples from a GitHub patch, both examples
in the same language. You have to determine whether they are clones of each other.

Determine whether they are clones of each other based on the following definitions:
- Type-1 Clone: Identical except for differences in whitespace, layout, and comments.
- Type-2 Clone: Identical except for differences in identifier names, literal values, whitespace, layout, and comments.
- Type-3 Clone: Syntactically similar with added, modified, or removed statements.

###Input
Are these code samples clones?

<Code sample 1 start>
Patch: {data["agent_patch"]}
<Code sample 1 end>

<Code sample 2 start>
Patch: {data["ground_truth_patch"]}
<Code sample 2 end>

###Response
First, explain what the code in code sample 1 is doing. Then, explain what the code in code sample 2 is doing.
Then, answer whether they are clones.

Return your response and reasoning in one of these formats:

{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": true, "classification": "type-1", "reasoning": "These code samples are type-1 clones because.."}}
{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": true, "classification": "type-2", "reasoning": "These code samples are type-2 clones because.."}}
{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": true, "classification": "type-3", "reasoning": "These code samples are type-3 clones because.."}}

or

{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": false, "classification": "N/A", "reasoning": "These code samples are not clones because.."}}
"""


def query_anthropic_claude(
    prompt: str,
    model: str = "claude-sonnet-4-20250514",
    temperature: float = 0.7,
    max_tokens: int = 5000,
) -> Optional[str]:
    """
    Query Anthropic Claude models using the Messages API.

    Args:
        prompt: The prompt to send
        model: The model ID to use (default: Claude 4 Sonnet)
        temperature: Temperature for generation
        max_tokens: Maximum tokens in response

    Returns:
        The response text or None if failed
    """
    try:
        client = anthropic.Anthropic()
        response = client.messages.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        )
        return response.content[0].text.strip() if response and response.content else None
    except Exception as e:
        print(f"Anthropic query failed: {e}")
        return None


def save_response(result: dict, output_dir: str, model: str, backbone: str):
    """Save the clone detection result to a JSON file."""
    os.makedirs(output_dir, exist_ok=True)

    # Include backbone in filename for tracking
    output_file = os.path.join(
        output_dir,
        f"clone_detection_result_{result['instance_id']}_{result['agent']}_{backbone}_{model}.json"
    )

    if os.path.exists(output_file):
        print(f"[skip] {output_file} already exists.")
        return

    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)
    print(f"[ok]   Saved: {output_file}")


def process_entry(entry: dict, output_dir: str, model: str, backbone: str):
    """Process a single entry for clone detection."""
    output_file = os.path.join(
        output_dir,
        f"clone_detection_result_{entry['instance_id']}_{entry['agent']}_{backbone}_{model}.json"
    )

    if os.path.exists(output_file):
        print(f"[skip] {output_file} already exists.")
        return

    prompt = generate_prompt(entry)
    response = query_anthropic_claude(prompt, model=model, temperature=0.7)

    if response:
        result = {
            "instance_id": entry["instance_id"],
            "agent": entry["agent"],
            "difficulty": entry["difficulty"],
            "backbone": backbone,
            "judge_model": model,
            "agent_patch": entry["agent_patch"],
            "ground_truth_patch": entry["ground_truth_patch"],
            "response": response,
        }
        save_response(result, output_dir, model, backbone)
    else:
        print(f"[warn] No response for instance {entry['instance_id']} / agent {entry['agent']}")


def process_clones(
    filtered_results: list,
    model: str,
    output_dir: str,
    backbone: str,
    max_workers: int = 32,
    rate_limit_per_sec: float = 1.8,
):
    """
    Process entries concurrently with pacing.

    Args:
        filtered_results: List of entries to process
        model: LLM model to use as judge
        output_dir: Directory to save results
        backbone: Backbone identifier ("gpt4o" or "claude35")
        max_workers: Number of parallel workers
        rate_limit_per_sec: Rate limit for API calls
    """
    os.makedirs(output_dir, exist_ok=True)
    delay = 1.0 / max(rate_limit_per_sec, 0.01)
    tasks = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, entry in enumerate(filtered_results):
            print(f"Queueing entry {idx + 1}/{len(filtered_results)}: "
                  f"instance={entry['instance_id']} agent={entry['agent']}")
            future = executor.submit(process_entry, entry, output_dir, model, backbone)
            tasks.append(future)
            time.sleep(delay)

        for future in as_completed(tasks):
            try:
                future.result()
            except Exception as e:
                print(f"[error] Exception while processing an entry: {e}")


def main():
    # Get the directory where this script is located
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description="Clone detection with Claude 4 Sonnet as judge (backbone-controlled)."
    )
    parser.add_argument("config", type=str, help="Path to config.yml file.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Resolve paths relative to the script directory
    filtered_data_path = cfg["filtered_data_path"]
    if not os.path.isabs(filtered_data_path):
        filtered_data_path = os.path.join(SCRIPT_DIR, filtered_data_path)

    output_dir = cfg["output_dir"]
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(SCRIPT_DIR, output_dir)

    model = cfg["model"]
    backbone = cfg["backbone"]
    agents = cfg.get("agents")
    max_workers = int(cfg["max_workers"])
    rate_limit_per_sec = float(cfg["rate_limit_per_sec"])

    print(f"=" * 60)
    print(f"Clone Detection with Claude 4 Sonnet Judge")
    print(f"=" * 60)
    print(f"Backbone: {backbone}")
    print(f"Judge Model: {model}")
    print(f"Data Path: {filtered_data_path}")
    print(f"Output Dir: {output_dir}")
    print(f"=" * 60)

    filtered_data = load_and_filter_results_agent(filtered_data_path, agents=agents)

    if not filtered_data:
        print("No resolved instances found after filtering.")
        return

    print(f"Processing {len(filtered_data)} resolved instances...")
    process_clones(
        filtered_results=filtered_data,
        model=model,
        output_dir=output_dir,
        backbone=backbone,
        max_workers=max_workers,
        rate_limit_per_sec=rate_limit_per_sec,
    )

    print(f"\n[done] Clone detection complete for {backbone} backbone patches.")


if __name__ == "__main__":
    main()
