#!/usr/bin/env python3
"""
Analyze SWE-bench trajectory files to determine if issues were successfully reproduced.
Uses Claude Sonnet 4 to analyze the reproducer attempts and their outcomes.
"""

import json
import os
import re
import argparse
from pathlib import Path
from typing import Optional
import anthropic


MAX_CONTEXT_CHARS = 480000  # ~145k tokens, leaving room for prompt/response (Sonnet max: 200k)


def prepare_trajectory_context(trajectory: list[dict]) -> tuple[list[dict], dict]:
    """
    Prepare the full trajectory for LLM analysis, truncating only if necessary
    to fit within context limits. Returns the context and truncation info.
    """
    truncation_info = {
        "trajectory_truncated": False,
        "steps_included": len(trajectory),
        "steps_total": len(trajectory),
        "fields_truncated": []
    }

    # Include all steps with full content
    context = []
    for i, step in enumerate(trajectory):
        context.append({
            "step": i + 1,
            "action": step.get("action", ""),
            "thought": step.get("thought", ""),
            "observation": step.get("observation", ""),
        })

    # Check if it fits - if so, return as-is
    if len(json.dumps(context)) <= MAX_CONTEXT_CHARS:
        return context, truncation_info

    # Too large - progressively truncate until it fits
    obs_limit = 10000
    action_limit = 5000

    while len(json.dumps(context)) > MAX_CONTEXT_CHARS and obs_limit >= 1000:
        if "observation" not in truncation_info["fields_truncated"]:
            truncation_info["fields_truncated"].append("observation")

        context = []
        for i, step in enumerate(trajectory):
            obs = step.get("observation", "")
            if len(obs) > obs_limit:
                obs = obs[:obs_limit] + "\n... [TRUNCATED]"
            action = step.get("action", "")
            if len(action) > action_limit:
                if "action" not in truncation_info["fields_truncated"]:
                    truncation_info["fields_truncated"].append("action")
                action = action[:action_limit] + "\n... [TRUNCATED]"
            context.append({
                "step": i + 1,
                "action": action,
                "thought": step.get("thought", ""),
                "observation": obs,
            })

        obs_limit = int(obs_limit * 0.7)
        action_limit = int(action_limit * 0.7)

    if len(json.dumps(context)) <= MAX_CONTEXT_CHARS:
        return context, truncation_info

    # Still too large - need to drop steps from the middle, keep start and end
    truncation_info["trajectory_truncated"] = True
    if "steps" not in truncation_info["fields_truncated"]:
        truncation_info["fields_truncated"].append("steps")

    # Keep first 40% and last 40% of steps
    n_steps = len(trajectory)
    keep_start = int(n_steps * 0.4)
    keep_end = int(n_steps * 0.4)

    context = []
    for i, step in enumerate(trajectory):
        if i < keep_start or i >= (n_steps - keep_end):
            action = step.get("action", "")
            if len(action) > 2000:
                action = action[:2000] + "\n... [TRUNCATED]"
            obs = step.get("observation", "")
            if len(obs) > 2000:
                obs = obs[:2000] + "\n... [TRUNCATED]"
            context.append({
                "step": i + 1,
                "action": action,
                "thought": step.get("thought", ""),
                "observation": obs,
            })
        elif i == keep_start:
            context.append({
                "step": "...",
                "action": f"[{n_steps - keep_start - keep_end} STEPS OMITTED]",
                "thought": "",
                "observation": "",
            })

    truncation_info["steps_included"] = keep_start + keep_end
    return context, truncation_info


def analyze_with_llm(client: anthropic.Anthropic, traj_id: str, trajectory_context: list[dict]) -> dict:
    """
    Use Claude Sonnet 4 to analyze if the issue was successfully reproduced
    and if the fix was verified against the reproducer.
    """
    context_str = json.dumps(trajectory_context, indent=2)

    prompt = f"""Analyze this SWE-bench trajectory to determine if the agent attempted to reproduce the reported bug/issue, whether they succeeded, and whether their fix actually resolved the issue.

Trajectory ID: {traj_id}

The trajectory shows the agent's actions, thoughts, and observations while working on a bug fix.

Full trajectory:
{context_str}

Based on the trajectory, answer these questions:

1. issue_reproducer_attempted (true/false): Did the agent attempt to create a reproducer script or test file to demonstrate the bug?

2. issue_reproduced (true/false): Did the observations/output confirm the bug was triggered (showing the expected error or incorrect behavior)?

3. fix_verified_against_reproducer (true/false): After making code changes, did the agent re-run the reproducer AND did the output show the bug was actually fixed?
   - Set to TRUE only if: the agent re-ran the reproducer AND the output confirms the fix worked (bug no longer occurs, correct behavior observed)
   - Set to FALSE if: the agent didn't re-run the reproducer, OR they re-ran it but the bug still persisted, OR the verification was inconclusive

CRITICAL: The boolean values MUST be consistent with your reasoning. If your reasoning indicates the fix was incomplete or the issue still persists, then fix_verified_against_reproducer MUST be false.

IMPORTANT: You must respond with ONLY a valid JSON object, no other text. Do not include any explanation outside the JSON.

{{"issue_reproducer_attempted": true or false, "issue_reproduced": true or false, "fix_verified_against_reproducer": true or false, "confidence": "high" or "medium" or "low", "reasoning": "brief explanation"}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}]
        )
    except anthropic.BadRequestError as e:
        if "prompt is too long" in str(e):
            return {
                "issue_reproducer_attempted": None,
                "issue_reproduced": None,
                "fix_verified_against_reproducer": None,
                "confidence": "low",
                "reasoning": f"Trajectory too long for analysis: {str(e)[:100]}"
            }
        raise

    response_text = response.content[0].text.strip()

    # Parse the JSON response
    try:
        # Handle potential markdown code blocks
        if "```" in response_text:
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()

        result = json.loads(response_text)
        return result
    except json.JSONDecodeError:
        # Try to extract JSON from the response if it contains other text
        json_match = re.search(r'\{[^{}]*"issue_reproducer_attempted"[^{}]*"fix_verified_against_reproducer"[^{}]*\}', response_text)
        if not json_match:
            json_match = re.search(r'\{[^{}]*"issue_reproducer_attempted"[^{}]*\}', response_text)
        if json_match:
            try:
                result = json.loads(json_match.group())
                return result
            except json.JSONDecodeError:
                pass

        return {
            "issue_reproducer_attempted": None,
            "issue_reproduced": None,
            "fix_verified_against_reproducer": None,
            "confidence": "low",
            "reasoning": f"Failed to parse LLM response: {response_text[:200]}"
        }


def process_trajectory_file(filepath: Path, client: anthropic.Anthropic) -> dict:
    """Process a single trajectory file and return the analysis result."""
    traj_id = filepath.stem

    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        return {
            "traj_id": traj_id,
            "issue_reproducer_attempted": None,
            "issue_reproduced": None,
            "fix_verified_against_reproducer": None,
            "confidence": "low",
            "reasoning": f"Failed to read file: {str(e)}",
            "error": True
        }

    trajectory = data.get("trajectory", [])
    if not trajectory:
        return {
            "traj_id": traj_id,
            "issue_reproducer_attempted": None,
            "issue_reproduced": None,
            "fix_verified_against_reproducer": None,
            "confidence": "low",
            "reasoning": "No trajectory data found",
            "error": True
        }

    # Prepare full trajectory context
    trajectory_context, truncation_info = prepare_trajectory_context(trajectory)

    # Analyze with LLM
    result = analyze_with_llm(client, traj_id, trajectory_context)
    result["traj_id"] = traj_id
    result["truncation_info"] = truncation_info

    return result


def main():
    parser = argparse.ArgumentParser(description="Analyze SWE-bench trajectories for issue reproduction")
    parser.add_argument("--data-dir", type=str, default="/Users/ic/Desktop/all_traj_data",
                        help="Base directory containing trajectory data")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["20240620_sweagent_claude3.5sonnet", "20240728_sweagent_gpt4o"],
                        help="Model directories to analyze")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results (default: ./data/reproducer_analysis/)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of trajectories to process per model")
    parser.add_argument("--verbose", action="store_true", help="Print progress")

    args = parser.parse_args()

    # Default output directory relative to script location (in data/ subfolder)
    if args.output_dir is None:
        script_dir = Path(__file__).parent
        args.output_dir = script_dir / "data" / "reproducer_analysis"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = anthropic.Anthropic()

    for model_dir in args.models:
        trajs_path = Path(args.data_dir) / model_dir / "trajs"

        if not trajs_path.exists():
            print(f"Warning: {trajs_path} does not exist, skipping")
            continue

        # Create model-specific output directory
        model_output_dir = output_dir / model_dir
        model_output_dir.mkdir(parents=True, exist_ok=True)

        traj_files = list(trajs_path.glob("*.traj"))
        if args.limit:
            traj_files = traj_files[:args.limit]

        # Skip already processed files
        existing = set(f.stem for f in model_output_dir.glob("*.json"))
        traj_files = [f for f in traj_files if f.stem not in existing]

        print(f"\nProcessing {len(traj_files)} trajectories from {model_dir} ({len(existing)} already done)...")

        # Load existing results for summary stats
        model_results = []
        for existing_file in model_output_dir.glob("*.json"):
            with open(existing_file) as f:
                model_results.append(json.load(f))
        for i, traj_file in enumerate(traj_files):
            if args.verbose:
                print(f"  [{i+1}/{len(traj_files)}] {traj_file.name}")

            result = process_trajectory_file(traj_file, client)
            model_results.append(result)

            # Save individual result
            result_path = model_output_dir / f"{result['traj_id']}.json"
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2)

            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(traj_files)}")

        # Summary stats
        attempted = sum(1 for r in model_results if r.get("issue_reproducer_attempted") is True)
        not_attempted = sum(1 for r in model_results if r.get("issue_reproducer_attempted") is False)
        reproduced = sum(1 for r in model_results if r.get("issue_reproduced") is True)
        not_reproduced = sum(1 for r in model_results if r.get("issue_reproduced") is False)
        fix_verified = sum(1 for r in model_results if r.get("fix_verified_against_reproducer") is True)
        fix_not_verified = sum(1 for r in model_results if r.get("fix_verified_against_reproducer") is False)
        unknown = sum(1 for r in model_results if r.get("issue_reproduced") is None)
        truncated = sum(1 for r in model_results if r.get("truncation_info", {}).get("trajectory_truncated") is True)

        print(f"\n{model_dir} Summary:")
        print(f"  Reproducer attempted: {attempted}")
        print(f"  Reproducer not attempted: {not_attempted}")
        print(f"  Issue reproduced: {reproduced}")
        print(f"  Issue not reproduced: {not_reproduced}")
        print(f"  Fix verified against reproducer: {fix_verified}")
        print(f"  Fix not verified against reproducer: {fix_not_verified}")
        print(f"  Unknown: {unknown}")
        print(f"  Trajectories truncated: {truncated}")

    print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
