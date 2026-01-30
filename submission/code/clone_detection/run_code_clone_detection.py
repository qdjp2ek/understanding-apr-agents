import os
import json
import time
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import yaml
import anthropic 
import litellm
import openai


VERTEX_AI_CREDENTIAL = ""  # Overridden by config 


def load_config(path: str) -> dict:
    """
    Load YAML configuration.
    Required keys:
      - filtered_data_path
      - model
      - output_dir
      - agents (list) [can be empty or omitted to include all]
    Optional:
      - max_workers (int)
      - rate_limit_per_sec (float)
      - vertex_ai_credential (str)
    """
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    required = ["filtered_data_path", "model", "output_dir"]
    for key in required:
        if key not in cfg or cfg[key] is None:
            raise ValueError(f"Missing required config key: '{key}'")

    # None => include all
    if "agents" in cfg and cfg["agents"] is not None:
        if not isinstance(cfg["agents"], list):
            raise ValueError("Config key 'agents' must be a list (or omit/empty to include all).")
    else:
        cfg["agents"] = None  

    cfg.setdefault("max_workers", 32)
    cfg.setdefault("rate_limit_per_sec", 1.8)  # approx one task every 0.55s
    cfg.setdefault("vertex_ai_credential", "")

    return cfg

def load_and_filter_results_agent(json_file, agents=None):
    """
    Load evaluation results and filter for resolved instances by specific agents.
    If agents is None, include all resolved agents.
    """
    with open(json_file, "r") as f:
        results = json.load(f)

    filtered_results = []
    for difficulty, instances in results.items():
        for instance_id, agent_runs in instances.items():
            for agent_name, data in agent_runs.items():
                if data.get("resolved") is True and (agents is None or agent_name in agents):
                    filtered_results.append(
                        {
                            "instance_id": instance_id,
                            "agent": agent_name,
                            "agent_patch": data.get("agent_patch", {}),
                            "ground_truth_patch": data.get("ground_truth_patch", {}),
                        }
                    )
    return filtered_results


def save_response(result, output_dir, model):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(
        output_dir, f"clone_detection_result_{result['instance_id']}_{result['agent']}_{model}.json"
    )

    if os.path.exists(output_file):
        print(f"[skip] {output_file} already exists.")
        return

    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)
    print(f"[ok]   Saved: {output_file}")


def query_anthropic_claude(prompt, model="claude-3-haiku-20240307", temperature=0.7, max_tokens=5000, logger=None):
    """
    Query Anthropic Claude models using the Messages API.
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
        if logger:
            logger.error("Anthropic query failed", exc_info=True)
        else:
            print(f"Anthropic query failed: {e}")
        return None


def generate_prompt(data):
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
{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": true, "classification": "type-2", "reasoning": "These code samples are type-1 clones because.."}} 
{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": true, "classification": "type-3", "reasoning": "These code samples are type-1 clones because.."}} 

or

{{"explanation": "The code in code sample 1 does ..., while the code in code sample 2 does ..." "is_clone": false, "classification": "N/A", "reasoning": "These code samples are not clones because.."}} 
"""

def process_entry(entry, output_dir, model):
    prompt = generate_prompt(entry)

    output_file = os.path.join(
        output_dir, f"clone_detection_result_{entry['instance_id']}_{entry['agent']}_{model}.json"
    )
    if os.path.exists(output_file):
        print(f"[skip] {output_file} already exists.")
        return

    response = query_anthropic_claude(prompt, model=model, temperature=0.7)
    if response:
        result = {
            "instance_id": entry["instance_id"],
            "agent": entry["agent"],
            "agent_patch": entry["agent_patch"],
            "ground_truth_patch": entry["ground_truth_patch"],
            "response": response,
        }
        save_response(result, output_dir, model)
    else:
        print(f"[warn] No response for instance {entry['instance_id']} / agent {entry['agent']}")


def process_clones(filtered_results, model, output_dir, max_workers=32, rate_limit_per_sec=1.8):
    """
    Process entries concurrently with pacing.
    rate_limit_per_sec approx how many tasks per second to launch (not strict API rate limit).
    """
    os.makedirs(output_dir, exist_ok=True)

    delay = 1.0 / max(rate_limit_per_sec, 0.01)
    tasks = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, entry in enumerate(filtered_results):
            print(f"Queueing entry {idx+1}/{len(filtered_results)}: instance={entry['instance_id']} agent={entry['agent']}")
            future = executor.submit(process_entry, entry, output_dir, model)
            tasks.append(future)
            time.sleep(delay)  

        for future in as_completed(tasks):
            try:
                future.result()
            except Exception as e:
                print(f"[error] Exception while processing an entry: {e}")

def main():
    parser = argparse.ArgumentParser(description="Clone detection runner (YAML-configured).")
    parser.add_argument("config", type=str, help="Path to config.yml file.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    global VERTEX_AI_CREDENTIAL
    VERTEX_AI_CREDENTIAL = cfg.get("vertex_ai_credential", "")

    filtered_data_path = cfg["filtered_data_path"]
    model = cfg["model"]
    output_dir = cfg["output_dir"]
    agents = cfg["agents"]
    max_workers = int(cfg["max_workers"])
    rate_limit_per_sec = float(cfg["rate_limit_per_sec"])

    filtered_data = load_and_filter_results_agent(filtered_data_path, agents=agents)

    if not filtered_data:
        print("No resolved instances found after filtering.")
        return

    print(f"Processing {len(filtered_data)} resolved instances...")
    process_clones(
        filtered_results=filtered_data,
        model=model,
        output_dir=output_dir,
        max_workers=max_workers,
        rate_limit_per_sec=rate_limit_per_sec,
    )


if __name__ == "__main__":
    main()
