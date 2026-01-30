import yaml
import json
import random
from collections import defaultdict
from pathlib import Path

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

def flatten_issues(raw_data):
    flat = {}
    for time_bucket, issues in raw_data.items():
        for issue_id, runs in issues.items():
            flat[issue_id] = runs
    return flat

def split_issues_randomly(verified_issues, sizes=(16, 16, 18)):
    shuffled = verified_issues[:]
    random.shuffle(shuffled)
    return shuffled[:sizes[0]], shuffled[sizes[0]:sizes[0]+sizes[1]], shuffled[sizes[0]+sizes[1]:]

def assign_to_annotators(verified_50, raw_data, agents):
    issue_map = flatten_issues(raw_data)
    split1, split2, split3 = split_issues_randomly(verified_50)
    annotator_map = {
        "annotator_1": split1,
        "annotator_2": split2,
        "annotator_3": split3
    }

    final_split = defaultdict(dict)

    for annotator, issues in annotator_map.items():
        for issue in issues:
            if issue not in issue_map:
                continue
            for agent in agents:
                for agent_key, patch_data in issue_map[issue].items():
                    if agent in agent_key:
                        if issue not in final_split[annotator]:
                            final_split[annotator][issue] = {}
                        final_split[annotator][issue][agent_key] = patch_data
    return final_split

def main(config_path):
    config = load_yaml(config_path)

    raw_patches = load_json(config["raw_patches_json"])
    verified_50 = config["verified_50"]
    agents = config["agents"]
    save_path = config["save_split"]

    final_result = assign_to_annotators(verified_50, raw_patches, agents)
    save_json(save_path, final_result)

    print(f"Split completed and saved to: {save_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python split_issues.py <path_to_config.yml>")
    else:
        main(sys.argv[1])
