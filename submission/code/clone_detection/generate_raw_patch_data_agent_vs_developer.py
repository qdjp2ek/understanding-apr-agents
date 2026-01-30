import os
import json
import pandas as pd
import yaml
from collections import defaultdict
import argparse


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main(config):
    parquet_file = config["parquet_file"]
    models = config["models"]
    base_path = config["base_path"]
    output_file = config["output_file"]

    df = pd.read_parquet(parquet_file, engine="pyarrow")

    results = defaultdict(lambda: defaultdict(dict))

    for _, row in df.iterrows():
        instance_id = row["instance_id"]
        difficulty = row["difficulty"]
        raw_patch = row.get("patch", "")

        for agent in models:
            report_path = os.path.join(base_path, agent, "logs", instance_id, "report.json")
            patch_path = os.path.join(base_path, agent, "logs", instance_id, "patch.diff")

            resolved = None
            agent_patch = ""

            if os.path.exists(report_path):
                try:
                    with open(report_path, "r") as f:
                        report_data = json.load(f)
                    resolved = report_data.get(instance_id, {}).get("resolved", None)
                except Exception as e:
                    print(f"Error reading {report_path}: {e}")

            if os.path.exists(patch_path):
                try:
                    with open(patch_path, "r") as f:
                        agent_patch = f.read()
                except Exception as e:
                    print(f"Error reading {patch_path}: {e}")

            results[difficulty][instance_id][agent] = {
                "resolved": resolved,
                "agent_patch": agent_patch,
                "ground_truth_patch": raw_patch
            }

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process experiment logs with config.yml")
    parser.add_argument("config", type=str, help="Path to config.yml file")
    args = parser.parse_args()

    config = load_config(args.config)
    main(config)
