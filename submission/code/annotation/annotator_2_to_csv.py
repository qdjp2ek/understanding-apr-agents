import json
import csv
import yaml
import os
import sys

def csv_to_json(csv_path: str, json_path: str):
    """Convert CSV → JSON (annotator_2 structured)."""
    result_json = {"annotator_2": {}}

    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            instance_id = row.get("instance_id")
            agent_id = row.get("agent_id")
            if not instance_id or not agent_id:
                continue

            resolved = str(row.get("resolved", "false")).strip().lower() == "true"
            agent_patch = row.get("agent_patch", "")
            ground_truth_patch = row.get("ground_truth_patch", "")
            patch_difference = row.get("patch_difference", None)

            if instance_id not in result_json["annotator_2"]:
                result_json["annotator_2"][instance_id] = {}

            result_json["annotator_2"][instance_id][agent_id] = {
                "resolved": resolved,
                "agent_patch": agent_patch,
                "ground_truth_patch": ground_truth_patch,
                "patch_difference": patch_difference,
            }

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=4)
    print(f"✅ Converted CSV → JSON: {json_path}")


def json_to_csv(json_path: str, csv_path: str):
    """Convert JSON (annotator_2 structure) → flat CSV."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    annotator_data = data.get("annotator_2", {})
    rows = []

    for instance_id, agents in annotator_data.items():
        for agent_id, details in agents.items():
            rows.append({
                "instance_id": instance_id,
                "agent_id": agent_id,
                "resolved": details.get("resolved", False),
                "agent_patch": details.get("agent_patch", ""),
                "ground_truth_patch": details.get("ground_truth_patch", ""),
                "patch_difference": details.get("patch_difference", None),
            })

    if not rows:
        print("⚠️ No data found in annotator_2 structure.")
        return

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"✅ Converted JSON → CSV: {csv_path}")


def run_from_config(config_path: str):
    """Read conversion settings from YAML config."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    input_path = config["input"]["path"]
    output_path = config["output"]["path"]

    input_ext = os.path.splitext(input_path)[1].lower()
    output_ext = os.path.splitext(output_path)[1].lower()

    if input_ext == ".csv" and output_ext == ".json":
        csv_to_json(input_path, output_path)
    elif input_ext == ".json" and output_ext == ".csv":
        json_to_csv(input_path, output_path)
    else:
        raise ValueError(
            f"❌ Unsupported conversion type: {input_ext} → {output_ext}. "
            "Supported: CSV→JSON or JSON→CSV."
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Usage: python annotator2_converter.py <config.yml>")
        sys.exit(1)

    config_path = sys.argv[1]
    run_from_config(config_path)
