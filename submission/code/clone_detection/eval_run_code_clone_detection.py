import os
import re
import json
import glob
import yaml
import argparse
from typing import Any, Dict, Tuple, Optional

def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)

def save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[ok] wrote: {path}")

def strip_code_fences(s: str) -> str:
    s = s.strip()
    fence_pat = r"^\s*```(?:json)?\s*(.*?)\s*```\s*$"
    m = re.match(fence_pat, s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s

def try_parse_json_object(text: str) -> Optional[dict]:
    clean = strip_code_fences(text)
    try:
        return json.loads(clean)
    except Exception:
        pass

    start_idx = clean.find("{")
    end_idx = clean.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None

    candidate = clean[start_idx : end_idx + 1]

    for cut in range(len(candidate), 1, -1):
        try:
            return json.loads(candidate[:cut])
        except Exception:
            continue
    return None

def extract_prediction_fields(response_text: str) -> Tuple[Optional[str], Optional[bool], Optional[dict]]:
    parsed = try_parse_json_object(response_text or "")
    if not parsed or not isinstance(parsed, dict):
        return None, None, None

    # Be tolerant on key casing
    def get_key(d: Dict[str, Any], name: str):
        for k, v in d.items():
            if k.lower() == name.lower():
                return v
        return None

    classification = get_key(parsed, "classification")
    is_clone = get_key(parsed, "is_clone")

    if classification is not None:
        classification = str(classification)

    if isinstance(is_clone, str):
        lower = is_clone.lower().strip()
        if lower in ("true", "yes", "y", "1"):
            is_clone = True
        elif lower in ("false", "no", "n", "0"):
            is_clone = False
        else:
            is_clone = None

    return classification, is_clone, parsed

def find_result_files(output_dir: str) -> list:
    pat = os.path.join(output_dir, "*.json")
    return glob.glob(pat)

def choose_file_per_key(files: list, strategy: str = "newest") -> list:
    by_key: Dict[Tuple[str, str], str] = {}
    mtimes: Dict[str, float] = {}

    for fp in files:
        try:
            data = load_json(fp)
            instance_id = data.get("instance_id")
            agent = data.get("agent")
            if not instance_id or not agent:
                continue
            key = (instance_id, agent)

            if strategy == "newest":
                mtime = os.path.getmtime(fp)
                if key not in by_key or mtime > mtimes[by_key[key]]:
                    by_key[key] = fp
                    mtimes[fp] = mtime
            else:  # "first"
                if key not in by_key:
                    by_key[key] = fp
        except Exception as e:
            print(f"[warn] skipping unreadable file {fp}: {e}")

    return list(by_key.values())


def augment_results_with_predictions(filtered_data_path: str, output_dir: str, save_path: Optional[str], dedupe_strategy: str = "newest"):
    root = load_json(filtered_data_path)

    all_files = find_result_files(output_dir)
    chosen_files = choose_file_per_key(all_files, strategy=dedupe_strategy)

    pred_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for fp in chosen_files:
        try:
            payload = load_json(fp)
        except Exception as e:
            print(f"[warn] could not load prediction file {fp}: {e}")
            continue

        instance_id = payload.get("instance_id")
        agent = payload.get("agent")
        response_text = payload.get("response")
        if not instance_id or not agent:
            print(f"[warn] missing instance_id/agent in {fp}; skipping")
            continue

        classification, is_clone, parsed_json = extract_prediction_fields(response_text if isinstance(response_text, str) else json.dumps(response_text))

        pred_map[(instance_id, agent)] = {
            "classification": classification,
            "is_clone": is_clone,
            "raw_response": response_text,
            "parsed_response": parsed_json,  
            "source_file": fp,
        }

    amended = root  

    for difficulty, instances in amended.items():
        if not isinstance(instances, dict):
            continue
        for instance_id, agents_block in instances.items():
            if not isinstance(agents_block, dict):
                continue
            for agent_name, data in agents_block.items():
                key = (instance_id, agent_name)
                pred = pred_map.get(key)
                if pred:
                    data["prediction"] = {
                        "classification": pred["classification"],
                        "is_clone": pred["is_clone"],
                        "source_file": pred["source_file"],
                        "parsed_response": pred["parsed_response"],
                    }

    if not save_path:
        base, ext = os.path.splitext(os.path.abspath(filtered_data_path))
        save_path = f"{base}__with_predictions{ext or '.json'}"

    save_json(amended, save_path)

def main():
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONs and amend the original results with classifications.")
    parser.add_argument("config", type=str, help="Path to eval_config.yml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    filtered_data_path = cfg.get("filtered_data_path")
    output_dir = cfg.get("output_dir")
    save_path = cfg.get("save_path")
    dedupe_strategy = cfg.get("dedupe_strategy", "newest")

    if not filtered_data_path or not output_dir:
        raise SystemExit("Config must include 'filtered_data_path' and 'output_dir'.")

    augment_results_with_predictions(
        filtered_data_path=filtered_data_path,
        output_dir=output_dir,
        save_path=save_path,
        dedupe_strategy=dedupe_strategy,
    )

if __name__ == "__main__":
    main()
