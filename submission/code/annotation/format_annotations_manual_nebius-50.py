import sys
import yaml
import pandas as pd
from pathlib import Path


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_and_combine_csvs(csv_paths):
    """
    Load all CSVs listed in the config and combine them into one DataFrame.
    Prints the number of records in each CSV and normalizes column names.
    """
    dfs = []
    total_rows = 0

    print("\n--- Loading CSVs ---")
    for path in csv_paths:
        p = Path(path)
        if not p.exists():
            print(f"Warning: {path} not found, skipping.")
            continue
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print(f"Error reading {path}: {e}")
            continue

        # Normalize column names (trim spaces)
        df.columns = [c.strip() for c in df.columns]

        num_rows = len(df)
        total_rows += num_rows
        print(f"{path}: {num_rows} records")
        dfs.append(df)

    if not dfs:
        raise ValueError("No valid CSV files found to combine.")

    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"Total combined rows: {len(combined_df)} from {len(dfs)} files\n")
    return combined_df


def save_json(df, path):
    """Save a DataFrame to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", indent=2)
    print(f"Saved JSON to {path} ({len(df)} records)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python csv_to_json_converter.py <config.yml>")
        sys.exit(1)

    # Load config file
    config_path = sys.argv[1]
    config = load_config(config_path)

    # Load and combine CSVs
    df = load_and_combine_csvs(config["input_csvs"])

    # Ensure required columns exist
    required_cols = [
        "instance_id",
        "agent_id",
        "resolved",
        "patch_difference",
        "agent_patch",
        "ground_truth_patch",
    ]
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in CSVs; filling with empty strings.")
            df[col] = ""

    # Remove rows where patch_difference is empty or null
    before = len(df)
    df = df[df["patch_difference"].notna() & (df["patch_difference"].astype(str).str.strip() != "")]
    after = len(df)
    print(f"Removed {before - after} entries with empty patch_difference. {after} rows remain.\n")

    # Prepare outputs
    df_full = df[
        [
            "instance_id",
            "agent_id",
            "resolved",
            "patch_difference",
            "agent_patch",
            "ground_truth_patch",
        ]
    ]
    df_reduced = df[
        [
            "instance_id",
            "agent_id",
            "resolved",
            "patch_difference",
        ]
    ]

    # Save JSON outputs
    print("--- Saving JSON Outputs ---")
    save_json(df_full, config["save_json_full"])
    save_json(df_reduced, config["save_json_reduced"])
    print("\nDone.")


if __name__ == "__main__":
    main()
