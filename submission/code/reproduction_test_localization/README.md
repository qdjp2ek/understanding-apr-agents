# Reproduction Test Localization Experiments

This directory contains scripts for running reproduction test experiments comparing different configurations.

## Prerequisites

1. **Virtual Environment**: Activate the venv before running any scripts:
   ```bash
   source /Users/ic/Desktop/automated-program-repair-agents/venv/bin/activate
   ```

2. **API Key**: Set your Anthropic API key:
   ```bash
   export ANTHROPIC_API_KEY=your-api-key
   ```

3. **Agentless Repository**: Scripts expect Agentless at `/Users/ic/Desktop/Agentless-repro-tests`

---

## Experiment 1: Samples x Temperature Grid

Tests reproduction test generation across different parameter combinations:
- **Samples**: 15, 40
- **Temperature**: 0.2, 0.6, 1.0
- **Total**: 6 configurations per issue

### Steps

1. **Run for a single issue**:
   ```bash
   ./run_samples_temp_grid_experiment.sh django__django-16642
   ```

2. **Run for all Nebius 50 issues**:
   ```bash
   ./run_samples_temp_grid_experiment.sh
   ```

3. **Generate only (skip test execution)**:
   ```bash
   ./run_samples_temp_grid_experiment.sh django__django-16642 false
   ```

### Output Structure
```
results/<issue_id>/
├── reproduction_test_samples_temp_0.2_15_samples_sonnet/
├── reproduction_test_samples_temp_0.6_15_samples_sonnet/
├── reproduction_test_samples_temp_1.0_15_samples_sonnet/
├── reproduction_test_samples_temp_0.2_40_samples_sonnet/
├── reproduction_test_samples_temp_0.6_40_samples_sonnet/
└── reproduction_test_samples_temp_1.0_40_samples_sonnet/
```

Each folder contains:
- `output_N_processed_reproduction_test.jsonl` - Generated tests
- `output_N_processed_reproduction_test_verified.jsonl` - Test results

### Skip Logic
- Skips generation if `output_<last>_processed_reproduction_test.jsonl` exists
- Skips test execution if `*_verified.jsonl` exists for that sample

---

## Experiment 2: Default vs Localized

Compares reproduction test generation with and without localization information from Agentless.

### Prerequisites

**Run localization pipeline first** to generate the `loc_merged_0-0_outputs.jsonl` files:

```bash
./run_localization_pipeline.sh /Users/ic/Desktop/Agentless-repro-tests [optional_single_issue_id]
```

### Localization Pipeline Steps

The pipeline runs 7 steps for each issue:

| Step | Name | Description |
|------|------|-------------|
| 1 | File-Level Localization | Identifies candidate files |
| 2 | Irrelevant Filtering | Filters out irrelevant files |
| 3 | Embedding Retrieval | Uses embeddings to find relevant code |
| 4 | Combine Localization | Merges file-level results |
| 5 | Related Elements | Finds related classes/functions |
| 6 | Fine-Grain Line-Level | Identifies specific lines |
| 7 | Merge | Creates final `loc_merged_X-X_outputs.jsonl` |

### Localization Output
```
results/swe-bench-verified/edit_location_individual_<issue_id>/
├── loc_merged_0-0_outputs.jsonl  <-- Used by localized experiment
├── loc_merged_1-1_outputs.jsonl
├── loc_merged_2-2_outputs.jsonl
└── loc_merged_3-3_outputs.jsonl
```

### Running Default vs Localized Experiment

After localization completes:

```bash
./run_default_vs_localized_experiment.sh
```

Edit the script to change `TARGET_ID` for different issues.

### Experiment Structure

- **Experiment A (Default)**: Uses `generate_reproduction_tests.py` without localization
- **Experiment B (Localized)**: Uses `generate_reproduction_tests_refined.py` with `--extra_info_file` pointing to localization results

---

## Log Files

All logs are stored in `logs/`:

| File | Description |
|------|-------------|
| `localization_pipeline.log` | Main localization pipeline log |
| `samples_temp_grid.log` | Grid experiment log |
| `<issue_id>.log` | Per-issue localization logs |
| `errors.log` | Aggregated error log |

---

## Troubleshooting

### Metadata length error in retrieval
If you see "Metadata length (X) is longer than chunk size", increase `--chunk_size` in the localization pipeline (default: 16384).

### Combine step fails with IndexError
This happens when an issue is missing from `retrieve_locs.jsonl`. Run retrieval (Step 3) manually for that issue with a larger chunk size.

### Output file already exists
Delete the existing output file or the script will skip that step.

---

## Data Files

- `../../data/nebius-50-list.txt` - Comma-separated list of 50 Nebius issue IDs
