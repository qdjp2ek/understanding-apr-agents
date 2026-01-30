# Reproduction Test Error Diversity Analysis

This folder contains scripts for analyzing how temperature affects error diversity in reproduction test generation.

## Scripts

**Note**: All output files are saved in the same directory as the scripts unless an absolute path is provided.

### 1. `analyze_temperature_errors.py`
**Purpose**: Analyze overall error distribution across temperatures

**Usage**:
```bash
python3 analyze_temperature_errors.py [--logs_dir PATH] [--output FILE]
```

**Output**: Shows error type distribution (SUCCESS, IMPORT_ERROR, etc.) aggregated across all issues at each temperature.

---

### 2. `analyze_error_diversity_per_issue.py`
**Purpose**: Analyze error diversity within each issue across temperatures

**Usage**:
```bash
python3 analyze_error_diversity_per_issue.py [--logs_dir PATH] [--output FILE]
```

**Key Features**:
- Counts unique error types per issue at each temperature
- Identifies issues with increasing/decreasing diversity
- Generates detailed JSON with sample-by-sample error classifications
- **Splits results by sample size** (15 vs 40 samples)

**Output JSON Structure**:
```json
{
  "issues": {
    "django__django-11265": {
      "temp_0.2_samples_15": {
        "samples": [
          {"sample_id": 0, "error_type": "SUCCESS"},
          {"sample_id": 1, "error_type": "ATTRIBUTE_ERROR"},
          ...
        ],
        "error_counts": {"SUCCESS": 11, "ATTRIBUTE_ERROR": 4},
        "unique_error_types": 2,
        "total_samples": 15
      },
      "temp_0.2_samples_40": { ... },
      ...
    }
  }
}
```

**Default Output**: `error_diversity_split_samples.json` (saved in the same directory as the script)

---

### 3. `analyze_40_samples_temp_diversity.py`
**Purpose**: Focus on 40-sample experiments to analyze diversity patterns

**Usage**:
```bash
python3 analyze_40_samples_temp_diversity.py [JSON_FILE] [--output FILE]
```

**Default Input**: `error_diversity_split_samples.json`
**Default Output**: `40_samples_diversity_analysis.txt` (saved in the same directory as the script)

**Key Metrics**:
- Average error diversity by temperature (T=0.2, 0.6, 1.0)
- Issues with monotonic diversity increase
- Issues with stable diversity
- Distribution of diversity values

**Note**: Output is automatically saved to a text file and also printed to stdout.

---

## Error Types Classified

| Error Type | Description |
|------------|-------------|
| **SUCCESS** | "Issue reproduced" - test successfully demonstrated the bug |
| **NOT_REPRODUCED** | "Issue resolved" or "Issue not reproduced" - test failed to demonstrate bug |
| **OTHER_ISSUES** | "Other issues" - unexpected behavior (not the target bug) |
| **FILE_NOT_FOUND** | FileNotFoundError or "No such file or directory" |
| **IMPORT_ERROR** | ImportError, ModuleNotFoundError |
| **ATTRIBUTE_ERROR** | AttributeError |
| **TEST_EXECUTION_FAILED** | FAILED, ERRORS, test failures |
| **KEY_ERROR** | KeyError |
| **TYPE_ERROR** | TypeError |
| **SYNTAX_ERROR** | SyntaxError |
| **DOCKER_ISSUE** | Docker/infrastructure failure - test generated but couldn't execute |

### Note on Docker Issues

**matplotlib__matplotlib-20826** experienced Docker image build failures during test execution. All samples for this issue are classified as `DOCKER_ISSUE`. The test generation completed successfully (verified JSONL files exist), but test execution failed due to missing Docker environment image:
```
docker.errors.ImageNotFound: No such image: sweb.env.arm64.e958786629b532c32249d9:latest
```

This is an infrastructure issue, not related to the test generation or temperature settings.

---

## Key Findings

### Temperature Effects (40-sample experiments):
- **T=0.2**: 2.10 unique error types (average)
- **T=0.6**: 2.48 unique error types (+18%)
- **T=1.0**: 2.75 unique error types (+31% vs T=0.2)

### Pattern Distribution:
- **29.2%** of issues: Success ↓ AND Diversity ↑ (exploration-exploitation trade-off)
- **6.2%** of issues: Success ↑ AND Diversity ↑ (best case!)
- **8.3%** of issues: Success stable at 0% but Diversity ↑
- **35.4%** of issues: Both metrics stable (temperature-insensitive)

### Interpretation:
Higher temperature acts as an **exploration-exploitation knob**:
- Lower temp (0.2): More deterministic, higher success, less diversity
- Higher temp (1.0): More exploration, lower success, more diverse failures

---

## Example Workflow

1. **Generate error diversity data**:
```bash
cd submission/code/reproduction_test_localization/reproduction_test_error_diversity
python3 analyze_error_diversity_per_issue.py \
    --logs_dir /path/to/Agentless-repro-tests/logs/run_evaluation \
    --output error_diversity_split_samples.json
```
Output will be saved in the current directory.

2. **Analyze 40-sample patterns**:
```bash
python3 analyze_40_samples_temp_diversity.py error_diversity_split_samples.json
```
Output will be saved to `40_samples_diversity_analysis.txt` in the current directory.

3. **View overall temperature effects**:
```bash
python3 analyze_temperature_errors.py \
    --logs_dir /path/to/Agentless-repro-tests/logs/run_evaluation
```

---

## Data Files

### `error_diversity_split_samples.json`
Main output file containing:
- 50 issues analyzed
- 8,073 samples total
- Error classifications split by:
  - Temperature (0.2, 0.6, 1.0)
  - Sample size (15, 40)
  - Individual sample IDs (0-14 or 0-39)

**Location**: Saved in the same directory as the analysis scripts
**File size**: ~800 KB

### `40_samples_diversity_analysis.txt`
Summary analysis of 40-sample experiments:
- 49 issues analyzed (django__django-11333 excluded due to missing T=0.2 data)
- Average diversity by temperature
- Diversity patterns (monotonic increase, stable, etc.)
- Detailed issue breakdowns

**Location**: Saved in the same directory as the analysis scripts
**File size**: ~5 KB

### `temperature_error_distribution.json`
Overall error distribution data:
- Aggregated error counts by temperature
- Temperature-sensitive error patterns
- Issue-level breakdowns

**Location**: Saved in the same directory as the analysis scripts
**File size**: ~246 KB

---

## Requirements

- Python 3.6+
- Standard library only (no external dependencies)
- Input: Test output logs from Agentless reproduction test runs
