#!/bin/bash

# ================================================================================
# Default vs Localized Experiment Script
# ================================================================================
# Compares reproduction test generation with and without localization info.
# - Experiment A: Default (no localization)
# - Experiment B: Localized (with loc_merged_0-0_outputs.jsonl)

# Configuration
NUM_SAMPLES=30
TEMP=0.8
MODEL="claude-sonnet-4-20250514"
BACKEND="anthropic"
NUM_THREADS=6

# Base paths
AGENTLESS_DIR="/Users/ic/Desktop/Agentless-repro-tests"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../../data"
ISSUES_FILE="$DATA_DIR/nebius-50-list.txt"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/default_vs_localized.log"

# Parse arguments
TARGET_ID="${1:-}"
RUN_TESTS="${2:-true}"  # Set to "false" to skip running tests (only generate)
LOC_LEVELS="${3:-0-0}"  # Localization levels to run (e.g., "0-0" or "1-1,2-2,3-3" or "all")

# Create logs directory
mkdir -p "$LOG_DIR"

# Logging function
log() {
    local message="$1"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] $message" | tee -a "$LOG_FILE"
}

cd "${AGENTLESS_DIR}" || { echo "ERROR: Cannot cd to $AGENTLESS_DIR"; exit 1; }

# Set PYTHONPATH to include the Agentless repo
export PYTHONPATH="$AGENTLESS_DIR:$PYTHONPATH"

# Build list of issues to process
if [ -z "$TARGET_ID" ]; then
    # Read all issues from nebius-50-list.txt (comma-separated)
    IFS=',' read -ra ISSUES < "$ISSUES_FILE"
    log "========================================"
    log "Starting Default vs Localized Experiment (ALL NEBIUS 50)"
    log "Found ${#ISSUES[@]} issues to process"
    log "Model: ${MODEL}, Samples: ${NUM_SAMPLES}, Temp: ${TEMP}"
    log "Run tests: ${RUN_TESTS}"
    log "Localization levels: ${LOC_LEVELS}"
    log "========================================"
else
    ISSUES=("$TARGET_ID")
    log "========================================"
    log "Starting Default vs Localized Experiment (SINGLE ISSUE)"
    log "Target ID: ${TARGET_ID}"
    log "Model: ${MODEL}, Samples: ${NUM_SAMPLES}, Temp: ${TEMP}"
    log "Run tests: ${RUN_TESTS}"
    log "Localization levels: ${LOC_LEVELS}"
    log "========================================"
fi

# Parse localization levels
if [ "$LOC_LEVELS" = "all" ]; then
    LOC_ARRAY=("0-0" "1-1" "2-2" "3-3")
else
    IFS=',' read -ra LOC_ARRAY <<< "$LOC_LEVELS"
fi

# Process each issue
for RAW_TARGET_ID in "${ISSUES[@]}"; do
    # Trim whitespace
    TARGET_ID=$(echo "$RAW_TARGET_ID" | xargs)

    log ""
    log "========================================"
    log "Processing Issue: ${TARGET_ID}"
    log "========================================"

    # ================================================================================
    # Experiment A: Default Settings (No Localization Info)
    # ================================================================================
    DEFAULT_OUTPUT="results/${TARGET_ID}/reproduction_test_default_temp_${TEMP}_${NUM_SAMPLES}_samples"

    log ""
    log "--- Experiment A: Default (No Localization) ---"

    # Check how many samples already exist
    DEFAULT_EXISTING=0
    for i in $(seq 0 $((NUM_SAMPLES - 1))); do
        if [ -f "${DEFAULT_OUTPUT}/output_${i}_processed_reproduction_test.jsonl" ]; then
            DEFAULT_EXISTING=$((DEFAULT_EXISTING + 1))
        fi
    done

    if [ "$DEFAULT_EXISTING" -eq "$NUM_SAMPLES" ]; then
        log "Skipping generation - all ${NUM_SAMPLES} samples already exist"
    elif [ "$DEFAULT_EXISTING" -gt 0 ]; then
        log "Generating reproduction tests (default) - ${DEFAULT_EXISTING}/${NUM_SAMPLES} exist, generating missing..."
        python3 agentless/test/generate_reproduction_tests.py \
            --max_samples ${NUM_SAMPLES} \
            --output_folder "${DEFAULT_OUTPUT}" \
            --target_id ${TARGET_ID} \
            --model ${MODEL} \
            --backend ${BACKEND} \
            --temperature ${TEMP} \
            --num_threads ${NUM_THREADS}

        if [ $? -ne 0 ]; then
            log "ERROR: Generation failed for default experiment"
        else
            log "Generation completed"
        fi
    else
        log "Generating reproduction tests (default) - starting fresh..."
        python3 agentless/test/generate_reproduction_tests.py \
            --max_samples ${NUM_SAMPLES} \
            --output_folder "${DEFAULT_OUTPUT}" \
            --target_id ${TARGET_ID} \
            --model ${MODEL} \
            --backend ${BACKEND} \
            --temperature ${TEMP} \
            --num_threads ${NUM_THREADS}

        if [ $? -ne 0 ]; then
            log "ERROR: Generation failed for default experiment"
        else
            log "Generation completed"
        fi
    fi

    # Run tests for default experiment
    if [ "$RUN_TESTS" = "true" ]; then
        log "Running reproduction tests (default)..."
        SKIPPED=0
        RAN=0
        for i in $(seq 0 $((NUM_SAMPLES - 1))); do
            VERIFIED="${DEFAULT_OUTPUT}/output_${i}_processed_reproduction_test_verified.jsonl"
            TEST_JSONL="${DEFAULT_OUTPUT}/output_${i}_processed_reproduction_test.jsonl"

            if [ -f "$VERIFIED" ]; then
                SKIPPED=$((SKIPPED + 1))
                continue
            fi

            if [ -f "$TEST_JSONL" ]; then
                log "  Running sample $i..."
                python3 agentless/test/run_reproduction_tests.py \
                    --run_id="${TARGET_ID}_default_temp_${TEMP}_${NUM_SAMPLES}_samples_${i}" \
                    --test_jsonl="${TEST_JSONL}" \
                    --num_workers=2 \
                    --testing
                RAN=$((RAN + 1))
            fi
        done
        [ $SKIPPED -gt 0 ] && log "Skipped ${SKIPPED} samples (already verified)"
        log "Ran ${RAN} new samples"
    fi

    log "Experiment A complete for ${TARGET_ID}"

    # ================================================================================
    # Experiment B: Localized Settings (With Localization Info)
    # ================================================================================
    # Loop through each specified localization level
    for LOC_LEVEL in "${LOC_ARRAY[@]}"; do
        LOCALIZATION_FILE="results/swe-bench-verified/edit_location_individual_${TARGET_ID}/loc_merged_${LOC_LEVEL}_outputs.jsonl"

        if [ -f "$LOCALIZATION_FILE" ]; then
            LOCALIZED_OUTPUT="results/${TARGET_ID}/reproduction_test_localized_${LOC_LEVEL}_temp_${TEMP}_${NUM_SAMPLES}_samples"

            log ""
            log "--- Experiment B: Localized (With loc_merged_${LOC_LEVEL}) ---"

            # Check how many samples already exist
            LOCALIZED_EXISTING=0
            for i in $(seq 0 $((NUM_SAMPLES - 1))); do
                if [ -f "${LOCALIZED_OUTPUT}/output_${i}_processed_reproduction_test.jsonl" ]; then
                    LOCALIZED_EXISTING=$((LOCALIZED_EXISTING + 1))
                fi
            done

            if [ "$LOCALIZED_EXISTING" -eq "$NUM_SAMPLES" ]; then
                log "Skipping generation - all ${NUM_SAMPLES} samples already exist"
            elif [ "$LOCALIZED_EXISTING" -gt 0 ]; then
                log "Generating reproduction tests (localized ${LOC_LEVEL}) - ${LOCALIZED_EXISTING}/${NUM_SAMPLES} exist, generating missing..."
                python3 agentless/test/generate_reproduction_tests_refined.py \
                    --max_samples ${NUM_SAMPLES} \
                    --output_folder "${LOCALIZED_OUTPUT}" \
                    --target_id ${TARGET_ID} \
                    --model ${MODEL} \
                    --backend ${BACKEND} \
                    --temperature ${TEMP} \
                    --num_threads ${NUM_THREADS} \
                    --extra_info_file ${LOCALIZATION_FILE}

                if [ $? -ne 0 ]; then
                    log "ERROR: Generation failed for localized ${LOC_LEVEL} experiment"
                else
                    log "Generation completed for localized ${LOC_LEVEL}"
                fi
            else
                log "Generating reproduction tests (localized ${LOC_LEVEL}) - starting fresh..."
                python3 agentless/test/generate_reproduction_tests_refined.py \
                    --max_samples ${NUM_SAMPLES} \
                    --output_folder "${LOCALIZED_OUTPUT}" \
                    --target_id ${TARGET_ID} \
                    --model ${MODEL} \
                    --backend ${BACKEND} \
                    --temperature ${TEMP} \
                    --num_threads ${NUM_THREADS} \
                    --extra_info_file ${LOCALIZATION_FILE}

                if [ $? -ne 0 ]; then
                    log "ERROR: Generation failed for localized ${LOC_LEVEL} experiment"
                else
                    log "Generation completed for localized ${LOC_LEVEL}"
                fi
            fi

            # Run tests for localized experiment
            if [ "$RUN_TESTS" = "true" ]; then
                log "Running reproduction tests (localized ${LOC_LEVEL})..."
                SKIPPED=0
                RAN=0
                for i in $(seq 0 $((NUM_SAMPLES - 1))); do
                    VERIFIED="${LOCALIZED_OUTPUT}/output_${i}_processed_reproduction_test_verified.jsonl"
                    TEST_JSONL="${LOCALIZED_OUTPUT}/output_${i}_processed_reproduction_test.jsonl"

                    if [ -f "$VERIFIED" ]; then
                        SKIPPED=$((SKIPPED + 1))
                        continue
                    fi

                    if [ -f "$TEST_JSONL" ]; then
                        log "  Running sample $i..."
                        python3 agentless/test/run_reproduction_tests.py \
                            --run_id="${TARGET_ID}_localized_${LOC_LEVEL}_temp_${TEMP}_${NUM_SAMPLES}_samples_${i}" \
                            --test_jsonl="${TEST_JSONL}" \
                            --num_workers=2 \
                            --testing
                        RAN=$((RAN + 1))
                    fi
                done
                [ $SKIPPED -gt 0 ] && log "Skipped ${SKIPPED} samples (already verified)"
                log "Ran ${RAN} new samples"
            fi

            log "Experiment B (${LOC_LEVEL}) complete for ${TARGET_ID}"
        else
            log "WARNING: Localization file not found for ${LOC_LEVEL}: ${LOCALIZATION_FILE}"
        fi
    done

    log "All experiments complete for ${TARGET_ID}"
done

log ""
log "========================================"
log "Default vs Localized Experiment Complete!"
log "========================================"
