#!/bin/bash

# ================================================================================
# Samples x Temperature Grid Experiment
# ================================================================================
# Runs reproduction test generation with different combinations of:
#   - Samples: 15, 40
#   - Temperature: 0.2, 0.6, 1.0
# Total: 6 experiment configurations per issue
#
# Naming convention: reproduction_test_samples_temp_<TEMP>_<SAMPLES>_samples_sonnet

# Configuration
MODEL="claude-sonnet-4-20250514"
BACKEND="anthropic"
NUM_THREADS=10

# Parameter combinations
SAMPLES_LIST=(15 40)
TEMP_LIST=(0.2 0.6 1.0)

# Base paths
AGENTLESS_DIR="/Users/ic/Desktop/Agentless-repro-tests"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../../data"
ISSUES_FILE="$DATA_DIR/nebius-50-list.txt"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/samples_temp_grid.log"

# Parse arguments
# Supports:
#   - No args: process all issues from nebius-50-list.txt
#   - Single arg with commas: "issue1,issue2,issue3" [RUN_TESTS]
#   - Multiple args: issue1 issue2 issue3 [RUN_TESTS]
#   - Last arg can be "false" to disable test running

RUN_TESTS="true"
ISSUES=()

# Check if last argument is "false" or "true" (RUN_TESTS flag)
if [ $# -gt 0 ]; then
    LAST_ARG="${@: -1}"
    if [ "$LAST_ARG" = "false" ] || [ "$LAST_ARG" = "true" ]; then
        RUN_TESTS="$LAST_ARG"
        # Remove last argument from list
        set -- "${@:1:$(($#-1))}"
    fi
fi

# Parse issue list
if [ $# -eq 0 ]; then
    # No arguments - read all issues from file
    IFS=',' read -ra ISSUES < "$ISSUES_FILE"
    MODE="ALL"
elif [ $# -eq 1 ] && [[ "$1" == *","* ]]; then
    # Single argument with commas - split by comma
    IFS=',' read -ra ISSUES <<< "$1"
    MODE="MULTIPLE"
else
    # Multiple arguments or single issue
    ISSUES=("$@")
    if [ $# -eq 1 ]; then
        MODE="SINGLE"
    else
        MODE="MULTIPLE"
    fi
fi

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

# Log experiment start
log "========================================"
if [ "$MODE" = "ALL" ]; then
    log "Starting Samples x Temperature Grid Experiment (ALL NEBIUS 50)"
elif [ "$MODE" = "SINGLE" ]; then
    log "Starting Samples x Temperature Grid Experiment (SINGLE ISSUE)"
    log "Target ID: ${ISSUES[0]}"
else
    log "Starting Samples x Temperature Grid Experiment (MULTIPLE ISSUES)"
    log "Issues: ${ISSUES[*]}"
fi
log "Found ${#ISSUES[@]} issues to process"
log "Model: ${MODEL}"
log "Samples: ${SAMPLES_LIST[*]}"
log "Temperatures: ${TEMP_LIST[*]}"
log "Run tests: ${RUN_TESTS}"
log "========================================"

# Process each issue
for RAW_TARGET_ID in "${ISSUES[@]}"; do
    # Trim whitespace
    TARGET_ID=$(echo "$RAW_TARGET_ID" | xargs)

    log ""
    log "========================================"
    log "Processing Issue: ${TARGET_ID}"
    log "========================================"

    # Loop through all parameter combinations
    for NUM_SAMPLES in "${SAMPLES_LIST[@]}"; do
        for TEMP in "${TEMP_LIST[@]}"; do
            EXPERIMENT_NAME="reproduction_test_samples_temp_${TEMP}_${NUM_SAMPLES}_samples_sonnet"
            OUTPUT_FOLDER="results/${TARGET_ID}/${EXPERIMENT_NAME}"

            log ""
            log "----------------------------------------"
            log "Experiment: ${EXPERIMENT_NAME}"
            log "  Issue: ${TARGET_ID}, Samples: ${NUM_SAMPLES}, Temperature: ${TEMP}"
            log "----------------------------------------"

            # Check how many samples already exist
            EXISTING_COUNT=0
            for i in $(seq 0 $((NUM_SAMPLES - 1))); do
                if [ -f "${OUTPUT_FOLDER}/output_${i}_processed_reproduction_test.jsonl" ]; then
                    EXISTING_COUNT=$((EXISTING_COUNT + 1))
                fi
            done

            # Step 1: Generate reproduction tests (if any are missing)
            if [ "$EXISTING_COUNT" -eq "$NUM_SAMPLES" ]; then
                log "Skipping generation - all ${NUM_SAMPLES} samples already exist"
            elif [ "$EXISTING_COUNT" -gt 0 ]; then
                log "Step 1: Generating reproduction tests (${EXISTING_COUNT}/${NUM_SAMPLES} exist, generating missing)..."
                python3 agentless/test/generate_reproduction_tests.py \
                    --max_samples ${NUM_SAMPLES} \
                    --output_folder "${OUTPUT_FOLDER}" \
                    --target_id ${TARGET_ID} \
                    --model ${MODEL} \
                    --backend ${BACKEND} \
                    --temperature ${TEMP} \
                    --num_threads ${NUM_THREADS}

                if [ $? -eq 0 ]; then
                    log "Generation completed successfully"
                else
                    log "ERROR: Generation failed for ${EXPERIMENT_NAME}"
                fi
            else
                log "Step 1: Generating reproduction tests (starting fresh)..."
                python3 agentless/test/generate_reproduction_tests.py \
                    --max_samples ${NUM_SAMPLES} \
                    --output_folder "${OUTPUT_FOLDER}" \
                    --target_id ${TARGET_ID} \
                    --model ${MODEL} \
                    --backend ${BACKEND} \
                    --temperature ${TEMP} \
                    --num_threads ${NUM_THREADS}

                if [ $? -eq 0 ]; then
                    log "Generation completed successfully"
                else
                    log "ERROR: Generation failed for ${EXPERIMENT_NAME}"
                fi
            fi

            # Step 2: Run reproduction tests (if enabled)
            if [ "$RUN_TESTS" = "true" ]; then
                log "Step 2: Running reproduction tests..."
                SKIPPED_COUNT=0
                RAN_COUNT=0

                for i in $(seq 0 $((NUM_SAMPLES - 1))); do
                    RUN_ID="${TARGET_ID}_samples_temp_${TEMP}_${NUM_SAMPLES}_samples_sonnet_${i}"
                    TEST_JSONL="${OUTPUT_FOLDER}/output_${i}_processed_reproduction_test.jsonl"
                    VERIFIED_JSONL="${OUTPUT_FOLDER}/output_${i}_processed_reproduction_test_verified.jsonl"

                    # Skip if verified output already exists
                    if [ -f "$VERIFIED_JSONL" ]; then
                        SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
                        continue
                    fi

                    if [ -f "$TEST_JSONL" ]; then
                        log "  Running sample $i..."
                        python3 agentless/test/run_reproduction_tests.py \
                            --run_id="${RUN_ID}" \
                            --test_jsonl="${TEST_JSONL}" \
                            --num_workers=2 \
                            --testing
                        RAN_COUNT=$((RAN_COUNT + 1))
                    else
                        log "  WARNING: Missing test file for sample $i: ${TEST_JSONL}"
                    fi
                done

                if [ $SKIPPED_COUNT -gt 0 ]; then
                    log "Skipped ${SKIPPED_COUNT} samples (already verified)"
                fi
                log "Ran ${RAN_COUNT} new samples"
                log "Test execution completed for ${EXPERIMENT_NAME}"
            else
                log "Skipping test execution (RUN_TESTS=false)"
            fi

            log "Completed: ${EXPERIMENT_NAME}"
        done
    done

    log "Completed all experiments for: ${TARGET_ID}"
done

log ""
log "========================================"
log "Samples x Temperature Grid Experiment Complete!"
log "========================================"
