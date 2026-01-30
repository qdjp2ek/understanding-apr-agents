#!/bin/bash

# Configuration
MODEL="claude-sonnet-4-20250514"
BACKEND="anthropic"
NUM_THREADS=10
TOP_N=3
NUM_SAMPLES=4
TEMPERATURE=0.8

# Agentless repository path (set this to your Agentless repo location)
# Can also be passed as first argument: ./run_localization_pipeline.sh /path/to/Agentless [single_issue_id]
AGENTLESS_REPO="${1:-$AGENTLESS_REPO}"
SINGLE_ISSUE="${2:-}"

if [ -z "$AGENTLESS_REPO" ]; then
    echo "ERROR: Agentless repository path not set."
    echo "Usage: $0 /path/to/Agentless [single_issue_id]"
    echo "   or: export AGENTLESS_REPO=/path/to/Agentless && $0"
    echo ""
    echo "Examples:"
    echo "   $0 /path/to/Agentless                           # Run for all issues in nebius-50-list.txt"
    echo "   $0 /path/to/Agentless sympy__sympy-15017        # Run for single issue only"
    exit 1
fi

if [ ! -d "$AGENTLESS_REPO/agentless" ]; then
    echo "ERROR: Invalid Agentless repo path. Directory '$AGENTLESS_REPO/agentless' not found."
    exit 1
fi

# Set PYTHONPATH to include the Agentless repo
export PYTHONPATH="$AGENTLESS_REPO:$PYTHONPATH"

# Check for required API key
if [ -z "$ANTHROPIC_API_KEY" ]; then
    echo "ERROR: ANTHROPIC_API_KEY environment variable is not set."
    echo "Please set it before running: export ANTHROPIC_API_KEY=your-api-key"
    exit 1
fi

# Read the nebius-50-list.txt file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../../data"
ISSUES_FILE="$DATA_DIR/nebius-50-list.txt"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/localization_pipeline.log"
ERROR_LOG="$LOG_DIR/errors.log"

# Create logs directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Logging function
log() {
    local message="$1"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] $message" | tee -a "$LOG_FILE"
}

log_step() {
    local target_id="$1"
    local step_num="$2"
    local step_name="$3"
    local status="$4"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] [$target_id] Step $step_num ($step_name): $status" | tee -a "$LOG_FILE"

    # Also log to per-issue log file
    local issue_log="$LOG_DIR/${target_id}.log"
    echo "[$timestamp] Step $step_num ($step_name): $status" >> "$issue_log"
}

log_error() {
    local target_id="$1"
    local step_num="$2"
    local step_name="$3"
    local error_file="$4"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    local issue_log="$LOG_DIR/${target_id}.log"

    # Log error header
    echo "[$timestamp] [$target_id] Step $step_num ($step_name) ERROR OUTPUT:" | tee -a "$LOG_FILE" "$ERROR_LOG"

    # Log error content (last 50 lines)
    if [ -f "$error_file" ] && [ -s "$error_file" ]; then
        echo "--- BEGIN ERROR ---" | tee -a "$LOG_FILE" "$ERROR_LOG" "$issue_log"
        tail -50 "$error_file" | tee -a "$LOG_FILE" "$ERROR_LOG" "$issue_log"
        echo "--- END ERROR ---" | tee -a "$LOG_FILE" "$ERROR_LOG" "$issue_log"
    fi
}

# Function to run a step and capture errors
run_step() {
    local target_id="$1"
    local step_num="$2"
    local step_name="$3"
    shift 3
    local cmd="$@"

    local error_file=$(mktemp)

    log_step "$target_id" "$step_num" "$step_name" "STARTED"

    # Run command, capture stderr
    eval "$cmd" 2>"$error_file"
    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log_step "$target_id" "$step_num" "$step_name" "COMPLETED"
    else
        log_step "$target_id" "$step_num" "$step_name" "FAILED (exit code: $exit_code)"
        log_error "$target_id" "$step_num" "$step_name" "$error_file"
    fi

    rm -f "$error_file"
    return $exit_code
}

# Read issues - either single issue or from file
if [ -n "$SINGLE_ISSUE" ]; then
    ISSUES=("$SINGLE_ISSUE")
    log "=========================================="
    log "Starting localization pipeline (SINGLE ISSUE MODE)"
    log "Agentless repo: $AGENTLESS_REPO"
    log "Target issue: $SINGLE_ISSUE"
    log "Using model: $MODEL"
    log "Backend: $BACKEND"
    log "=========================================="
else
    # Read issues from file (comma-separated)
    IFS=',' read -ra ISSUES < "$ISSUES_FILE"
    log "=========================================="
    log "Starting localization pipeline"
    log "Agentless repo: $AGENTLESS_REPO"
    log "Found ${#ISSUES[@]} issues to process"
    log "Using model: $MODEL"
    log "Backend: $BACKEND"
    log "=========================================="
fi

# Change to Agentless repo directory
cd "$AGENTLESS_REPO" || { log "ERROR: Failed to change to Agentless directory"; exit 1; }

for TARGET_ID in "${ISSUES[@]}"; do
    # Trim whitespace
    TARGET_ID=$(echo "$TARGET_ID" | xargs)

    # Skip if final output already exists
    FINAL_OUTPUT="results/swe-bench-verified/edit_location_individual_${TARGET_ID}/loc_merged_3-3_outputs.jsonl"
    if [ -f "$FINAL_OUTPUT" ]; then
        log "Skipping $TARGET_ID - already completed (found $FINAL_OUTPUT)"
        continue
    fi

    log ""
    log "=========================================="
    log "Processing: $TARGET_ID"
    log "=========================================="

    # Step 1: File-Level Localization
    run_step "$TARGET_ID" 1 "File-Level Localization" \
        "python agentless/fl/localize.py --file_level \
            --output_folder results/swe-bench-verified/file_level \
            --num_threads $NUM_THREADS \
            --skip_existing \
            --target_id=$TARGET_ID \
            --model $MODEL \
            --backend $BACKEND"

    # Step 2: File-Level Localization with Irrelevant Filtering
    run_step "$TARGET_ID" 2 "File-Level Irrelevant Filtering" \
        "python agentless/fl/localize.py --file_level \
            --output_folder results/swe-bench-verified/file_level_irrelevant \
            --num_threads $NUM_THREADS \
            --skip_existing \
            --target_id=$TARGET_ID \
            --irrelevant \
            --model $MODEL \
            --backend $BACKEND"

    # Step 3: Embedding Retrieval
    # Note: Using chunk_size 16384 to prevent "Metadata length longer than chunk size" errors
    # Some repos (sympy) have very large metadata (up to 9000+ chars)
    run_step "$TARGET_ID" 3 "Embedding Retrieval" \
        "python agentless/fl/retrieve.py --index_type simple \
            --filter_type given_files \
            --filter_file results/swe-bench-verified/file_level_irrelevant/loc_outputs.jsonl \
            --output_folder results/swe-bench-verified/retrievel_embedding \
            --persist_dir embedding/swe-bench_simple \
            --num_threads $NUM_THREADS \
            --chunk_size 16384 \
            --target_id=$TARGET_ID"

    # Step 4: Combine Localization Results
    run_step "$TARGET_ID" 4 "Combine Localization" \
        "python agentless/fl/combine.py \
            --retrieval_loc_file results/swe-bench-verified/retrievel_embedding/retrieve_locs.jsonl \
            --model_loc_file results/swe-bench-verified/file_level/loc_outputs.jsonl \
            --top_n $TOP_N \
            --output_folder results/swe-bench-verified/file_level_combined_${TARGET_ID}"

    # Step 5: Related Elements Localization
    run_step "$TARGET_ID" 5 "Related Elements Localization" \
        "python agentless/fl/localize.py --related_level \
            --output_folder results/swe-bench-verified/related_elements_${TARGET_ID} \
            --top_n $TOP_N \
            --compress_assign \
            --compress \
            --start_file results/swe-bench-verified/file_level_combined_${TARGET_ID}/combined_locs.jsonl \
            --num_threads $NUM_THREADS \
            --skip_existing \
            --target_id=$TARGET_ID \
            --model $MODEL \
            --backend $BACKEND"

    # Step 6: Fine-Grain Line-Level Localization
    run_step "$TARGET_ID" 6 "Fine-Grain Line-Level Localization" \
        "python agentless/fl/localize.py --fine_grain_line_level \
            --output_folder results/swe-bench-verified/edit_location_samples_${TARGET_ID} \
            --top_n $TOP_N \
            --compress \
            --temperature $TEMPERATURE \
            --num_samples $NUM_SAMPLES \
            --start_file results/swe-bench-verified/related_elements_${TARGET_ID}/loc_outputs.jsonl \
            --num_threads $NUM_THREADS \
            --skip_existing \
            --target_id=$TARGET_ID \
            --model $MODEL \
            --backend $BACKEND"

    # Step 7: Merge Localization Results
    run_step "$TARGET_ID" 7 "Merge Localization" \
        "python agentless/fl/localize.py --merge \
            --output_folder results/swe-bench-verified/edit_location_individual_${TARGET_ID} \
            --top_n $TOP_N \
            --num_samples $NUM_SAMPLES \
            --start_file results/swe-bench-verified/edit_location_samples_${TARGET_ID}/loc_outputs.jsonl \
            --model $MODEL \
            --backend $BACKEND \
            --target_id=$TARGET_ID"

    log "Completed all steps for: $TARGET_ID"
done

log ""
log "=========================================="
log "All issues processed!"
log "=========================================="
