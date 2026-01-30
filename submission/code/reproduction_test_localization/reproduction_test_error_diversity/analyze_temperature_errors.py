#!/usr/bin/env python3
"""
Analyze error diversity across temperature settings in grid experiment.
Examines test_output.txt files to identify error patterns and how temperature affects them.
"""

import os
import re
from pathlib import Path
from collections import defaultdict, Counter
import json

def extract_error_type(test_output_text):
    """Extract error type/pattern from test output."""

    # Check if test passed
    if "Issue reproduced" in test_output_text:
        return "SUCCESS"

    # Common error patterns
    error_patterns = {
        "SYNTAX_ERROR": [
            r"SyntaxError:",
            r"invalid syntax",
            r"unexpected EOF",
        ],
        "IMPORT_ERROR": [
            r"ImportError:",
            r"ModuleNotFoundError:",
            r"cannot import name",
        ],
        "ATTRIBUTE_ERROR": [
            r"AttributeError:",
            r"has no attribute",
        ],
        "NAME_ERROR": [
            r"NameError:",
            r"name .* is not defined",
        ],
        "TYPE_ERROR": [
            r"TypeError:",
            r"takes .* positional argument",
            r"got an unexpected keyword argument",
        ],
        "VALUE_ERROR": [
            r"ValueError:",
        ],
        "INDENTATION_ERROR": [
            r"IndentationError:",
            r"expected an indented block",
            r"unexpected indent",
        ],
        "KEY_ERROR": [
            r"KeyError:",
        ],
        "INDEX_ERROR": [
            r"IndexError:",
            r"list index out of range",
        ],
        "ASSERTION_ERROR": [
            r"AssertionError:",
        ],
        "RUNTIME_ERROR": [
            r"RuntimeError:",
        ],
        "FILE_NOT_FOUND": [
            r"FileNotFoundError:",
            r"No such file or directory",
        ],
        "TEST_EXECUTION_FAILED": [
            r"FAILED",
            r"ERRORS",
            r"test.*failed",
        ],
        "PATCH_FAILED": [
            r"error: patch failed",
            r"error: corrupt patch",
            r"Checking patch.*error",
        ],
        "GIT_ERROR": [
            r"fatal: pathspec",
            r"git.*error:",
        ],
    }

    # Check each error pattern
    for error_type, patterns in error_patterns.items():
        for pattern in patterns:
            if re.search(pattern, test_output_text, re.IGNORECASE):
                return error_type

    # Check if issue was not reproduced
    if "Issue not reproduced" in test_output_text:
        return "NOT_REPRODUCED"

    # Check for timeout or other generic failures
    if "timeout" in test_output_text.lower():
        return "TIMEOUT"

    # Unknown error
    return "UNKNOWN_ERROR"

def analyze_temperature_errors(logs_dir, output_file=None):
    """Analyze error patterns across temperatures."""

    logs_path = Path(logs_dir)

    # Data structure: {issue: {temp: {sample_id: error_type}}}
    results = defaultdict(lambda: defaultdict(dict))

    # Temperature values
    temps = [0.2, 0.6, 1.0]
    sample_sizes = [15, 40]

    print("Scanning test output files...")

    # Scan all run evaluation directories
    for run_dir in logs_path.iterdir():
        if not run_dir.is_dir():
            continue

        dir_name = run_dir.name

        # Match pattern: {issue}_samples_temp_{temp}_{samples}_samples_sonnet_{sample_id}
        match = re.match(
            r"(.+?)_samples_temp_([\d.]+)_(\d+)_samples_sonnet_(\d+)",
            dir_name
        )

        if not match:
            continue

        issue, temp_str, samples_str, sample_id = match.groups()
        temp = float(temp_str)
        samples = int(samples_str)
        sample_id = int(sample_id)

        # Only process grid experiment temperatures
        if temp not in temps or samples not in sample_sizes:
            continue

        # Find test_output.txt
        test_output_path = run_dir / "test" / issue / "test_output.txt"

        if not test_output_path.exists():
            continue

        try:
            with open(test_output_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            error_type = extract_error_type(content)
            results[issue][(temp, samples)][sample_id] = error_type

        except Exception as e:
            print(f"Error reading {test_output_path}: {e}")

    # Compute statistics
    print("\n" + "="*80)
    print("ERROR DIVERSITY ANALYSIS BY TEMPERATURE")
    print("="*80)

    # Overall statistics by temperature
    temp_error_counts = {temp: Counter() for temp in temps}
    temp_sample_counts = {temp: 0 for temp in temps}

    for issue, temp_data in results.items():
        for (temp, samples), sample_errors in temp_data.items():
            temp_sample_counts[temp] += len(sample_errors)
            for error_type in sample_errors.values():
                temp_error_counts[temp][error_type] += 1

    # Print overall statistics
    print("\n## Overall Error Distribution by Temperature\n")

    for temp in sorted(temps):
        total = temp_sample_counts[temp]
        if total == 0:
            continue

        print(f"\n### Temperature = {temp}")
        print(f"Total samples analyzed: {total}\n")

        error_dist = temp_error_counts[temp]

        # Sort by frequency
        for error_type, count in error_dist.most_common():
            pct = (count / total) * 100
            print(f"  {error_type:25s}: {count:4d} ({pct:5.1f}%)")

    # Compare error diversity across temperatures
    print("\n" + "="*80)
    print("## Error Type Comparison Across Temperatures")
    print("="*80 + "\n")

    # Get all unique error types
    all_error_types = set()
    for temp_counter in temp_error_counts.values():
        all_error_types.update(temp_counter.keys())

    # Print comparison table
    print(f"{'Error Type':<25s} | " + " | ".join([f"T={t:3.1f}" for t in sorted(temps)]) + " |")
    print("-" * 80)

    for error_type in sorted(all_error_types):
        row = f"{error_type:<25s} |"
        for temp in sorted(temps):
            count = temp_error_counts[temp][error_type]
            total = temp_sample_counts[temp]
            pct = (count / total * 100) if total > 0 else 0
            row += f" {count:3d} ({pct:4.1f}%) |"
        print(row)

    # Analyze per-issue diversity
    print("\n" + "="*80)
    print("## Issues with Temperature-Sensitive Error Patterns")
    print("="*80 + "\n")

    interesting_issues = []

    for issue, temp_data in results.items():
        # Get error distributions for each temperature
        temp_distributions = {}

        for (temp, samples), sample_errors in temp_data.items():
            if not sample_errors:
                continue
            error_counter = Counter(sample_errors.values())
            temp_distributions[temp] = error_counter

        # Check if error patterns differ across temperatures
        if len(temp_distributions) >= 2:
            # Compare unique error types across temperatures
            error_sets = {temp: set(dist.keys()) for temp, dist in temp_distributions.items()}

            # Find if there are temperature-specific errors
            all_errors = set()
            for errors in error_sets.values():
                all_errors.update(errors)

            # Check for diversity
            has_diversity = False
            for temp1 in temp_distributions:
                for temp2 in temp_distributions:
                    if temp1 < temp2:
                        if error_sets[temp1] != error_sets[temp2]:
                            has_diversity = True
                            break

            if has_diversity:
                interesting_issues.append((issue, temp_distributions))

    # Print interesting issues (limit to top 10)
    for issue, temp_distributions in interesting_issues[:10]:
        print(f"\n### {issue}")
        for temp in sorted(temp_distributions.keys()):
            dist = temp_distributions[temp]
            total = sum(dist.values())
            print(f"  T={temp}: ", end="")
            error_summary = ", ".join([f"{err}:{cnt}" for err, cnt in dist.most_common()])
            print(f"{error_summary} (total: {total})")

    if len(interesting_issues) > 10:
        print(f"\n... and {len(interesting_issues) - 10} more issues with temperature-sensitive patterns")

    # Save detailed results to JSON if requested
    if output_file:
        output_data = {
            "temperature_statistics": {
                str(temp): {
                    "total_samples": temp_sample_counts[temp],
                    "error_distribution": dict(temp_error_counts[temp])
                }
                for temp in temps
            },
            "issue_details": {
                issue: {
                    f"temp_{temp}_samples_{samples}": {
                        str(sample_id): error_type
                        for sample_id, error_type in sample_errors.items()
                    }
                    for (temp, samples), sample_errors in temp_data.items()
                }
                for issue, temp_data in results.items()
            }
        }

        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"\n\nDetailed results saved to: {output_file}")

    return results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze temperature effects on error patterns")
    parser.add_argument(
        "--logs_dir",
        type=str,
        default="/Users/ic/Desktop/Agentless-repro-tests/logs/run_evaluation",
        help="Path to run_evaluation logs directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Optional JSON file to save detailed results"
    )

    args = parser.parse_args()

    # Save output in the same directory as this script
    output_path = None
    if args.output:
        script_dir = Path(__file__).parent
        output_path = script_dir / args.output if not Path(args.output).is_absolute() else args.output
        output_path = str(output_path)

    analyze_temperature_errors(args.logs_dir, output_path)
