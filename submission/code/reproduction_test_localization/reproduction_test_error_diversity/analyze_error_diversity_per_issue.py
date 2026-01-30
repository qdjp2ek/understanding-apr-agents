#!/usr/bin/env python3
"""
Analyze error diversity within the same issue across different temperatures.
Does higher temperature lead to more diverse error types for the same issue?
"""

import os
import re
from pathlib import Path
from collections import defaultdict, Counter
import statistics

def extract_error_type(test_output_text):
    """Extract error type/pattern from test output."""

    # Check if test passed (successfully reproduced the bug)
    if "Issue reproduced" in test_output_text:
        return "SUCCESS"

    # Check if issue was resolved or not reproduced (test failed to reproduce bug)
    if "Issue resolved" in test_output_text or "Issue not reproduced" in test_output_text:
        return "NOT_REPRODUCED"

    # Check for "Other issues" - test script encountered unexpected behavior
    if "Other issues" in test_output_text:
        return "OTHER_ISSUES"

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

    # Check for timeout or other generic failures
    if "timeout" in test_output_text.lower():
        return "TIMEOUT"

    # Unknown error
    return "UNKNOWN_ERROR"

def analyze_diversity_per_issue(logs_dir, output_file="error_diversity_per_issue_detailed.json"):
    """Analyze error diversity within each issue across temperatures."""

    logs_path = Path(logs_dir)

    # Derive results directory from logs directory
    # logs_dir is typically: .../Agentless-repro-tests/logs/run_evaluation
    # results_dir is:        .../Agentless-repro-tests/results
    agentless_root = logs_path.parent.parent
    results_dir = agentless_root / "results"

    # Data structure: {issue: {(temp, samples): [error_types]}}
    results = defaultdict(lambda: defaultdict(list))

    # Temperature values
    temps = [0.2, 0.6, 1.0]
    sample_sizes = [15, 40]

    print("Scanning test output files...\n")
    print(f"Logs directory: {logs_path}")
    print(f"Results directory: {results_dir}\n")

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

        # Only process grid experiment temperatures
        if temp not in temps or samples not in sample_sizes:
            continue

        # Find test_output.txt
        test_output_path = run_dir / "test" / issue / "test_output.txt"

        if not test_output_path.exists():
            # Fallback: Check if verified file exists in results directory
            # If Docker build failed but test was generated, treat as DOCKER_ISSUE
            verified_path = results_dir / issue / f"reproduction_test_samples_temp_{temp}_{samples}_samples_sonnet" / f"output_{sample_id}_processed_reproduction_test_verified.jsonl"

            if verified_path.exists():
                # Test was generated and verified but no test_output.txt (Docker/infrastructure failure)
                # Known issue: matplotlib__matplotlib-20826 had Docker image build failure
                results[issue][(temp, samples)].append("DOCKER_ISSUE")
            continue

        try:
            with open(test_output_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            error_type = extract_error_type(content)
            results[issue][(temp, samples)].append(error_type)

        except Exception as e:
            print(f"Error reading {test_output_path}: {e}")

    # Calculate diversity metrics
    print("="*80)
    print("ERROR DIVERSITY PER ISSUE ACROSS TEMPERATURES")
    print("="*80)
    print("\nMetric: Number of unique error types per temperature for each issue\n")

    # Compute diversity for each issue
    issue_diversity = {}

    for issue, temp_data in results.items():
        diversity = {}
        # Aggregate across sample sizes for diversity comparison
        for temp in temps:
            all_errors = []
            for samples in sample_sizes:
                if (temp, samples) in temp_data:
                    all_errors.extend(temp_data[(temp, samples)])

            if all_errors:
                unique_errors = set(all_errors)
                diversity[temp] = len(unique_errors)
            else:
                diversity[temp] = 0

        issue_diversity[issue] = diversity

    # Filter to issues that have data for all temperatures
    complete_issues = {
        issue: div
        for issue, div in issue_diversity.items()
        if all(div.get(t, 0) > 0 for t in temps)
    }

    print(f"Analyzing {len(complete_issues)} issues with data across all temperatures\n")

    # Statistics: Average diversity per temperature
    temp_diversities = {temp: [] for temp in temps}

    for issue, diversity in complete_issues.items():
        for temp in temps:
            temp_diversities[temp].append(diversity[temp])

    print("## Average Error Type Diversity by Temperature\n")
    for temp in sorted(temps):
        avg = statistics.mean(temp_diversities[temp])
        std = statistics.stdev(temp_diversities[temp]) if len(temp_diversities[temp]) > 1 else 0
        print(f"Temperature {temp}: {avg:.2f} ± {std:.2f} unique error types (avg across {len(temp_diversities[temp])} issues)")

    # Count issues where diversity increases with temperature
    print("\n" + "="*80)
    print("## Temperature Effect on Diversity\n")

    diversity_increases = 0
    diversity_decreases = 0
    diversity_same = 0

    for issue, diversity in complete_issues.items():
        # Compare T=0.2 vs T=1.0
        if diversity[1.0] > diversity[0.2]:
            diversity_increases += 1
        elif diversity[1.0] < diversity[0.2]:
            diversity_decreases += 1
        else:
            diversity_same += 1

    total = len(complete_issues)
    print(f"T=1.0 has MORE diversity than T=0.2:  {diversity_increases} issues ({diversity_increases/total*100:.1f}%)")
    print(f"T=1.0 has LESS diversity than T=0.2:  {diversity_decreases} issues ({diversity_decreases/total*100:.1f}%)")
    print(f"T=1.0 has SAME diversity as T=0.2:    {diversity_same} issues ({diversity_same/total*100:.1f}%)")

    # Show issues with increasing diversity
    print("\n" + "="*80)
    print("## Issues with Increasing Diversity at Higher Temperature")
    print("="*80)
    print("\n(Showing issues where T=1.0 has more error types than T=0.2)\n")

    increasing_issues = [
        (issue, div)
        for issue, div in complete_issues.items()
        if div[1.0] > div[0.2]
    ]

    # Sort by diversity increase
    increasing_issues.sort(key=lambda x: x[1][1.0] - x[1][0.2], reverse=True)

    for issue, diversity in increasing_issues[:20]:
        print(f"\n### {issue}")
        print(f"  T=0.2: {diversity[0.2]} types  |  T=0.6: {diversity[0.6]} types  |  T=1.0: {diversity[1.0]} types")

        # Show actual error distributions by sample size
        if issue in results:
            for temp in sorted(temps):
                for samples in sorted(sample_sizes):
                    key = (temp, samples)
                    if key in results[issue]:
                        error_counter = Counter(results[issue][key])
                        errors = ", ".join([f"{err}:{cnt}" for err, cnt in error_counter.most_common()])
                        print(f"    T={temp} s={samples}: {errors}")

    if len(increasing_issues) > 20:
        print(f"\n... and {len(increasing_issues) - 20} more issues")

    # Show issues with decreasing diversity
    print("\n" + "="*80)
    print("## Issues with Decreasing Diversity at Higher Temperature")
    print("="*80)
    print("\n(Showing issues where T=0.2 has more error types than T=1.0)\n")

    decreasing_issues = [
        (issue, div)
        for issue, div in complete_issues.items()
        if div[0.2] > div[1.0]
    ]

    # Sort by diversity decrease
    decreasing_issues.sort(key=lambda x: x[1][0.2] - x[1][1.0], reverse=True)

    for issue, diversity in decreasing_issues[:15]:
        print(f"\n### {issue}")
        print(f"  T=0.2: {diversity[0.2]} types  |  T=0.6: {diversity[0.6]} types  |  T=1.0: {diversity[1.0]} types")

        # Show actual error distributions by sample size
        if issue in results:
            for temp in sorted(temps):
                for samples in sorted(sample_sizes):
                    key = (temp, samples)
                    if key in results[issue]:
                        error_counter = Counter(results[issue][key])
                        errors = ", ".join([f"{err}:{cnt}" for err, cnt in error_counter.most_common()])
                        print(f"    T={temp} s={samples}: {errors}")

    if len(decreasing_issues) > 15:
        print(f"\n... and {len(decreasing_issues) - 15} more issues")

    # Save detailed error data to JSON
    output_data = {
        "summary": {
            "total_issues_analyzed": len(complete_issues),
            "average_diversity_by_temperature": {
                str(temp): {
                    "mean": statistics.mean(temp_diversities[temp]),
                    "stdev": statistics.stdev(temp_diversities[temp]) if len(temp_diversities[temp]) > 1 else 0
                }
                for temp in temps
            },
            "diversity_comparison": {
                "increased_at_high_temp": diversity_increases,
                "decreased_at_high_temp": diversity_decreases,
                "same": diversity_same
            }
        },
        "issues": {}
    }

    for issue, temp_data in results.items():
        output_data["issues"][issue] = {}

        for temp in temps:
            for samples in sample_sizes:
                key = (temp, samples)
                if key not in temp_data:
                    continue

                # Store all errors for this temperature and sample size
                errors_list = temp_data[key]
                error_counter = Counter(errors_list)

                # Create detailed sample-by-sample breakdown
                samples_detail = []
                for sample_idx, error_type in enumerate(errors_list):
                    samples_detail.append({
                        "sample_id": sample_idx,
                        "error_type": error_type
                    })

                output_data["issues"][issue][f"temp_{temp}_samples_{samples}"] = {
                    "samples": samples_detail,
                    "error_counts": dict(error_counter),
                    "unique_error_types": len(error_counter),
                    "total_samples": len(errors_list)
                }

    with open(output_file, 'w') as f:
        import json
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Detailed error data saved to: {output_file}")
    print(f"{'='*80}\n")

    return issue_diversity

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze error diversity within issues across temperatures")
    parser.add_argument(
        "--logs_dir",
        type=str,
        default="/Users/ic/Desktop/Agentless-repro-tests/logs/run_evaluation",
        help="Path to run_evaluation logs directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="error_diversity_per_issue_detailed.json",
        help="Output JSON file for detailed error data"
    )

    args = parser.parse_args()

    # Save output in the same directory as this script
    script_dir = Path(__file__).parent
    output_path = script_dir / args.output if not Path(args.output).is_absolute() else args.output

    analyze_diversity_per_issue(args.logs_dir, str(output_path))
