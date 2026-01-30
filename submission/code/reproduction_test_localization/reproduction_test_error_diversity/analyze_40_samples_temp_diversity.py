#!/usr/bin/env python3
"""
Analyze how error diversity changes with temperature for 40-sample experiments.
Focus: Compare diversity at T=0.2, T=0.6, T=1.0 for samples=40 only.
"""

import json
import statistics
from collections import Counter

def analyze_40_samples_diversity(json_file):
    """Analyze diversity changes across temperatures for 40-sample experiments."""

    with open(json_file, 'r') as f:
        data = json.load(f)

    temps = [0.2, 0.6, 1.0]

    # Collect diversity data and success rates for 40-sample experiments
    issue_diversity = {}
    issue_success_rates = {}
    incomplete_issues = {}

    for issue, configs in data['issues'].items():
        diversity = {}
        success_rates = {}

        for temp in temps:
            key = f"temp_{temp}_samples_40"
            if key in configs:
                diversity[temp] = configs[key]['unique_error_types']
                # Calculate success rate
                error_counts = configs[key]['error_counts']
                total_samples = configs[key]['total_samples']
                success_count = error_counts.get('SUCCESS', 0)
                success_rates[temp] = (success_count / total_samples * 100) if total_samples > 0 else 0

        # Include all issues, track which are incomplete
        if len(diversity) > 0:
            issue_diversity[issue] = diversity
            issue_success_rates[issue] = success_rates
            if len(diversity) < 3:
                incomplete_issues[issue] = {
                    'diversity': diversity,
                    'success_rates': success_rates,
                    'missing_temps': [t for t in temps if t not in diversity]
                }

    complete_count = len(issue_diversity) - len(incomplete_issues)

    print("="*80)
    print("ERROR DIVERSITY ACROSS TEMPERATURES (40-sample experiments)")
    print("="*80)
    print(f"\nAnalyzing {len(issue_diversity)} issues total")
    print(f"  - {complete_count} issues with complete data (all 3 temperatures)")
    print(f"  - {len(incomplete_issues)} issues with incomplete data")

    if incomplete_issues:
        print("\n### Issues with Incomplete Data:")
        for issue, info in sorted(incomplete_issues.items()):
            missing = ", ".join([f"T={t}" for t in info['missing_temps']])
            available = ", ".join([f"T={t}" for t in sorted(info['diversity'].keys())])
            print(f"  - {issue}: Missing {missing} (has {available})")
    print()

    # Calculate average diversity per temperature (only using issues with that temp)
    avg_diversity = {}
    for temp in temps:
        diversities = [div[temp] for div in issue_diversity.values() if temp in div]
        avg_diversity[temp] = statistics.mean(diversities) if diversities else 0

    print("## Average Unique Error Types per Temperature (40 samples)\n")
    for temp in temps:
        count = len([div for div in issue_diversity.values() if temp in div])
        avg = avg_diversity[temp]
        print(f"  T={temp}: {avg:.2f} unique error types (across {count} issues)")

    increase_02_to_06 = avg_diversity[0.6] - avg_diversity[0.2]
    increase_06_to_10 = avg_diversity[1.0] - avg_diversity[0.6]
    increase_02_to_10 = avg_diversity[1.0] - avg_diversity[0.2]

    print(f"\n  Increase from T=0.2 to T=0.6: +{increase_02_to_06:.2f}")
    print(f"  Increase from T=0.6 to T=1.0: +{increase_06_to_10:.2f}")
    print(f"  Total increase T=0.2 to T=1.0: +{increase_02_to_10:.2f} ({(increase_02_to_10/avg_diversity[0.2]*100):.1f}%)")

    # Calculate average success rates per temperature
    avg_success_rates = {}
    for temp in temps:
        success_rates_list = [sr[temp] for sr in issue_success_rates.values() if temp in sr]
        avg_success_rates[temp] = statistics.mean(success_rates_list) if success_rates_list else 0

    print("\n" + "="*80)
    print("## Average Success Rates per Temperature (40 samples)")
    print("="*80 + "\n")
    for temp in temps:
        count = len([sr for sr in issue_success_rates.values() if temp in sr])
        avg = avg_success_rates[temp]
        print(f"  T={temp}: {avg:.1f}% success rate (across {count} issues)")

    success_decrease_02_to_06 = avg_success_rates[0.6] - avg_success_rates[0.2]
    success_decrease_06_to_10 = avg_success_rates[1.0] - avg_success_rates[0.6]
    success_decrease_02_to_10 = avg_success_rates[1.0] - avg_success_rates[0.2]

    print(f"\n  Change from T=0.2 to T=0.6: {success_decrease_02_to_06:+.1f}%")
    print(f"  Change from T=0.6 to T=1.0: {success_decrease_06_to_10:+.1f}%")
    print(f"  Total change T=0.2 to T=1.0: {success_decrease_02_to_10:+.1f}%")

    # Categorize issues by diversity pattern (only for complete issues)
    print("\n" + "="*80)
    print("## Diversity Patterns Across Temperature")
    print("="*80 + "\n")
    print(f"(Based on {complete_count} issues with complete data)\n")

    monotonic_increasing = []  # 0.2 < 0.6 < 1.0
    increasing_then_stable = []  # 0.2 < 0.6 = 1.0 or 0.2 < 1.0 with 0.6 in between
    stable = []  # All equal
    decreasing = []  # Any decrease
    other = []

    for issue, div in issue_diversity.items():
        # Only categorize issues with all three temperatures
        if len(div) < 3:
            continue

        if div[0.2] < div[0.6] < div[1.0]:
            monotonic_increasing.append((issue, div))
        elif div[0.2] < div[0.6] and div[0.6] <= div[1.0]:
            increasing_then_stable.append((issue, div))
        elif div[0.2] == div[0.6] == div[1.0]:
            stable.append((issue, div))
        elif div[1.0] < div[0.2]:
            decreasing.append((issue, div))
        else:
            other.append((issue, div))

    total = complete_count

    print(f"Monotonic Increase (0.2 < 0.6 < 1.0): {len(monotonic_increasing)} issues ({len(monotonic_increasing)/total*100:.1f}%)")
    print(f"Generally Increasing: {len(increasing_then_stable)} issues ({len(increasing_then_stable)/total*100:.1f}%)")
    print(f"Stable (no change): {len(stable)} issues ({len(stable)/total*100:.1f}%)")
    print(f"Decreasing: {len(decreasing)} issues ({len(decreasing)/total*100:.1f}%)")
    print(f"Other patterns: {len(other)} issues ({len(other)/total*100:.1f}%)")
    if incomplete_issues:
        print(f"Incomplete data: {len(incomplete_issues)} issues (not categorized)")

    # Analyze correlation between diversity and success rate changes
    print("\n" + "="*80)
    print("## Exploration-Exploitation Trade-off Analysis")
    print("="*80 + "\n")
    print("Comparing diversity changes vs success rate changes (T=0.2 to T=1.0):\n")

    # Categorize complete issues by their diversity and success patterns
    div_up_success_down = []
    div_up_success_up = []
    div_up_success_stable = []
    div_stable_success_down = []
    div_stable_success_up = []
    div_stable_success_stable = []

    for issue in issue_diversity.keys():
        if issue in incomplete_issues:
            continue

        div = issue_diversity[issue]
        success = issue_success_rates[issue]

        div_change = div[1.0] - div[0.2]
        success_change = success[1.0] - success[0.2]

        # Categorize
        if div_change > 0:  # Diversity increased
            if success_change < -5:  # Success decreased significantly
                div_up_success_down.append((issue, div_change, success_change))
            elif success_change > 5:  # Success increased significantly
                div_up_success_up.append((issue, div_change, success_change))
            else:  # Success stable
                div_up_success_stable.append((issue, div_change, success_change))
        else:  # Diversity stable or decreased
            if success_change < -5:
                div_stable_success_down.append((issue, div_change, success_change))
            elif success_change > 5:
                div_stable_success_up.append((issue, div_change, success_change))
            else:
                div_stable_success_stable.append((issue, div_change, success_change))

    print(f"Diversity ↑ AND Success ↓: {len(div_up_success_down)} issues ({len(div_up_success_down)/complete_count*100:.1f}%) - Exploration-exploitation trade-off")
    print(f"Diversity ↑ AND Success ↑: {len(div_up_success_up)} issues ({len(div_up_success_up)/complete_count*100:.1f}%) - Best case!")
    print(f"Diversity ↑ AND Success stable: {len(div_up_success_stable)} issues ({len(div_up_success_stable)/complete_count*100:.1f}%)")
    print(f"Diversity stable AND Success ↓: {len(div_stable_success_down)} issues ({len(div_stable_success_down)/complete_count*100:.1f}%)")
    print(f"Diversity stable AND Success ↑: {len(div_stable_success_up)} issues ({len(div_stable_success_up)/complete_count*100:.1f}%)")
    print(f"Both stable: {len(div_stable_success_stable)} issues ({len(div_stable_success_stable)/complete_count*100:.1f}%)")

    # Show top monotonic increasing issues
    print("\n" + "="*80)
    print("## Top Issues with Monotonic Diversity Increase")
    print("="*80)
    print("\n(Issues where diversity strictly increases: T=0.2 < T=0.6 < T=1.0)\n")

    # Sort by total increase
    monotonic_increasing.sort(key=lambda x: x[1][1.0] - x[1][0.2], reverse=True)

    for issue, div in monotonic_increasing[:15]:
        success = issue_success_rates.get(issue, {})
        print(f"\n### {issue}")
        print(f"  Diversity: T=0.2: {div[0.2]} types → T=0.6: {div[0.6]} types → T=1.0: {div[1.0]} types")
        print(f"  Diversity increase: +{div[0.6]-div[0.2]} → +{div[1.0]-div[0.6]} (total: +{div[1.0]-div[0.2]})")
        if len(success) == 3:
            print(f"  Success rate: T=0.2: {success[0.2]:.1f}% → T=0.6: {success[0.6]:.1f}% → T=1.0: {success[1.0]:.1f}%")
            print(f"  Success change: {success[1.0]-success[0.2]:+.1f}%")

        # Show actual error distributions
        for temp in temps:
            key = f"temp_{temp}_samples_40"
            if issue in data['issues'] and key in data['issues'][issue]:
                config = data['issues'][issue][key]
                error_counts = config['error_counts']
                errors = ", ".join([f"{err}:{cnt}" for err, cnt in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)])
                print(f"    T={temp}: {errors}")

    if len(monotonic_increasing) > 15:
        print(f"\n... and {len(monotonic_increasing) - 15} more issues")

    # Show stable issues
    if stable:
        print("\n" + "="*80)
        print("## Issues with Stable Diversity (No Change Across Temperatures)")
        print("="*80 + "\n")

        for issue, div in stable[:10]:
            diversity_level = div[0.2]
            print(f"### {issue}")
            print(f"  Diversity: {diversity_level} types (constant across all temperatures)")

            # Show if it's consistently successful or consistently failing
            for temp in temps:
                key = f"temp_{temp}_samples_40"
                if issue in data['issues'] and key in data['issues'][issue]:
                    config = data['issues'][issue][key]
                    error_counts = config['error_counts']
                    errors = ", ".join([f"{err}:{cnt}" for err, cnt in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)])
                    print(f"    T={temp}: {errors}")
            print()

        if len(stable) > 10:
            print(f"... and {len(stable) - 10} more issues")

    # Distribution of diversity values
    print("\n" + "="*80)
    print("## Distribution of Diversity Values by Temperature")
    print("="*80 + "\n")

    for temp in temps:
        diversity_counts = Counter([div[temp] for div in issue_diversity.values() if temp in div])
        total_with_temp = len([div for div in issue_diversity.values() if temp in div])
        print(f"Temperature {temp} ({total_with_temp} issues):")
        for diversity_val in sorted(diversity_counts.keys()):
            count = diversity_counts[diversity_val]
            pct = count / total_with_temp * 100 if total_with_temp > 0 else 0
            print(f"  {diversity_val} types: {count:2d} issues ({pct:4.1f}%)")
        print()

    return issue_diversity

class Tee:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, file_handle):
        self.file = file_handle
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)

    def flush(self):
        self.file.flush()
        self.stdout.flush()

if __name__ == "__main__":
    import sys
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Analyze 40-sample diversity patterns across temperatures")
    parser.add_argument(
        "json_file",
        nargs="?",
        default="error_diversity_split_samples.json",
        help="Input JSON file with error diversity data"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="40_samples_diversity_analysis.txt",
        help="Output text file for analysis results"
    )

    args = parser.parse_args()

    # Save output in the same directory as this script
    script_dir = Path(__file__).parent
    output_path = script_dir / args.output if not Path(args.output).is_absolute() else args.output

    # Write to both stdout and file
    with open(output_path, 'w') as f:
        original_stdout = sys.stdout
        sys.stdout = Tee(f)

        try:
            analyze_40_samples_diversity(args.json_file)
        finally:
            sys.stdout = original_stdout

    print(f"\nAnalysis saved to: {output_path}")
