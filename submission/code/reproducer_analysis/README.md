# Reproducer Analysis

Analyzes whether SWE-bench agents attempt to reproduce issues before fixing them.

## Usage

```bash
# Run analysis on trajectories
python analyze_reproducers.py --verbose

# Run on specific models with a limit
python analyze_reproducers.py --models 20240620_sweagent_claude3.5sonnet --limit 10 --verbose

# Compute overfitting rate (combines reproducer analysis with resolution results)
python compute_overfit_rate.py --models 20240620_sweagent_claude3.5sonnet 20240728_sweagent_gpt4o
```

Outputs:
- `results/overfit_stats.json` - JSON stats
- `results/overfit_stats.txt` - Human-readable stats with overfitting issue lists

## Results

### Overall (SWE-agent)

| Metric | Claude 3.5 Sonnet (n=486) | GPT-4o (n=447) |
|--------|---------------------------|----------------|
| Reproducer attempted | 81.9% | 92.8% |
| Issue reproduced | 57.4% | 55.3% |
| **Overfit rate** | **58.5%** | **55.2%** |

### By Difficulty (Claude 3.5 Sonnet)

| Difficulty | n | Repro Attempted | Issue Reproduced | Overfit Rate |
|------------|---|-----------------|------------------|--------------|
| Easy | 189 | 76.7% | 49.2% | 49.0% |
| Moderate | 253 | 85.4% | 62.8% | 60.4% |
| Hard | 41 | 82.9% | 58.5% | 93.8% |
| Very Hard | 3 | 100% | 100% | 100% |

### By Difficulty (GPT-4o)

| Difficulty | n | Repro Attempted | Issue Reproduced | Overfit Rate |
|------------|---|-----------------|------------------|--------------|
| Easy | 175 | 92.6% | 54.3% | 44.9% |
| Moderate | 229 | 93.0% | 55.9% | 62.0% |
| Hard | 40 | 92.5% | 55.0% | 100% |
| Very Hard | 3 | 100% | 66.7% | - |

**Overfit rate** = agent verified fix against their reproducer, but failed ground-truth tests.

## Sample Output

Each trajectory analysis produces a JSON file like:

```json
{
  "issue_reproducer_attempted": true,
  "issue_reproduced": false,
  "fix_verified_against_reproducer": false,
  "confidence": "medium",
  "reasoning": "The agent attempted to create a test file to reproduce the issue...",
  "traj_id": "django__django-15268",
  "truncation_info": {
    "trajectory_truncated": false,
    "steps_included": 33,
    "steps_total": 33,
    "fields_truncated": []
  }
}
```
