# T7: Pass Rate by Number of Fail_to_Pass Tests

Analysis of resolution rates based on the number of Fail_to_Pass tests in each issue.

## Dataset Distribution

| Category | Count |
|----------|-------|
| Total SWE-bench_Verified instances | 500 |
| Issues with <= 1 Fail_to_Pass test | 345 |
| Issues with > 1 Fail_to_Pass tests | 155 |

## Results by Agent

| Model | <= 1 Test | > 1 Tests | Drop |
|-------|-----------|-----------|------|
| OpenHands Claude 3.5 | 205/341 (60.1%) | 60/153 (39.2%) | -20.9% |
| AutoCodeRover Claude 3.5 | 186/342 (54.4%) | 45/154 (29.2%) | -25.2% |
| Agentless Claude 3.5 | 166/343 (48.4%) | 46/152 (30.3%) | -18.1% |
| Agentless GPT-4o | 145/339 (42.8%) | 36/152 (23.7%) | -19.1% |
| MASAI GPT-4o | 132/335 (39.4%) | 31/151 (20.5%) | -18.9% |
| SWE-agent Claude 3.5 | 131/345 (38.0%) | 37/155 (23.9%) | -14.1% |
| OpenHands GPT-4o | 105/334 (31.4%) | 23/148 (15.5%) | -15.9% |
| SWE-agent GPT-4o | 88/309 (28.5%) | 28/141 (19.9%) | -8.6% |

## Results by LLM Backbone

| Backbone | <= 1 Test | > 1 Tests | Drop |
|----------|-----------|-----------|------|
| Claude 3.5 | 688/1371 (50.2%) | 188/614 (30.6%) | -19.6% |
| GPT-4o | 470/1317 (35.7%) | 118/592 (19.9%) | -15.8% |

### Claude 3.5 Backbone Agents
- SWE-agent Claude 3.5
- Agentless Claude 3.5
- OpenHands Claude 3.5
- AutoCodeRover Claude 3.5

### GPT-4o Backbone Agents
- SWE-agent GPT-4o
- Agentless GPT-4o
- OpenHands GPT-4o
- MASAI GPT-4o

## Key Observations

1. **All agents perform significantly worse on multi-test issues** - drop ranges from 8.6% to 25.2%
2. **OpenHands Claude 3.5 leads** in both categories (60.1% / 39.2%)
3. **SWE-agent GPT-4o shows smallest drop** (8.6%) but has lowest overall performance
4. **Claude 3.5 backbone consistently outperforms GPT-4o** in both categories
5. **Issues with multiple Fail_to_Pass tests are harder** - likely indicate more complex bugs or multiple failure modes
6. **OpenHands shows largest backbone gap** - Claude 3.5 (60.1%/39.2%) vs GPT-4o (31.4%/15.5%)
