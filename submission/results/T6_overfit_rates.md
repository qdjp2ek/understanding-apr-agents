# T6: Overfitting Analysis

Overfitting occurs when an agent's patch passes its own reproducer/verification tests but fails the ground truth SWE-bench tests.

## Methodology

### Agentless
- Check for "Issue resolved" in `3_2_4_run_reproduction_tests` key (post-patch test)
- `3_2_2` = pre-patch test (verifies bug exists)
- `3_2_4` = post-patch test (verifies fix works)

### SWE-agent
- Uses LLM-based analysis of trajectories
- Overfitting requires BOTH:
  - `issue_reproduced = True` (agent confirmed bug exists)
  - `fix_verified_against_reproducer = True` (agent verified fix works)

## Results

### By Agent

| Agent | Agent Claims Resolved | Ground Truth Resolved | Overfit Rate |
|-------|----------------------|----------------------|--------------|
| SWE-agent Claude 3.5 | 248/486 (51.0%) | 168/486 (34.6%) | 128/486 (26.3%) |
| SWE-agent GPT-4o | 145/447 (32.4%) | 116/447 (26.0%) | 77/447 (17.2%) |
| Agentless Claude 3.5 | 102/495 (20.6%) | 212/495 (42.8%) | 18/495 (3.6%) |
| Agentless GPT-4o | 88/491 (17.9%) | 181/491 (36.9%) | 24/491 (4.9%) |

### By Difficulty (SWE-agent Claude 3.5)

| Difficulty | Agent Claims | Ground Truth | Overfit Rate |
|------------|--------------|--------------|--------------|
| Easy | 96/189 (50.8%) | 93/189 (49.2%) | 39/189 (20.6%) |
| Moderate | 134/253 (53.0%) | 73/253 (28.9%) | 73/253 (28.9%) |
| Hard | 16/41 (39.0%) | 2/41 (4.9%) | 14/41 (34.1%) |
| Very Hard | 2/3 (66.7%) | 0/3 (0.0%) | 2/3 (66.7%) |

### By Difficulty (SWE-agent GPT-4o)

| Difficulty | Agent Claims | Ground Truth | Overfit Rate |
|------------|--------------|--------------|--------------|
| Easy | 69/175 (39.4%) | 71/175 (40.6%) | 30/175 (17.1%) |
| Moderate | 71/229 (31.0%) | 44/229 (19.2%) | 42/229 (18.3%) |
| Hard | 5/40 (12.5%) | 1/40 (2.5%) | 5/40 (12.5%) |
| Very Hard | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |

### By Difficulty (Agentless Claude 3.5)

| Difficulty | Agent Claims | Ground Truth | Overfit Rate |
|------------|--------------|--------------|--------------|
| Easy | 52/192 (27.1%) | 120/192 (62.5%) | 4/192 (2.1%) |
| Moderate | 48/258 (18.6%) | 89/258 (34.5%) | 13/258 (5.0%) |
| Hard | 2/42 (4.8%) | 3/42 (7.1%) | 1/42 (2.4%) |
| Very Hard | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |

### By Difficulty (Agentless GPT-4o)

| Difficulty | Agent Claims | Ground Truth | Overfit Rate |
|------------|--------------|--------------|--------------|
| Easy | 43/188 (22.9%) | 107/188 (56.9%) | 4/188 (2.1%) |
| Moderate | 41/258 (15.9%) | 73/258 (28.3%) | 16/258 (6.2%) |
| Hard | 3/42 (7.1%) | 1/42 (2.4%) | 3/42 (7.1%) |
| Very Hard | 1/3 (33.3%) | 0/3 (0.0%) | 1/3 (33.3%) |

## Key Observations

1. **SWE-agent has much higher overfit rates** (17.2-26.3%) compared to Agentless (3.6-4.9%)
2. **SWE-agent claims more fixes** but has lower ground truth resolution
3. **Agentless is more conservative** - claims fewer fixes but higher accuracy
4. **Overfit rate increases with difficulty** for most agents
5. **Claude 3.5 backbone** shows higher overfit rates in SWE-agent compared to GPT-4o
