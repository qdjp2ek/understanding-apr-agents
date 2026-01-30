# GPT-4o Backbone: Controlled Hunk Analysis

Analysis of patch characteristics across 4 agents using GPT-4o as the backbone LLM.
Uses **415 common attempted instances** where all agents generated a patch.

## Ground Truth Reference
| Category    | # Tasks | Diff Size | Files Edit | Files Add | Repro Files | # Hunks | Hunk Size |
|-------------|---------|-----------|------------|-----------|-------------|---------|-----------|
| All         | 415     | 38.0      | 1.25       | 0.00      | 0.00        | 2.40    | 12.93     |
| Resolved    | 47      | 20.3      | 1.04       | 0.00      | 0.00        | 1.45    | 10.06     |
| Easy        | 162     | 18.8      | 1.02       | 0.00      | 0.00        | 1.35    | 10.05     |
| Moderate    | 214     | 37.9      | 1.28       | 0.00      | 0.00        | 2.43    | 14.27     |
| Hard        | 36      | 102.6     | 2.03       | 0.03      | 0.00        | 5.31    | 17.69     |
| Very hard   | 3       | 303.7     | 2.00       | 0.00      | 0.00        | 22.33   | 15.97     |

## Agent Statistics

### MASAI (GPT-4o)
| Category    | # Tasks | Diff Size | Files Edit | Files Add | Repro Files | # Hunks | Hunk Size |
|-------------|---------|-----------|------------|-----------|-------------|---------|-----------|
| All         | 415     | 29.1      | 1.05       | 0.00      | 0.00        | 1.89    | 13.57     |
| Resolved    | 148     | 23.7      | 1.03       | 0.00      | 0.00        | 1.66    | 12.31     |
| Easy        | 162     | 23.1      | 1.03       | 0.00      | 0.00        | 1.56    | 12.24     |
| Moderate    | 214     | 31.3      | 1.06       | 0.00      | 0.00        | 2.01    | 14.19     |
| Hard        | 36      | 41.2      | 1.08       | 0.00      | 0.00        | 2.42    | 15.84     |
| Very hard   | 3       | 57.3      | 1.00       | 0.00      | 0.00        | 4.33    | 13.33     |

### Agentless (GPT-4o-1120)
| Category    | # Tasks | Diff Size | Files Edit | Files Add | Repro Files | # Hunks | Hunk Size |
|-------------|---------|-----------|------------|-----------|-------------|---------|-----------|
| All         | 415     | 22.6      | 1.09       | 0.00      | 0.00        | 1.37    | 11.82     |
| Resolved    | 163     | 19.2      | 1.02       | 0.00      | 0.00        | 1.21    | 10.99     |
| Easy        | 162     | 19.6      | 1.02       | 0.00      | 0.00        | 1.27    | 10.50     |
| Moderate    | 214     | 23.5      | 1.12       | 0.00      | 0.00        | 1.38    | 12.36     |
| Hard        | 36      | 28.9      | 1.28       | 0.00      | 0.00        | 1.61    | 14.06     |
| Very hard   | 3       | 42.3      | 1.00       | 0.00      | 0.00        | 2.67    | 17.17     |

### SWE-agent (GPT-4o)
| Category    | # Tasks | Diff Size | Files Edit | Files Add | Repro Files | # Hunks | Hunk Size |
|-------------|---------|-----------|------------|-----------|-------------|---------|-----------|
| All         | 415     | 245.7     | 1.22       | 1.97      | 0.62        | 3.52    | 21.30     |
| Resolved    | 113     | 45.4      | 1.20       | 0.87      | 0.32        | 2.41    | 12.19     |
| Easy        | 162     | 353.7     | 1.26       | 1.82      | 0.54        | 3.32    | 22.86     |
| Moderate    | 214     | 162.8     | 1.18       | 1.76      | 0.64        | 3.24    | 19.74     |
| Hard        | 36      | 264.4     | 1.25       | 4.03      | 0.89        | 5.75    | 24.43     |
| Very hard   | 3       | 102.3     | 1.67       | 0.67      | 0.67        | 7.33    | 10.60     |

### OpenHands (GPT-4o-1120)
| Category    | # Tasks | Diff Size | Files Edit | Files Add | Repro Files | # Hunks | Hunk Size |
|-------------|---------|-----------|------------|-----------|-------------|---------|-----------|
| All         | 415     | 331.2     | 1.57       | 1.92      | 1.08        | 3.15    | 21.14     |
| Resolved    | 114     | 252.9     | 1.04       | 1.38      | 1.03        | 2.56    | 16.40     |
| Easy        | 162     | 405.8     | 2.28       | 1.78      | 1.04        | 2.98    | 19.20     |
| Moderate    | 214     | 299.3     | 1.09       | 2.03      | 1.01        | 3.25    | 22.77     |
| Hard        | 36      | 204.6     | 1.33       | 2.00      | 1.69        | 3.53    | 20.80     |
| Very hard   | 3       | 105.3     | 0.67       | 0.67      | 0.67        | 1.33    | 13.67     |

## Key Observations

1. **Agentless produces the most concise patches** - closest to ground truth in diff size (~22.6 vs 38.0 GT)
2. **SWE-agent and OpenHands add new files** - ~1.97 and ~1.92 files added per patch on average
3. **SWE-agent and OpenHands add reproducer files** - ~0.62 and ~1.08 reproducer files per patch
4. **OpenHands has largest patches** - 331.2 avg diff size, ~8.7x larger than ground truth
5. **Resolved patches are smaller** - all agents produce smaller patches for successfully resolved issues
6. **MASAI and Agentless don't add files** - they only edit existing files, like ground truth
