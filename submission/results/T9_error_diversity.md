# T9: Error Diversity Across Temperatures

Analysis of how temperature affects error diversity in reproduction test generation (40-sample experiments).

## Summary

| Temperature | Avg Unique Error Types | Change from T=0.2 |
|-------------|------------------------|-------------------|
| T=0.2 | 2.08 | — |
| T=0.6 | 2.44 | +0.36 (+17.3%) |
| T=1.0 | 2.76 | +0.68 (+32.7%) |

## Success Rate Trade-off

| Temperature | Avg Success Rate | Change from T=0.2 |
|-------------|------------------|-------------------|
| T=0.2 | 47.3% | — |
| T=0.6 | 43.4% | -3.9% |
| T=1.0 | 43.2% | -4.1% |

## Diversity Patterns (49 issues with complete data)

| Pattern | Count | Percentage |
|---------|-------|------------|
| Monotonic Increase (0.2 < 0.6 < 1.0) | 3 | 6.1% |
| Generally Increasing | 13 | 26.5% |
| Stable (no change) | 20 | 40.8% |
| Decreasing | 1 | 2.0% |
| Other patterns | 12 | 24.5% |

## Exploration-Exploitation Trade-off

Comparing diversity changes vs success rate changes (T=0.2 to T=1.0):

| Outcome | Count | Percentage |
|---------|-------|------------|
| Diversity up, Success down | 11 | 22.4% |
| Diversity up, Success up | 5 | 10.2% |
| Diversity up, Success stable | 9 | 18.4% |
| Diversity stable, Success down | 1 | 2.0% |
| Diversity stable, Success up | 3 | 6.1% |
| Both stable | 20 | 40.8% |

## Distribution of Unique Error Types

### Temperature 0.2 (49 issues)
| Unique Types | Issues | Percentage |
|--------------|--------|------------|
| 1 | 19 | 38.8% |
| 2 | 17 | 34.7% |
| 3 | 7 | 14.3% |
| 4 | 2 | 4.1% |
| 5 | 4 | 8.2% |

### Temperature 0.6 (50 issues)
| Unique Types | Issues | Percentage |
|--------------|--------|------------|
| 1 | 13 | 26.0% |
| 2 | 18 | 36.0% |
| 3 | 10 | 20.0% |
| 4 | 3 | 6.0% |
| 5 | 5 | 10.0% |
| 6 | 1 | 2.0% |

### Temperature 1.0 (50 issues)
| Unique Types | Issues | Percentage |
|--------------|--------|------------|
| 1 | 10 | 20.0% |
| 2 | 14 | 28.0% |
| 3 | 12 | 24.0% |
| 4 | 6 | 12.0% |
| 5 | 8 | 16.0% |

## Key Observations

1. **Higher temperature increases error diversity**: +32.7% more unique error types at T=1.0 vs T=0.2
2. **Modest success rate decrease**: Only -4.1% drop in success rate from T=0.2 to T=1.0
3. **40.8% of issues are temperature-insensitive**: Both diversity and success remain stable
4. **Exploration-exploitation trade-off**: 22.4% of issues show increased diversity at the cost of success rate
