# T8: Cohen's Kappa Validation for Clone Classification

Validation of LLM-based clone classification using human annotators.

## Methodology

- **Sample Size**: 50 patch pairs randomly selected from unique issues
- **Annotators**: 2 independent human annotators
- **Categories**: type-1, type-2, type-3, not-a-clone
- **LLM**: Claude 3.5 Sonnet (used for automated classification)

### Sample Distribution

| Category | Count |
|----------|-------|
| type-1 | 15 |
| type-2 | 15 |
| type-3 | 10 |
| not-a-clone | 10 |

## Results

### Cohen's Kappa Scores

| Comparison | Observed Agreement | Expected Agreement | Cohen's κ |
|------------|-------------------|-------------------|-----------|
| Annotator 1 vs Annotator 2 | 94.0% | 26.0% | 0.92 |
| LLM vs Annotator 1 | 86.0% | 25.6% | 0.81 |
| LLM vs Annotator 2 | 86.0% | 25.8% | 0.81 |
| **LLM vs Human (avg)** | **86.0%** | **25.7%** | **0.81** |

### Interpretation

| κ Range | Interpretation |
|---------|----------------|
| 0.81-1.00 | Almost perfect agreement |
| 0.61-0.80 | Substantial agreement |
| 0.41-0.60 | Moderate agreement |
| 0.21-0.40 | Fair agreement |
| 0.00-0.20 | Slight agreement |

**Human-Human κ = 0.92**: Almost perfect agreement between annotators
**LLM-Human κ = 0.81**: Almost perfect agreement between LLM and humans

### Confusion Matrix: Annotator 1 vs Annotator 2

|               | type-1 | type-2 | type-3 | not-a-clone |
|---------------|--------|--------|--------|-------------|
| **type-1**    | 15     | 1      | 0      | 0           |
| **type-2**    | 0      | 12     | 0      | 0           |
| **type-3**    | 0      | 0      | 8      | 1           |
| **not-a-clone** | 0    | 1      | 0      | 12          |

### Confusion Matrix: LLM vs Annotator 1

|               | type-1 | type-2 | type-3 | not-a-clone |
|---------------|--------|--------|--------|-------------|
| **type-1**    | 15     | 0      | 0      | 0           |
| **type-2**    | 1      | 12     | 1      | 1           |
| **type-3**    | 0      | 0      | 7      | 3           |
| **not-a-clone** | 0    | 0      | 1      | 9           |

## Disagreement Analysis

### Human Annotator Disagreements (3/50)

| Sample | Instance | Annotator 1 | Annotator 2 | LLM |
|--------|----------|-------------|-------------|-----|
| 5 | django__django-16569 | type-1 | type-2 | type-1 |
| 20 | django__django-14999 | type-3 | not-a-clone | type-2 |
| 21 | django__django-16100 | not-a-clone | type-2 | type-2 |

### LLM vs Human Disagreements (7/50)

The LLM disagreed with human consensus in 5 cases where annotators agreed:
- 4 cases: LLM classified as type-3, humans classified as not-a-clone
- 1 case: LLM classified as type-2, humans classified as type-1

## Key Observations

1. **High inter-annotator reliability** (κ = 0.92) validates the annotation guidelines
2. **LLM classification is reliable** (κ = 0.81) for automated clone type detection
3. **Main confusion**: between type-3 and not-a-clone (similar structure but different logic)
4. **Type-1 classification is most reliable** - perfect agreement on 15/15 samples
5. **Borderline cases** exist at type-1/type-2 and type-3/not-a-clone boundaries
