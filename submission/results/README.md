# Results

Supplementary results and analysis outputs.

## Tables (Markdown)

| File | Description |
|------|-------------|
| [T1_solve_rates.md](T1_solve_rates.md) | Solve rates by agent, difficulty, and backbone |
| [T2_unique_counts.md](T2_unique_counts.md) | Unique solution counts per agent (Venn analysis) |
| [T3_agent_strengths.md](T3_agent_strengths.md) | Agent unique strengths by bug type (LLM-derived) |
| [T4_clone_detection_similarity.md](T4_clone_detection_similarity.md) | Clone detection and patch similarity by agent/difficulty |
| [T5_gpt4o_hunk_stats.md](T5_gpt4o_hunk_stats.md) | Hunk-level patch statistics (GPT-4o backbone) |
| [T6_overfit_rates.md](T6_overfit_rates.md) | Overfitting rates by agent and difficulty |
| [T7_pass_rate_by_tests.md](T7_pass_rate_by_tests.md) | Pass rates stratified by number of tests |
| [T8_cohens_k.md](T8_cohens_k.md) | Cohen's kappa validation for clone classification |
| [T9_error_diversity.md](T9_error_diversity.md) | Error diversity across temperatures |

## Figures (PDF)

| File | Description |
|------|-------------|
| [RQ1_motivating_ex.pdf](RQ1_motivating_ex.pdf) | RQ1 motivating example |
| [rq1_patch_analysis_full_table.pdf](rq1_patch_analysis_full_table.pdf) | Full patch analysis table |
| [nebius-50-annotations.pdf](nebius-50-annotations.pdf) | Nebius-50 manual annotation results |
| [localization_full.pdf](localization_full.pdf) | Full localization analysis |
| [samp_vs_temp.pdf](samp_vs_temp.pdf) | Sampling vs temperature analysis |

## Raw Data

- Clone detection results: [`../code/backbone_controlled_analysis/data/results/`](../code/backbone_controlled_analysis/data/results/)
- Venn diagrams: [`../code/backbone_controlled_analysis/data/venn_diagrams/`](../code/backbone_controlled_analysis/data/venn_diagrams/)
- Evaluation datasets: [`../code/backbone_controlled_analysis/data/`](../code/backbone_controlled_analysis/data/)
- Reproducer analysis: [`../code/reproducer_analysis/results/`](../code/reproducer_analysis/results/)
