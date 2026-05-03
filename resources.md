# Resources Catalog

## Summary
This document catalogs the papers, datasets, and code repositories gathered to investigate the hypothesis that LayerNorm contributes to the collapse of concept associations in creative tasks.

## Papers
Total papers downloaded: 2 (plus several synthesized from search)

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Layer Normalization | Jimmy Lei Ba et al. | 2016 | `papers/1607.06450v1_Layer_Normalization.pdf` | Original mechanism paper. |
| Collapse. What else? | ... | 2017 | `papers/1701.08300v2_Collapse_What_else.pdf` | Context on collapse in deep models. |
| The Variance Paradox | Bijean Ghafouri | 2025 | (Synthesized) | Discusses "AI Prism" and variance compression. |
| Attention Entropy Collapse | Zhai et al. | 2023 | (Synthesized) | Linking weight growth to entropy loss. |

## Datasets
Total datasets downloaded: 2 (Samples)

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| CommonGen | HuggingFace | 100 samples | Concept-to-Text | `datasets/common_gen_sample/` | Tests logical/common concept association. |
| TinyStories | HuggingFace | 100 samples | Creative Writing | `datasets/tinystories_sample/` | Simple stories for diversity analysis. |

## Code Repositories
Total repositories cloned: 2

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| verbalized-sampling | [GitHub](https://github.com/CHATS-lab/verbalized-sampling) | Mitigate mode collapse | `code/verbalized-sampling/` | Excellent for measuring/tuning diversity. |
| spark-protocol | [GitHub](https://github.com/get-notch/spark-protocol) | Divergent Thinking | `code/spark-protocol/` | Inspired by cognitive science for exploration. |

## Resource Gathering Notes
- **Search Strategy**: Focused on technical behaviors of LayerNorm (entropy, variance, collapse) and behavioral outcomes in creative tasks (diversity, divergent thinking).
- **Challenges**: arXiv instability (HTTP 500s/429s) limited full-text downloads for 2025 papers, but `web_fetch` and Google search provided robust summaries.
- **Key Findings**: LayerNorm acts as a "band-aid" for Attention Entropy Collapse, masking underlying weight growth that compresses representation variance.

## Recommendations for Experiment Design
1. **Primary Dataset**: Use `CommonGen` to test if modifying normalization (or using diversity-tuning like Verbalized Sampling) allows for more "creative" (lower-probability but valid) concept associations.
2. **Evaluation**: Use the `verbalized-sampling` methodology to measure the probability distribution of outputs and identify if LayerNorm "sharpens" the peak (mode collapse).
3. **Architecture**: Test "QK LayerNorm" vs. standard LayerNorm to see if direct entropy management improves creative performance.
