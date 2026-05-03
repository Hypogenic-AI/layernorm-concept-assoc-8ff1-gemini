# Layer Normalization and Concept Association in Creative Tasks

## Project Overview
This project investigates the role of Layer Normalization (LayerNorm) in the mode collapse of generative AI models. Specifically, it explores whether the variance compression enforced by LayerNorm suppresses the expression of incongruent or diverse concept associations during creative text generation. By empirically tracking representation variance and applying inference-time interventions to LayerNorm scaling, we aim to understand and mitigate the mechanisms that limit AI creativity.

## Key Findings
- **Massive Variance Compression**: LayerNorm drastically compresses the semantic variance of hidden states (from ~186.5 to exactly 1.0) before passing them to subsequent transformer blocks.
- **Inference-Time "Un-collapsing"**: Relaxing the LayerNorm variance constraint ($T=0.95$ scaling factor on the variance denominator) during text generation increases lexical diversity (Distinct-1 increased from 0.759 to 0.800).
- **Brittleness of Normalization**: Generative coherence is highly sensitive to the scale of representations. Compressing the variance further ($T=1.05$) or changing it too aggressively ($T=0.5, T=2.0$) quickly breaks the model's grammatical structure.
- **Support for Variance Paradox**: The empirical results support the hypothesis that optimization and stabilization mechanisms like LayerNorm actively smooth out the "tails" of the representational distribution, thereby restricting true creative divergence.

## How to Reproduce
1. **Environment Setup**:
   ```bash
   uv venv
   source .venv/bin/activate
   uv add torch transformers datasets numpy matplotlib
   ```
2. **Run Experiments**:
   ```bash
   python src/experiment.py
   ```
   *This script runs variance tracking and temperature scaling interventions on `distilgpt2` using prompts from the CommonGen dataset subset, saving raw metrics to `results/metrics.json`.*
3. **Generate Analysis Figures**:
   ```bash
   python src/analysis.py
   ```
   *This will parse the metrics and generate bar charts in the `figures/` directory.*

## File Structure
- `planning.md`: The initial experimental design and hypothesis breakdown.
- `REPORT.md`: Comprehensive research report detailing the methodology, results, and discussion.
- `src/experiment.py`: Main script for hooking into LayerNorm and tracking/intervening.
- `src/analysis.py`: Script to generate visual plots of the results.
- `results/metrics.json`: Output data from the experiments.
- `figures/`: Generated visualizations showing variance compression and lexical diversity.

For full details, methodology, and visualizations, please refer to the [REPORT.md](REPORT.md).
