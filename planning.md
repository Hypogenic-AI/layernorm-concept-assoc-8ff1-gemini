# Research Plan: LayerNorm and concept association in creative tasks

## Research Question
How does Layer Normalization (LayerNorm) contribute to the mode collapse of generative models in creative tasks, and does it suppress the expression of incongruent yet valid concept associations by reducing representation variance?

## Background and Motivation

### Why This Research Matters
Generative AI models often produce outputs that are highly conventional, predictable, and aligned with human-intuitive modes, struggling with true creative divergence or incongruent concept association. Understanding the architectural drivers of this mode collapse is essential for building AI that can act as a true divergent thinker or creative collaborator, rather than just a statistical parrot.

### Gap in Existing Work
While recent work has investigated "Attention Entropy Collapse" and the variance paradox in AI (e.g., AI Prism framework), there is limited empirical analysis specifically isolating the effect of LayerNorm scaling on the semantic distance and diversity of concept associations during text generation. Most research treats LayerNorm purely as a training stabilizer without analyzing its continuous inference-time effect on creative semantic spaces.

### Our Novel Contribution
We propose a direct empirical measurement of representation variance before and after LayerNorm operations in a pre-trained language model, coupled with an inference-time intervention study. We will demonstrate how modulating LayerNorm scaling at inference affects output diversity, specifically evaluating if it "un-collapses" the latent space to allow more creative combinations in concept-to-text tasks.

### Experiment Justification
- **Experiment 1 (Observation)**: Analyze representation variance and attention entropy across layers for given concept sets. This is needed to establish whether LayerNorm demonstrably reduces the variance of semantic representations in practice.
- **Experiment 2 (Intervention)**: Perform inference-time modulation of the LayerNorm scaling factor (e.g., increasing/decreasing variance artificially) and measure generated text diversity vs. quality. This proves the causal link between the normalization constraint and the suppression of creative variations.

## Hypothesis Decomposition
1. **H1**: LayerNorm operations systematically reduce the variance of hidden states, pulling divergent semantic representations toward a high-probability mean.
2. **H2**: Relaxing LayerNorm constraints (via inference-time temperature scaling on the variance denominator) will increase the diversity (distinct n-grams, lower Self-BLEU) of generated text when prompted with disjoint concepts.

## Proposed Methodology

### Approach
We will use a pre-trained small LLM (e.g., `gpt2` or `EleutherAI/pythia-14m` for fast experimentation) and the CommonGen dataset (concept association). We will hook into the LayerNorm modules to record activations and perform interventions. 

### Experimental Steps
1. **Environment Setup**: Load `gpt2`, `transformers`, and the CommonGen dataset subset.
2. **Experiment 1 (Representation Tracking)**: Pass concept sets from CommonGen into the model. Hook into the `LayerNorm` modules of the transformer blocks. Measure the L2 norm, variance, and cosine similarity of tokens before and after normalization. 
3. **Experiment 2 (LayerNorm Modulation)**: Modify the model's generation pipeline. Introduce a `gamma` or `temperature` parameter into the LayerNorm variance calculation (e.g., `x / sqrt(var * T + eps)`). Generate text for 50 CommonGen prompts at `T=1.0` (baseline), `T=0.5`, `T=2.0`.
4. **Evaluation**: Measure distinct n-grams and text generation quality/perplexity for each temperature setting.

### Baselines
- **Baseline Model**: Unmodified `gpt2` generating text via standard ancestral sampling or temperature sampling (T=1.0). This represents the standard "collapsed" generation.

### Evaluation Metrics
- **Representation Variance**: Variance of hidden states across the sequence length.
- **Lexical Diversity**: Distinct-1, Distinct-2, Distinct-3 n-gram ratios.
- **Perplexity**: To measure the degradation of coherence. 

### Statistical Analysis Plan
- We will compute paired t-tests comparing the lexical diversity of baseline vs. modified LayerNorm generations across the 50-100 prompts.
- Significance level: alpha = 0.05.

## Expected Outcomes
We expect that modifying the LayerNorm variance scaling will "unfreeze" the model, leading to higher Distinct-N scores, indicating broader exploration of the latent space (more creative/divergent text), albeit with a corresponding increase in perplexity (lower grammatical coherence).

## Timeline and Milestones
1. **Phase 2 (Setup)**: Environment and dataset loading (15 mins).
2. **Phase 3 (Implementation)**: Write hooking and intervention code for PyTorch transformer (30 mins).
3. **Phase 4 (Experimentation)**: Run experiments and collect metrics (30 mins).
4. **Phase 5 (Analysis)**: Calculate diversity and variance statistics (15 mins).
5. **Phase 6 (Documentation)**: Write final REPORT.md and README.md (30 mins).

## Potential Challenges
- Intervening on LayerNorm might immediately break the model into producing gibberish. We will use a soft modulation strategy (e.g., small shifts in T from 0.8 to 1.2) rather than completely disabling it.
- Measuring semantic diversity is hard; we'll rely on distinct n-grams as a robust proxy for generation collapse.

## Success Criteria
The research will be successful if we can quantify the change in variance across LayerNorm steps and demonstrate a statistically significant shift in generation diversity when LayerNorm constraints are modified.
