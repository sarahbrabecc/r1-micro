# Ablation Studies

This document records ablation experiments isolating the contribution
of each design choice. Ablations are the difference between a portfolio
project and a tutorial — they show you understand *why* each component
matters, not just *how* to wire them together.

## Planned Ablations

### A1: Dr. GRPO Correction

**Question**: Does the Dr. GRPO length normalization actually matter at 1.5B scale?

| Variant | GSM8K pass@1 | Avg Response Length | Training Stability |
|---------|-------------|--------------------|--------------------|
| GRPO (original) | — | — | — |
| Dr. GRPO (corrected) | — | — | — |

**Hypothesis**: Without correction, response length will explode without
proportional accuracy gains. The model will learn verbosity over correctness.

### A2: Group Size

**Question**: How does group size G affect advantage estimation quality?

| G | GSM8K pass@1 | Reward Variance | GPU Memory | Wall Clock |
|---|-------------|----------------|------------|------------|
| 2 | — | — | — | — |
| 4 | — | — | — | — |
| 8 | — | — | — | — |
| 16 | — | — | — | — |

**Hypothesis**: G=2 will produce noisy advantages (binary comparison).
G=16 will be more stable but 2× slower. G=8 is likely the sweet spot.

### A3: Reward Composition

**Question**: Is the format reward necessary, or does correctness alone suffice?

| Reward Config | GSM8K pass@1 | Format Compliance Rate |
|---------------|-------------|----------------------|
| Correctness only | — | — |
| Correctness + Format | — | — |
| Correctness + Format + Language | — | — |

**Hypothesis**: Format reward is critical for early training. Without it,
the model may never learn the `<think>/<answer>` structure, and evaluation
becomes unreliable (can't extract answers).

### A4: KL Coefficient

**Question**: How sensitive is training to the KL penalty weight β?

| β | GSM8K pass@1 | KL Divergence | Mode Collapse? |
|-----|-------------|--------------|----------------|
| 0.00 | — | — | — |
| 0.01 | — | — | — |
| 0.04 | — | — | — |
| 0.10 | — | — | — |

**Hypothesis**: β=0 risks mode collapse (policy diverges from reference).
β=0.10 will be too conservative (slow learning). β=0.04 balances exploration
and stability.

### A5: Base Model

**Question**: Does the base model matter for reasoning emergence?

| Base Model | GSM8K pass@1 | Emergence Step | CoT Rate |
|-----------|-------------|----------------|----------|
| Qwen2.5-0.5B | — | — | — |
| Qwen2.5-1.5B | — | — | — |
| Qwen2.5-3B | — | — | — |

**Hypothesis**: 0.5B may be too small for reasoning emergence. 3B should
show stronger emergence earlier. This ablation directly addresses the
project's central question: what is the minimum scale for emergence?

## Results

*To be filled as ablations complete. Each ablation uses the same random
seed (42) and training data order for fair comparison.*
