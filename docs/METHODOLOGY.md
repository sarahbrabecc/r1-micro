# Methodology

## Background: Why GRPO?

Standard RLHF uses Proximal Policy Optimization (PPO) with a learned reward model
and a trained value network. This works well but has three practical problems:

1. **Memory**: The value network doubles GPU memory requirements
2. **Training instability**: Value head training can diverge, corrupting policy gradients
3. **Reward model bottleneck**: A learned reward model can be gamed

DeepSeek-R1 introduced GRPO as an alternative. The key insight: if you sample
*multiple responses* to the same prompt, you can compute relative advantages
*within the group* — no value network needed. And if your reward is
*programmatically verifiable* (like "is this math answer correct?"), you don't
need a learned reward model either.

## GRPO Algorithm

For each training step:

```
Input: Batch of B prompts, policy π_θ, reference policy π_ref

For each prompt x_i (i = 1..B):
    1. Sample G responses: {o_1, ..., o_G} ~ π_θ(·|x_i)
    2. Score each: r_j = R(x_i, o_j)  for j = 1..G
    3. Compute advantages:
       A_j = (r_j - mean(r_1..G)) / (std(r_1..G) + ε)

4. For all B*G response tokens, compute:
   - log π_θ(token | context)     [current policy]
   - log π_old(token | context)   [policy that generated the responses]
   - log π_ref(token | context)   [frozen reference]

5. Loss = -E[ min(ratio * A, clip(ratio, 1±ε) * A) ] + β * D_KL(π_θ || π_ref)
   where ratio = π_θ / π_old

6. Update θ via gradient descent on Loss
```

## Dr. GRPO Correction

The original GRPO sums per-token losses across each response. This creates a
length bias: longer responses accumulate more loss, receiving stronger gradients
regardless of quality.

Dr. GRPO (Liu et al., arXiv 2503.20783) fixes this by dividing by response length:

```
L_corrected(o_j) = (1/|o_j|) * Σ_t L(o_j, t)
```

This converts the sum to a mean, removing the length bias.

Additionally, the standard advantage normalization uses biased sample variance
(divides by G). For small group sizes (G=4 or G=8), this underestimates variance,
inflating advantages. Dr. GRPO uses Bessel's correction (divides by G-1).

## Reward Design

### Math Correctness (r_correct)

Binary: 1.0 if the extracted answer matches ground truth, 0.0 otherwise.

We use SymPy for symbolic equivalence checking, which handles:
- Numeric equivalence: "0.5" == "1/2"
- LaTeX parsing: "\\frac{1}{2}" == "0.5"
- Expression simplification: "x^2 + 2x + 1" == "(x+1)^2"

### Format Compliance (r_format)

Graduated scoring for `<think>...</think><answer>...</answer>` structure:
- 0.0: No tags
- 0.3: Opening `<think>` only
- 0.5: Complete `<think>` block, no `<answer>`
- 0.8: Both blocks but trivially short thinking
- 1.0: Perfect format with substantial reasoning

Graduated scoring is critical for early training when the model hasn't learned
formatting yet. Binary format reward would provide zero gradient signal until
the model randomly generates both tags.

### Language Consistency (r_lang)

Penalizes mid-response language switching. Qwen2.5 is multilingual and
frequently switches between English and Chinese during early RL training.
Simple heuristic: compute CJK character ratio; reward 1.0 if < 5% or > 95%
CJK, linearly interpolate down to 0.0 at 50% mixing.

### Cyber Correctness (r_cyber)

Graduated scoring for ATT&CK technique classification:
- 1.0: Exact technique ID match (e.g., predicted T1566.001, truth is T1566.001)
- 0.5: Family match (e.g., predicted T1566.002, truth is T1566.001)
- 0.2: Valid technique but wrong family
- 0.0: No valid technique extracted

### Composite Reward

```
R = (w_correct * r_correct + w_format * r_format + w_lang * r_lang) / (w_correct + w_format + w_lang)
```

Default weights: correctness=1.0, format=0.5, language=0.2.

## What We Track (Emergence Metrics)

The whole point of this project is detecting *emergent* reasoning behaviors.
We track four patterns via string matching on generated responses:

1. **Chain-of-thought**: Multi-step reasoning with logical connectives
   ("step 1", "therefore", "thus", "which gives us")

2. **Self-verification**: The model checks its own work
   ("let me check", "let me verify", "double check")

3. **Backtracking**: The model recognizes and corrects errors
   ("wait,", "actually,", "that's wrong", "let me reconsider")

4. **Exploration**: The model considers multiple approaches
   ("alternatively,", "another approach", "we could also")

These rates are logged to W&B every `log_interval` steps and plotted against
training progress. The "aha moment" — if it occurs — should manifest as a
sudden jump in one or more of these rates, typically correlated with the
response-length explosion.

## Known Failure Modes

1. **Response length explosion without reasoning**: The model learns to
   generate very long responses (filling the context window) without
   developing actual reasoning. This is a Dr. GRPO motivation.

2. **Format gaming**: The model learns to always output `<think>x</think>
   <answer>42</answer>` with trivial or random think content. Monitored
   via think-block length distribution.

3. **Language switching**: Especially with multilingual base models.
   The language consistency reward mitigates but doesn't eliminate this.

4. **Answer diversity collapse**: The model converges to always guessing
   a small set of common answers. Tracked via unique-answer entropy.

5. **Reward hacking on cyber**: Listing many technique IDs to increase
   hit probability. Mitigated by the top-k limiter in the reward function.
