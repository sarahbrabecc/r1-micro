"""
Dr. GRPO — Variance correction for Group Relative Policy Optimization.

Reference: Liu et al., "Dr. GRPO: Removing Bias from Group Relative Policy
Optimization" (arXiv 2503.20783).

Problem: Standard GRPO has an implicit length bias. Because the loss is summed
over tokens, longer responses receive stronger gradient signal regardless of
quality. This causes the model to learn verbosity over correctness.

Solution: Divide the per-token loss by response length, converting the sum
into a mean. This is mathematically equivalent to normalizing the gradient
contribution of each response by its length.

Additionally, Dr. GRPO corrects a variance bias in the advantage computation:
the standard estimator uses the biased sample variance (divides by N), while
the correct estimator uses the unbiased version (divides by N-1). When group
sizes are small (G=4 or G=8), this bias is non-trivial.
"""

from __future__ import annotations

import torch
from torch import Tensor


def compute_dr_grpo_advantages(
    rewards: Tensor,
    use_unbiased_variance: bool = True,
) -> Tensor:
    """
    Compute group-relative advantages with Dr. GRPO corrections.

    Args:
        rewards: Shape (B, G) — reward scores for each response in each group.
        use_unbiased_variance: If True, use Bessel's correction (N-1 denominator)
            for the group standard deviation. Default True.

    Returns:
        advantages: Shape (B, G) — corrected normalized advantages.

    Example:
        >>> rewards = torch.tensor([[1.0, 0.5, 0.0, 0.8]])
        >>> adv = compute_dr_grpo_advantages(rewards)
        >>> assert adv.shape == (1, 4)
        >>> assert abs(adv.mean().item()) < 1e-5  # zero-centered
    """
    group_mean = rewards.mean(dim=-1, keepdim=True)

    if use_unbiased_variance:
        # Bessel's correction: divide by (G - 1) instead of G
        group_std = rewards.std(dim=-1, keepdim=True, unbiased=True)
    else:
        group_std = rewards.std(dim=-1, keepdim=True, unbiased=False)

    advantages = (rewards - group_mean) / (group_std + 1e-8)
    return advantages


def apply_length_normalization(
    per_token_loss: Tensor,
    response_lengths: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """
    Apply Dr. GRPO length normalization to per-token losses.

    Standard GRPO sums per-token losses across the response, creating
    an implicit preference for shorter responses (or equivalently, a
    stronger gradient signal for longer responses that can overwhelm
    quality signal). This correction converts the sum to a mean.

    Args:
        per_token_loss: Shape (B*G, T) — per-token policy gradient loss.
        response_lengths: Shape (B*G,) — number of non-padding tokens per response.
        attention_mask: Optional shape (B*G, T) — if provided, used to mask
            padding tokens before normalization.

    Returns:
        normalized_loss: Shape (B*G,) — per-response loss normalized by length.
    """
    if attention_mask is not None:
        per_token_loss = per_token_loss * attention_mask

    # Sum per-token losses to get per-response loss
    per_response_loss = per_token_loss.sum(dim=-1)

    # Normalize by response length (the Dr. GRPO correction)
    lengths = response_lengths.float().clamp(min=1.0)
    normalized_loss = per_response_loss / lengths

    return normalized_loss


def compute_token_level_kl(
    logprobs_policy: Tensor,
    logprobs_ref: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """
    Compute per-token KL divergence between policy and reference.

    Uses the Schulman (2020) approximation:
        D_KL ≈ exp(log_ref - log_policy) - (log_ref - log_policy) - 1

    This is more numerically stable than the naive computation and
    is always non-negative.

    Args:
        logprobs_policy: Shape (B*G, T) — log probs under current policy.
        logprobs_ref: Shape (B*G, T) — log probs under reference model.
        attention_mask: Optional shape (B*G, T) — padding mask.

    Returns:
        kl: Shape (B*G, T) — per-token KL divergence.
    """
    log_ratio = logprobs_ref - logprobs_policy
    kl = torch.exp(log_ratio) - log_ratio - 1.0

    if attention_mask is not None:
        kl = kl * attention_mask

    return kl
