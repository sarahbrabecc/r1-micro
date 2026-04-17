"""
Composite reward — weighted aggregation of multiple reward signals.

GRPO requires a single scalar reward per response. This module combines
multiple reward signals (correctness, format, language) with configurable
weights into that single scalar.

Design choice: rewards are combined via weighted sum, not product.
Product would zero out the total if any single component fails,
providing no gradient signal for the other components. Weighted sum
ensures partial credit flows to all reward functions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Configurable weights for reward components."""

    correctness: float = 1.0
    format: float = 0.5
    language_consistency: float = 0.2

    def total_weight(self) -> float:
        return self.correctness + self.format + self.language_consistency


def compute_composite_reward(
    correctness_reward: float,
    format_reward: float,
    language_reward: float,
    weights: RewardWeights | None = None,
    normalize: bool = True,
) -> float:
    """
    Compute weighted composite reward from individual components.

    Args:
        correctness_reward: Score from math or cyber reward function [0, 1].
        format_reward: Score from format compliance check [0, 1].
        language_reward: Score from language consistency check [0, 1].
        weights: Reward component weights. Uses defaults if None.
        normalize: If True, normalize by total weight sum so output is in [0, 1].

    Returns:
        Composite reward score.

    Examples:
        >>> compute_composite_reward(1.0, 1.0, 1.0)  # Perfect response
        1.0
        >>> compute_composite_reward(0.0, 0.0, 0.0)  # Complete failure
        0.0
        >>> r = compute_composite_reward(1.0, 0.5, 1.0)  # Correct but sloppy format
        >>> 0.5 < r < 1.0
        True
    """
    if weights is None:
        weights = RewardWeights()

    total = (
        weights.correctness * correctness_reward
        + weights.format * format_reward
        + weights.language_consistency * language_reward
    )

    if normalize:
        total /= weights.total_weight()

    return total
