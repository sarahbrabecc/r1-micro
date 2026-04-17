"""
Tests for GRPO training logic.

Focuses on the mathematical correctness of advantage computation
and the Dr. GRPO length correction — the two components where
a bug would silently corrupt the entire training run.
"""

from __future__ import annotations

import torch

from r1_micro.training.dr_grpo import (
    apply_length_normalization,
    compute_dr_grpo_advantages,
    compute_token_level_kl,
)
from r1_micro.training.grpo_trainer import GRPOConfig, GRPOTrainer


class TestGroupAdvantages:
    """Test GRPO advantage computation."""

    def test_zero_centered(self) -> None:
        """Advantages within a group should sum to approximately zero."""
        rewards = torch.tensor([[1.0, 0.5, 0.0, 0.8]])
        adv = compute_dr_grpo_advantages(rewards)
        assert abs(adv.sum().item()) < 1e-5

    def test_correct_ranking(self) -> None:
        """Higher rewards should produce higher advantages."""
        rewards = torch.tensor([[1.0, 0.5, 0.0, 0.8]])
        adv = compute_dr_grpo_advantages(rewards)
        # Reward order: 1.0 > 0.8 > 0.5 > 0.0
        # Advantage order should match
        assert adv[0, 0] > adv[0, 3] > adv[0, 1] > adv[0, 2]

    def test_identical_rewards(self) -> None:
        """Identical rewards should produce zero advantages (no gradient signal)."""
        rewards = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        adv = compute_dr_grpo_advantages(rewards)
        assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-5)

    def test_batch_independence(self) -> None:
        """Advantages for each prompt should be computed independently."""
        rewards = torch.tensor(
            [
                [1.0, 0.0],
                [0.5, 0.5],
            ]
        )
        adv = compute_dr_grpo_advantages(rewards)
        # Second row should be all zeros (identical rewards)
        assert torch.allclose(adv[1], torch.zeros(2), atol=1e-5)
        # First row should be non-zero
        assert not torch.allclose(adv[0], torch.zeros(2), atol=1e-5)

    def test_biased_vs_unbiased_variance(self) -> None:
        """Bessel's correction should produce different results for small groups."""
        rewards = torch.tensor([[1.0, 0.0]])  # G=2, where correction matters most
        adv_biased = compute_dr_grpo_advantages(rewards, use_unbiased_variance=False)
        adv_unbiased = compute_dr_grpo_advantages(rewards, use_unbiased_variance=True)
        # Both should be zero-centered but with different scales
        assert abs(adv_biased.mean().item()) < 1e-5
        assert abs(adv_unbiased.mean().item()) < 1e-5
        # Unbiased should have smaller magnitude (larger std denominator)
        assert adv_unbiased.abs().max() < adv_biased.abs().max()


class TestLengthNormalization:
    """Test Dr. GRPO length normalization."""

    def test_longer_response_equal_loss(self) -> None:
        """After normalization, a longer response with the same per-token loss
        should have the same per-response loss as a shorter one."""
        short_loss = torch.ones(1, 10)  # 10 tokens
        long_loss = torch.ones(1, 100)  # 100 tokens

        short_norm = apply_length_normalization(short_loss, torch.tensor([10]))
        long_norm = apply_length_normalization(long_loss, torch.tensor([100]))

        assert torch.allclose(short_norm, long_norm)

    def test_without_normalization_length_bias(self) -> None:
        """Without normalization, longer responses get higher loss (the bug)."""
        short_loss = torch.ones(1, 10)
        long_loss = torch.ones(1, 100)

        short_sum = short_loss.sum()
        long_sum = long_loss.sum()

        # This is the problem Dr. GRPO fixes
        assert long_sum > short_sum

    def test_attention_mask(self) -> None:
        """Padding tokens should not contribute to loss."""
        loss = torch.ones(1, 10)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])  # 5 real, 5 padding

        result = apply_length_normalization(loss, torch.tensor([5]), attention_mask=mask)
        assert abs(result.item() - 1.0) < 1e-6  # 5 * 1.0 / 5 = 1.0

    def test_zero_length_clamped(self) -> None:
        """Zero-length responses should not cause division by zero."""
        loss = torch.ones(1, 5)
        result = apply_length_normalization(loss, torch.tensor([0]))
        assert torch.isfinite(result).all()


class TestTokenLevelKL:
    """Test KL divergence computation."""

    def test_identical_distributions(self) -> None:
        """KL between identical distributions should be zero."""
        logprobs = torch.randn(2, 10)
        kl = compute_token_level_kl(logprobs, logprobs)
        assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-5)

    def test_non_negative(self) -> None:
        """KL divergence should always be non-negative."""
        policy = torch.randn(4, 20)
        ref = torch.randn(4, 20)
        kl = compute_token_level_kl(policy, ref)
        assert (kl >= -1e-6).all()

    def test_attention_mask_zeros_padding(self) -> None:
        """KL at padding positions should be zero."""
        policy = torch.randn(1, 5)
        ref = torch.randn(1, 5)
        mask = torch.tensor([[1, 1, 1, 0, 0]])
        kl = compute_token_level_kl(policy, ref, attention_mask=mask)
        assert kl[0, 3].item() == 0.0
        assert kl[0, 4].item() == 0.0


class TestGRPOConfig:
    """Test configuration defaults and validation."""

    def test_default_config(self) -> None:
        config = GRPOConfig()
        assert config.group_size == 8
        assert config.dr_grpo is True
        assert config.kl_coeff == 0.04

    def test_effective_batch_size(self) -> None:
        config = GRPOConfig(batch_size=128, group_size=8)
        effective = config.batch_size * config.group_size
        assert effective == 1024  # 128 prompts x 8 responses each


class TestReasoningPatternDetection:
    """Test emergent behavior detection (used for W&B logging)."""

    def setup_method(self) -> None:
        """Create a minimal trainer for testing pattern detection."""
        self.config = GRPOConfig()
        # We only need the trainer instance for pattern detection
        self.trainer = GRPOTrainer.__new__(GRPOTrainer)
        self.trainer.config = self.config

    def test_chain_of_thought(self) -> None:
        response = "Step 1: compute the derivative. Therefore, f'(x) = 2x."
        patterns = self.trainer.detect_reasoning_patterns(response)
        assert patterns["chain_of_thought"] is True

    def test_self_verification(self) -> None:
        response = "The answer is 42. Let me verify: 6 x 7 = 42. Correct."
        patterns = self.trainer.detect_reasoning_patterns(response)
        assert patterns["self_verification"] is True

    def test_backtracking(self) -> None:
        response = "x = 5. Wait, that's wrong. Let me reconsider. x = 7."
        patterns = self.trainer.detect_reasoning_patterns(response)
        assert patterns["backtracking"] is True

    def test_no_patterns(self) -> None:
        response = "42"
        patterns = self.trainer.detect_reasoning_patterns(response)
        assert not any(patterns.values())
