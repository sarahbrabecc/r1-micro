"""
Tests for format parsing — edge cases that break naive regex.

These tests are important because format reward bugs cause the model
to learn broken formatting patterns that are hard to unlearn.
"""

from __future__ import annotations

from r1_micro.rewards.format_reward import compute_format_reward


class TestFormatEdgeCases:
    """Edge cases discovered during development."""

    def test_nested_think_tags(self) -> None:
        """Model sometimes generates nested tags."""
        response = "<think><think>reasoning</think></think><answer>42</answer>"
        reward = compute_format_reward(response)
        # Should still get credit — outer tags are valid
        assert reward > 0.0

    def test_multiple_answer_blocks(self) -> None:
        """Model may output multiple answers."""
        response = "<think>work</think><answer>41</answer><answer>42</answer>"
        reward = compute_format_reward(response)
        assert reward > 0.0  # First answer block is valid

    def test_html_entities_in_content(self) -> None:
        """Math content may contain < > characters."""
        response = "<think>Since x > 5 and y < 3, we get...</think><answer>42</answer>"
        reward = compute_format_reward(response)
        assert reward == 1.0

    def test_unicode_in_tags(self) -> None:
        """Chinese/Japanese content inside tags."""
        response = "<think>让我想想这个问题</think><answer>42</answer>"
        reward = compute_format_reward(response)
        assert reward > 0.0

    def test_very_long_think_block(self) -> None:
        """Very long reasoning should not break parsing."""
        long_reasoning = "Step " + ". Step ".join(str(i) for i in range(100))
        response = f"<think>{long_reasoning}</think><answer>42</answer>"
        reward = compute_format_reward(response)
        assert reward == 1.0

    def test_whitespace_variations(self) -> None:
        """Tags with various whitespace."""
        response = "<think>\n\n  reasoning  \n\n</think>\n\n<answer>\n42\n</answer>"
        reward = compute_format_reward(response)
        assert reward == 1.0

    def test_empty_answer_block(self) -> None:
        """Empty answer block — model generated tags but no content."""
        response = "<think>working...</think><answer></answer>"
        reward = compute_format_reward(response)
        # Tags are structurally correct even if answer is empty
        assert reward >= 0.8

    def test_text_before_think(self) -> None:
        """Some preamble before the think block."""
        response = "Sure, let me solve this.\n<think>Step 1...</think><answer>42</answer>"
        reward = compute_format_reward(response)
        # Should still get high reward — structure is correct
        assert reward >= 0.8
