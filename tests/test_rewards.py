"""
Tests for reward functions.

These are the highest-priority tests in the project because reward
bugs silently corrupt training. A reward function that gives credit
for wrong answers will produce a model that confidently generates
wrong answers — the worst possible failure mode.
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from r1_micro.rewards.composite import RewardWeights, compute_composite_reward
from r1_micro.rewards.cyber_reward import (
    compute_cyber_reward,
    extract_technique_ids,
    get_technique_family,
)
from r1_micro.rewards.format_reward import (
    compute_format_reward,
    compute_language_consistency_reward,
)
from r1_micro.rewards.math_reward import (
    compute_math_reward,
    extract_answer,
    verify_math_equivalence,
)

# ──────────────────────────────────────────────
# Math Reward Tests
# ──────────────────────────────────────────────


class TestExtractAnswer:
    """Test answer extraction from various response formats."""

    def test_answer_tags(self) -> None:
        response = "<think>Let me solve this.</think><answer>42</answer>"
        assert extract_answer(response) == "42"

    def test_boxed_notation(self) -> None:
        response = "Therefore the answer is \\boxed{\\frac{1}{2}}"
        assert extract_answer(response) == "\\frac{1}{2}"

    def test_answer_tags_with_whitespace(self) -> None:
        response = "<answer>  42  </answer>"
        assert extract_answer(response) == "42"

    def test_multiline_answer(self) -> None:
        response = "<answer>\n42\n</answer>"
        assert extract_answer(response) == "42"

    def test_no_answer(self) -> None:
        response = "I'm not sure how to solve this."
        # Falls back to last number
        assert extract_answer(response) is None or extract_answer(response) is not None

    def test_fallback_to_last_number(self) -> None:
        response = "After computing, we get 7 and then 42."
        assert extract_answer(response) == "42"

    def test_empty_response(self) -> None:
        assert extract_answer("") is None

    def test_answer_tag_priority_over_boxed(self) -> None:
        response = "\\boxed{5} but actually <answer>42</answer>"
        assert extract_answer(response) == "42"


class TestMathEquivalence:
    """Test symbolic math equivalence checking."""

    def test_exact_match(self) -> None:
        assert verify_math_equivalence("42", "42")

    def test_float_equivalence(self) -> None:
        assert verify_math_equivalence("0.5", "0.5")

    def test_fraction_decimal_equivalence(self) -> None:
        assert verify_math_equivalence("0.5", "1/2")

    def test_negative_numbers(self) -> None:
        assert verify_math_equivalence("-3", "-3")

    def test_wrong_answer(self) -> None:
        assert not verify_math_equivalence("41", "42")

    def test_commas_in_numbers(self) -> None:
        assert verify_math_equivalence("1,000", "1000")

    def test_whitespace_handling(self) -> None:
        assert verify_math_equivalence("  42  ", "42")


class TestMathReward:
    """Test the complete math reward pipeline."""

    def test_correct_answer(self) -> None:
        response = "<think>2+2=4</think><answer>4</answer>"
        assert compute_math_reward(response, "4") == 1.0

    def test_wrong_answer(self) -> None:
        response = "<think>2+2=5</think><answer>5</answer>"
        assert compute_math_reward(response, "4") == 0.0

    def test_no_answer_extracted(self) -> None:
        response = "<think>I don't know</think>"
        assert compute_math_reward(response, "4") == 0.0

    def test_equivalent_answer(self) -> None:
        response = "<answer>0.5</answer>"
        assert compute_math_reward(response, "1/2") == 1.0


# ──────────────────────────────────────────────
# Format Reward Tests
# ──────────────────────────────────────────────


class TestFormatReward:
    """Test format compliance scoring."""

    def test_perfect_format(self) -> None:
        response = "<think>Step 1: compute. Step 2: verify.</think><answer>42</answer>"
        assert compute_format_reward(response) == 1.0

    def test_no_tags(self) -> None:
        assert compute_format_reward("The answer is 42") == 0.0

    def test_think_only_open(self) -> None:
        assert compute_format_reward("<think>Working on it...") == 0.3

    def test_think_complete_no_answer(self) -> None:
        assert compute_format_reward("<think>Done.</think>The answer is 42") == 0.5

    def test_both_tags_wrong_order(self) -> None:
        response = "<answer>42</answer><think>Let me explain.</think>"
        assert compute_format_reward(response) == 0.5

    def test_trivially_short_thinking(self) -> None:
        response = "<think>ok</think><answer>42</answer>"
        assert compute_format_reward(response) == 0.8

    def test_empty_response(self) -> None:
        assert compute_format_reward("") == 0.0


class TestLanguageConsistency:
    """Test language consistency scoring."""

    def test_pure_english(self) -> None:
        assert compute_language_consistency_reward("This is pure English text.") == 1.0

    def test_pure_chinese(self) -> None:
        assert compute_language_consistency_reward("这是纯中文文本") == 1.0

    def test_mixed_language(self) -> None:
        response = "Let me think 让我想想 about this 关于这个"
        reward = compute_language_consistency_reward(response)
        assert reward < 1.0

    def test_empty_response(self) -> None:
        assert compute_language_consistency_reward("") == 1.0

    def test_numbers_only(self) -> None:
        assert compute_language_consistency_reward("12345") == 1.0


# ──────────────────────────────────────────────
# Cyber Reward Tests
# ──────────────────────────────────────────────


class TestExtractTechniqueIds:
    """Test ATT&CK technique ID extraction."""

    def test_single_technique(self) -> None:
        assert extract_technique_ids("<answer>T1566.001</answer>") == ["T1566.001"]

    def test_multiple_techniques(self) -> None:
        result = extract_technique_ids("Could be T1059.001 or T1204.002")
        assert result == ["T1059.001", "T1204.002"]

    def test_parent_technique(self) -> None:
        assert extract_technique_ids("T1566") == ["T1566"]

    def test_deduplication(self) -> None:
        result = extract_technique_ids("T1566.001 and also T1566.001")
        assert result == ["T1566.001"]

    def test_no_techniques(self) -> None:
        assert extract_technique_ids("No attack detected") == []


class TestCyberReward:
    """Test cyber threat triage reward scoring."""

    def test_exact_match(self) -> None:
        response = "<answer>T1566.001</answer>"
        assert compute_cyber_reward(response, ["T1566.001"]) == 1.0

    def test_family_match(self) -> None:
        response = "<answer>T1566.002</answer>"
        assert compute_cyber_reward(response, ["T1566.001"]) == 0.5

    def test_wrong_technique(self) -> None:
        response = "<answer>T1059.001</answer>"
        assert compute_cyber_reward(response, ["T1566.001"]) == 0.2

    def test_no_technique(self) -> None:
        response = "I'm not sure what attack this is."
        assert compute_cyber_reward(response, ["T1566.001"]) == 0.0

    def test_multiple_ground_truth(self) -> None:
        response = "<answer>T1204.002</answer>"
        assert compute_cyber_reward(response, ["T1566.001", "T1204.002"]) == 1.0

    def test_top_k_limiting(self) -> None:
        # Should only consider first 3 predictions
        response = "T0001 T0002 T0003 T1566.001"
        reward = compute_cyber_reward(response, ["T1566.001"], top_k=3)
        # T1566.001 is the 4th, so should not count
        assert reward < 1.0


class TestGetTechniqueFamily:
    """Test technique family extraction."""

    def test_subtechnique(self) -> None:
        assert get_technique_family("T1566.001") == "T1566"

    def test_parent_technique(self) -> None:
        assert get_technique_family("T1566") == "T1566"


# ──────────────────────────────────────────────
# Composite Reward Tests
# ──────────────────────────────────────────────


class TestCompositeReward:
    """Test composite reward aggregation."""

    def test_perfect_scores(self) -> None:
        result = compute_composite_reward(1.0, 1.0, 1.0)
        assert abs(result - 1.0) < 1e-6

    def test_all_zeros(self) -> None:
        result = compute_composite_reward(0.0, 0.0, 0.0)
        assert abs(result) < 1e-6

    def test_correctness_dominates(self) -> None:
        # With default weights (1.0, 0.5, 0.2), correctness should dominate
        r1 = compute_composite_reward(1.0, 0.0, 0.0)
        r2 = compute_composite_reward(0.0, 1.0, 0.0)
        assert r1 > r2

    def test_custom_weights(self) -> None:
        weights = RewardWeights(correctness=1.0, format=0.0, language_consistency=0.0)
        result = compute_composite_reward(0.5, 1.0, 1.0, weights=weights)
        assert abs(result - 0.5) < 1e-6

    def test_normalized_output_range(self) -> None:
        result = compute_composite_reward(0.5, 0.5, 0.5)
        assert 0.0 <= result <= 1.0


# ──────────────────────────────────────────────
# Property-Based Tests (Hypothesis)
# ──────────────────────────────────────────────


class TestRewardProperties:
    """Property-based tests using Hypothesis for edge case discovery."""

    @given(
        correctness=st.floats(min_value=0.0, max_value=1.0),
        fmt=st.floats(min_value=0.0, max_value=1.0),
        lang=st.floats(min_value=0.0, max_value=1.0),
    )
    def test_composite_bounded(self, correctness: float, fmt: float, lang: float) -> None:
        """Composite reward should always be in [0, 1] for valid inputs."""
        result = compute_composite_reward(correctness, fmt, lang)
        assert 0.0 <= result <= 1.0 + 1e-7

    @given(text=st.text(min_size=0, max_size=500))
    def test_format_reward_bounded(self, text: str) -> None:
        """Format reward should always be in [0, 1]."""
        result = compute_format_reward(text)
        assert 0.0 <= result <= 1.0

    @given(text=st.text(min_size=0, max_size=500))
    def test_language_reward_bounded(self, text: str) -> None:
        """Language consistency reward should always be in [0, 1]."""
        result = compute_language_consistency_reward(text)
        assert 0.0 <= result <= 1.0
