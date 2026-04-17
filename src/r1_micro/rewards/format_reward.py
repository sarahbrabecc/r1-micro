"""
Format reward — scores structural compliance with the reasoning format.

The expected format is:
    <think>
    [reasoning chain here]
    </think>
    <answer>
    [final answer here]
    </answer>

Graduated scoring:
    0.0 — No tags at all
    0.3 — Has <think> but missing </think> or <answer>
    0.5 — Has <think>...</think> but no <answer>...</answer>
    0.8 — Has both tag pairs but ordering is wrong or extra content outside
    1.0 — Perfect format: <think>...</think> then <answer>...</answer>
"""

from __future__ import annotations

import re


def compute_format_reward(response: str) -> float:
    """
    Score format compliance of a model response.

    Uses graduated scoring to provide richer signal than binary.
    This is critical for early training when the model hasn't learned
    any formatting yet — binary rewards would provide zero gradient.

    Args:
        response: The full model response string.

    Returns:
        Float reward between 0.0 and 1.0.

    Examples:
        >>> compute_format_reward("<think>Let me solve this.</think><answer>42</answer>")
        1.0
        >>> compute_format_reward("<think>Working on it...</think>The answer is 42")
        0.5
        >>> compute_format_reward("The answer is 42")
        0.0
    """
    has_think_open = "<think>" in response
    has_think_close = "</think>" in response
    has_answer_open = "<answer>" in response
    has_answer_close = "</answer>" in response

    # No tags at all
    if not has_think_open:
        return 0.0

    # Has opening think but incomplete
    if has_think_open and not has_think_close:
        return 0.3

    # Has complete think block but no answer block
    if has_think_open and has_think_close and not has_answer_open:
        return 0.5

    # Has think block and partial answer
    if has_think_open and has_think_close and has_answer_open and not has_answer_close:
        return 0.6

    # Has both complete blocks — check ordering
    if all([has_think_open, has_think_close, has_answer_open, has_answer_close]):
        think_end = response.index("</think>")
        answer_start = response.index("<answer>")

        # Think must come before answer
        if think_end > answer_start:
            return 0.5  # Both present but wrong order

        # Check for substantial content in think block
        think_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
        if think_match:
            think_content = think_match.group(1).strip()
            if len(think_content) < 5:
                return 0.8  # Tags correct but thinking is trivially short

        return 1.0

    return 0.3


def compute_language_consistency_reward(response: str) -> float:
    """
    Penalize mid-response language switching.

    Multilingual base models (especially Qwen) frequently switch between
    English and Chinese mid-response during early GRPO training. This
    reward encourages consistent language use.

    We use a simple heuristic: count the fraction of CJK characters.
    If the response is mostly English (< 5% CJK) or mostly CJK (> 95%),
    it's consistent. Mixed responses are penalized proportionally.

    Args:
        response: The full model response string.

    Returns:
        Float reward between 0.0 and 1.0.
    """
    if not response:
        return 1.0

    # Count CJK characters (Chinese, Japanese, Korean Unicode blocks)
    cjk_count = sum(
        1
        for c in response
        if "\u4e00" <= c <= "\u9fff"  # CJK Unified Ideographs
        or "\u3040" <= c <= "\u309f"  # Hiragana
        or "\u30a0" <= c <= "\u30ff"  # Katakana
        or "\uac00" <= c <= "\ud7af"  # Hangul
    )

    total_alpha = sum(1 for c in response if c.isalpha())
    if total_alpha == 0:
        return 1.0

    cjk_ratio = cjk_count / total_alpha

    # Consistent if mostly one language
    if cjk_ratio < 0.05 or cjk_ratio > 0.95:
        return 1.0

    # Linear penalty for mixed language
    # Most mixed at 0.5, which gives reward = 0.0
    consistency = 1.0 - 2.0 * min(cjk_ratio, 1.0 - cjk_ratio)
    return max(0.0, consistency)
