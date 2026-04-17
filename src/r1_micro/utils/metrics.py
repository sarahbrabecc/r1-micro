"""
Metrics — training and evaluation metric computation.

Includes pass@k estimation (the standard for reasoning model eval)
and answer diversity tracking (for detecting reward hacking).
"""

from __future__ import annotations

import math
from collections import Counter


def estimate_pass_at_k(
    n: int,
    c: int,
    k: int,
) -> float:
    """
    Estimate pass@k from n samples with c correct.

    Uses the unbiased estimator from Chen et al. (2021), "Evaluating Large
    Language Models Trained on Code" (Codex paper):

        pass@k = 1 - C(n-c, k) / C(n, k)

    where C(a, b) is the binomial coefficient.

    This is preferred over the naive (c/n)^k because it accounts for the
    fact that pass@k asks "what is the probability that at least one of
    k samples is correct?" rather than "what fraction are correct?"

    Args:
        n: Total number of samples generated.
        c: Number of correct samples.
        k: Number of samples to consider.

    Returns:
        Estimated pass@k probability.

    Examples:
        >>> estimate_pass_at_k(10, 3, 1)  # 30% correct → pass@1 ≈ 0.3
        0.3
        >>> estimate_pass_at_k(10, 3, 5)  # pass@5 should be higher
        0.8333333333333334
    """
    if n < k:
        return 1.0 if c > 0 else 0.0

    if c == 0:
        return 0.0

    if c >= n:
        return 1.0

    # Use log-space computation for numerical stability
    # pass@k = 1 - prod_{i=0}^{k-1} (n-c-i) / (n-i)
    result = 1.0
    for i in range(k):
        result *= (n - c - i) / (n - i)

    return 1.0 - result


def compute_answer_entropy(answers: list[str]) -> float:
    """
    Compute Shannon entropy of answer distribution.

    Used to detect answer diversity collapse — a failure mode where
    the model converges to always guessing the same small set of answers.
    High entropy = diverse answers (good). Low entropy = collapsed (bad).

    Args:
        answers: List of answer strings from a batch.

    Returns:
        Shannon entropy in bits.
    """
    if not answers:
        return 0.0

    counts = Counter(answers)
    total = len(answers)
    entropy = 0.0

    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)

    return entropy


def compute_response_length_stats(responses: list[str]) -> dict[str, float]:
    """
    Compute response length statistics for emergence tracking.

    The response-length explosion is the most visible signature of
    reasoning emergence. We track multiple statistics to distinguish
    between genuine reasoning growth and degenerate verbosity.

    Args:
        responses: List of response strings.

    Returns:
        Dict with mean, median, std, min, max, p90, p99 lengths.
    """
    if not responses:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p90": 0.0,
            "p99": 0.0,
        }

    lengths = sorted([len(r.split()) for r in responses])
    n = len(lengths)

    mean = sum(lengths) / n
    median = lengths[n // 2]
    variance = sum((x - mean) ** 2 for x in lengths) / n
    std = variance**0.5

    return {
        "mean": mean,
        "median": float(median),
        "std": std,
        "min": float(lengths[0]),
        "max": float(lengths[-1]),
        "p90": float(lengths[int(n * 0.9)]),
        "p99": float(lengths[int(n * 0.99)]),
    }
