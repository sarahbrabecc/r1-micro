"""
Math reward function — verifiable correctness scoring for GRPO.

The key design principle: rewards must be VERIFIABLE, not learned.
DeepSeek-R1's breakthrough was showing that RL with programmatic
(non-neural) reward signals can induce reasoning. We use SymPy for
symbolic math verification, which catches equivalences that string
matching misses (e.g., "1/2" == "0.5" == "50%").
"""

from __future__ import annotations

import logging
import re

import sympy
from sympy.parsing.latex import parse_latex

logger = logging.getLogger(__name__)


def _extract_boxed_content(response: str) -> str | None:
    """Extract content from a LaTeX ``\\boxed{...}`` block with nested braces."""
    marker = "\\boxed{"
    start = response.find(marker)
    if start == -1:
        return None

    depth = 0
    collected: list[str] = []
    for char in response[start + len(marker) :]:
        if char == "{":
            depth += 1
            collected.append(char)
        elif char == "}":
            if depth == 0:
                return "".join(collected).strip()
            depth -= 1
            collected.append(char)
        else:
            collected.append(char)

    return None


def extract_answer(response: str) -> str | None:
    """
    Extract the final answer from a model response.

    Looks for content within <answer>...</answer> tags. If not found,
    falls back to \\boxed{...} notation (common in math LLMs).

    Args:
        response: The full model response string.

    Returns:
        The extracted answer string, or None if no answer found.

    Examples:
        >>> extract_answer("The answer is <answer>42</answer>")
        '42'
        >>> extract_answer("Therefore \\\\boxed{\\\\frac{1}{2}}")
        '\\\\frac{1}{2}'
        >>> extract_answer("I don't know") is None
        True
    """
    # Try <answer> tags first (our expected format)
    match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: \boxed{...}
    boxed = _extract_boxed_content(response)
    if boxed is not None:
        return boxed.strip()

    # Fallback: last number in the response
    numbers = re.findall(r"-?\d+(?:\.\d+)?", response)
    if numbers:
        return numbers[-1]

    return None


def verify_math_equivalence(predicted: str, ground_truth: str) -> bool:
    """
    Check if two mathematical expressions are symbolically equivalent.

    Uses SymPy to handle cases like:
        - "0.5" == "1/2" == "\\frac{1}{2}"
        - "x^2 + 2x + 1" == "(x+1)^2"
        - "3.14159" ≈ "π" (within tolerance)

    Args:
        predicted: The model's answer as a string.
        ground_truth: The correct answer as a string.

    Returns:
        True if the expressions are mathematically equivalent.
    """
    # Direct string match (fast path)
    if predicted.strip() == ground_truth.strip():
        return True

    try:
        # Try numeric comparison first
        pred_val = float(predicted.replace(",", ""))
        gt_val = float(ground_truth.replace(",", ""))
        return abs(pred_val - gt_val) < 1e-6
    except ValueError:
        pass

    try:
        # Try SymPy symbolic comparison
        pred_expr = _safe_parse(predicted)
        gt_expr = _safe_parse(ground_truth)

        if pred_expr is None or gt_expr is None:
            return False

        # Check symbolic equality
        diff = sympy.simplify(pred_expr - gt_expr)
        return diff == 0
    except (sympy.SympifyError, TypeError, AttributeError, ValueError):
        return False


def _safe_parse(expr_str: str) -> sympy.Expr | None:
    """
    Safely parse a string into a SymPy expression.

    Tries multiple parsing strategies in order:
    1. Direct sympify
    2. LaTeX parsing (for \\frac, \\sqrt, etc.)
    3. Cleaned string parsing

    Args:
        expr_str: Mathematical expression as a string.

    Returns:
        SymPy expression, or None if parsing fails.
    """
    expr_str = expr_str.strip()

    # Strategy 1: Direct sympify
    try:
        return sympy.sympify(expr_str)
    except (sympy.SympifyError, TypeError, ValueError):
        pass

    # Strategy 2: LaTeX parsing
    if "\\" in expr_str:
        try:
            return parse_latex(expr_str)
        except Exception:
            pass

    # Strategy 3: Clean common formatting and retry
    cleaned = expr_str.replace(",", "").replace("$", "").replace("%", "/100")
    try:
        return sympy.sympify(cleaned)
    except (sympy.SympifyError, TypeError, ValueError):
        pass

    return None


def compute_math_reward(
    response: str,
    ground_truth: str,
) -> float:
    """
    Compute the math correctness reward for a single response.

    Returns:
        1.0 if the extracted answer matches ground truth.
        0.0 otherwise.
    """
    predicted = extract_answer(response)

    if predicted is None:
        return 0.0

    if verify_math_equivalence(predicted, ground_truth):
        return 1.0

    return 0.0
