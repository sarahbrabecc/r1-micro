"""
Math prompt dataset — loads GSM8K and MATH for GRPO training.

Design decision: we load prompts lazily via HuggingFace datasets
rather than preprocessing to disk. This keeps the repo lightweight
and avoids distributing derivative datasets.

The prompts are used as-is — no few-shot examples, no reasoning
demonstrations. The whole point is that reasoning should EMERGE
from GRPO, not be prompted.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def load_gsm8k_prompts(split: str = "train") -> list[dict[str, str]]:
    """
    Load GSM8K prompts with extracted numeric answers.

    GSM8K answers are formatted as:
        "reasoning steps... #### <final_number>"

    We extract the number after #### as ground truth.

    Args:
        split: Dataset split ("train" or "test").

    Returns:
        List of {"prompt": str, "answer": str, "source": str} dicts.
    """
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split=split)

    prompts = []
    for item in dataset:
        # Extract numeric answer from "#### <number>" format
        answer_parts = item["answer"].split("####")
        if len(answer_parts) >= 2:
            answer = answer_parts[-1].strip().replace(",", "")
        else:
            answer = item["answer"].strip()

        prompts.append(
            {
                "prompt": item["question"],
                "answer": answer,
                "source": "gsm8k",
            }
        )

    logger.info(f"Loaded {len(prompts)} GSM8K prompts (split={split})")
    return prompts


def load_math_prompts(
    split: str = "train",
    difficulty: list[str] | None = None,
) -> list[dict[str, str]]:
    """
    Load MATH dataset prompts.

    The MATH dataset contains competition-level math problems across
    7 categories (algebra, counting, geometry, etc.) with difficulty
    levels 1-5.

    For GRPO training, we start with levels 1-3 to ensure sufficient
    positive reward signal. Higher levels can be added after the model
    develops basic reasoning.

    Args:
        split: Dataset split.
        difficulty: List of difficulty levels to include (e.g., ["1", "2", "3"]).

    Returns:
        List of prompt dicts.
    """
    from datasets import load_dataset

    from r1_micro.rewards.math_reward import extract_answer

    dataset = load_dataset("lighteval/MATH", split=split)

    if difficulty is None:
        difficulty = ["1", "2", "3"]  # Start with easier problems

    prompts = []
    for item in dataset:
        level = str(item.get("level", "")).replace("Level ", "")
        if level in difficulty:
            solution = item["solution"]
            prompts.append(
                {
                    "prompt": item["problem"],
                    "answer": extract_answer(solution) or solution,
                    "source": "math",
                    "level": level,
                    "type": item.get("type", "unknown"),
                }
            )

    logger.info(f"Loaded {len(prompts)} MATH prompts (split={split}, difficulty={difficulty})")
    return prompts


def create_combined_math_dataset(
    gsm8k_weight: float = 0.7,
    math_weight: float = 0.3,
    max_total: int | None = None,
) -> list[dict[str, str]]:
    """
    Create a combined math training dataset.

    We weight GSM8K more heavily because:
    1. The answers are always single numbers (clean reward signal)
    2. Problems are more tractable for a 1.5B model
    3. Larger dataset provides more diverse prompts

    MATH problems are included for curriculum diversity.

    Args:
        gsm8k_weight: Fraction of dataset from GSM8K.
        math_weight: Fraction from MATH.
        max_total: Maximum total prompts (None = all).

    Returns:
        Combined and shuffled list of prompt dicts.
    """
    import random

    gsm8k = load_gsm8k_prompts("train")
    math = load_math_prompts("train")

    if max_total:
        n_gsm8k = int(max_total * gsm8k_weight)
        n_math = max_total - n_gsm8k
        gsm8k = random.sample(gsm8k, min(n_gsm8k, len(gsm8k)))
        math = random.sample(math, min(n_math, len(math)))

    combined = gsm8k + math
    random.shuffle(combined)

    logger.info(
        f"Combined dataset: {len(combined)} prompts ({len(gsm8k)} GSM8K + {len(math)} MATH)"
    )
    return combined
