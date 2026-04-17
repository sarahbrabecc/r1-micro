"""
Rollout — batched response generation for GRPO training.

Uses vLLM for high-throughput generation. During each GRPO step, we need
to generate G responses for each of B prompts, producing B*G total
completions. vLLM's continuous batching makes this ~10× faster than
sequential HuggingFace generate().

Architecture choice: we run vLLM as an in-process engine (not a server)
to avoid HTTP overhead and allow direct weight sharing with the training
model. After each GRPO update, we reload the updated weights into vLLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass
class RolloutConfig:
    """Configuration for response generation."""

    group_size: int = 8
    max_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    stop_sequences: list[str] | None = None

    def __post_init__(self) -> None:
        if self.stop_sequences is None:
            self.stop_sequences = ["</answer>", "\n\nHuman:", "\n\nUser:"]


class RolloutBuffer:
    """
    Buffer for storing rollout data from a single GRPO step.

    Stores generated responses alongside their log probabilities,
    which are needed for importance sampling in the policy gradient.

    Attributes:
        prompts: Original prompt strings.
        responses: Generated response strings. Shape conceptually (B, G).
        log_probs: Per-token log probs under the generation policy.
        response_lengths: Number of tokens per response.
        rewards: Reward scores (populated after reward computation).
        advantages: Group-relative advantages (populated after advantage computation).
    """

    def __init__(self, batch_size: int, group_size: int) -> None:
        self.batch_size = batch_size
        self.group_size = group_size

        self.prompts: list[str] = []
        self.responses: list[list[str]] = []  # (B, G) nested list
        self.log_probs: list[torch.Tensor] = []
        self.response_lengths: list[list[int]] = []
        self.rewards: torch.Tensor | None = None
        self.advantages: torch.Tensor | None = None

    @property
    def total_responses(self) -> int:
        """Total number of generated responses."""
        return self.batch_size * self.group_size

    @property
    def flat_responses(self) -> list[str]:
        """Flatten (B, G) responses into a single list."""
        return [r for group in self.responses for r in group]

    def add_group(
        self,
        prompt: str,
        responses: list[str],
        log_probs: list[torch.Tensor],
        lengths: list[int],
    ) -> None:
        """Add a single prompt's group of responses to the buffer."""
        assert len(responses) == self.group_size
        self.prompts.append(prompt)
        self.responses.append(responses)
        self.log_probs.extend(log_probs)
        self.response_lengths.append(lengths)

    def clear(self) -> None:
        """Clear the buffer for the next step."""
        self.prompts = []
        self.responses = []
        self.log_probs = []
        self.response_lengths = []
        self.rewards = None
        self.advantages = None


def format_prompt(question: str, system_prompt: str | None = None) -> str:
    """
    Format a question into the chat template for generation.

    Uses a minimal system prompt that establishes the expected
    <think>/<answer> format without providing reasoning examples
    (we want reasoning to EMERGE from GRPO, not be prompted).

    Args:
        question: The math problem or incident report.
        system_prompt: Optional system prompt override.

    Returns:
        Formatted prompt string.
    """
    if system_prompt is None:
        system_prompt = (
            "Solve the following problem. Show your reasoning inside "
            "<think>...</think> tags, then give your final answer inside "
            "<answer>...</answer> tags."
        )

    # Qwen2.5 chat template
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def format_cyber_prompt(incident_text: str) -> str:
    """
    Format a cyber incident report for ATT&CK technique classification.

    Args:
        incident_text: Free-text incident report or alert description.

    Returns:
        Formatted prompt string.
    """
    system_prompt = (
        "You are a cyber threat analyst. Analyze the following incident report "
        "and classify the attack technique(s) using MITRE ATT&CK technique IDs "
        "(e.g., T1566.001). Show your reasoning inside <think>...</think> tags, "
        "then give the most likely technique ID inside <answer>...</answer> tags."
    )
    return format_prompt(incident_text, system_prompt=system_prompt)


def generate_responses_vllm(
    prompts: list[str],
    config: RolloutConfig,
    engine: object | None = None,
) -> list[list[str]]:
    """
    Generate G responses per prompt using vLLM.

    This is a placeholder that documents the vLLM integration interface.
    The actual implementation depends on vLLM version and is wired up
    in the training script.

    Args:
        prompts: List of B formatted prompt strings.
        config: Generation configuration.
        engine: vLLM LLMEngine instance with current policy weights.

    Returns:
        Nested list of shape (B, G) containing response strings.
    """
    if engine is None:
        raise RuntimeError(
            "vLLM engine not initialized. Install vLLM and call with "
            "a configured engine instance. See scripts/train.py."
        )

    # In production, this calls:
    #   sampling_params = SamplingParams(
    #       n=config.group_size,
    #       temperature=config.temperature,
    #       top_p=config.top_p,
    #       max_tokens=config.max_tokens,
    #       stop=config.stop_sequences,
    #       logprobs=1,  # Need log probs for importance sampling
    #   )
    #   outputs = engine.generate(prompts, sampling_params)
    #   return [[o.text for o in output.outputs] for output in outputs]

    raise NotImplementedError("Stub — see scripts/train.py for the full vLLM integration.")
