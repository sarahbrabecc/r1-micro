"""
GRPO Trainer — Group Relative Policy Optimization for reasoning emergence.

Implements the core GRPO algorithm from DeepSeek-R1 (arXiv 2501.12948) with the
Dr. GRPO variance correction (arXiv 2503.20783). Unlike PPO, GRPO computes
advantages within a group of sampled responses to the same prompt, eliminating
the need for a separate value network.

Algorithm:
    For each prompt x_i in the batch:
        1. Sample G responses {o_1, ..., o_G} from the current policy π_θ
        2. Score each response with the reward function R(x_i, o_j)
        3. Compute group-relative advantages: A_j = (R_j - mean(R)) / std(R)
        4. Apply Dr. GRPO correction: divide per-token loss by response length
        5. Update θ via clipped policy gradient with KL penalty to reference policy

The "aha moment" emerges when the model spontaneously develops:
    - Chain-of-thought reasoning (unprompted)
    - Self-verification ("let me check...")
    - Backtracking ("wait, that's wrong...")

These behaviors are tracked via W&B logging of response patterns.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""

    # Model
    model_name: str = "Qwen/Qwen2.5-1.5B"
    max_response_length: int = 2048

    # GRPO-specific
    group_size: int = 8  # G: number of responses sampled per prompt
    kl_coeff: float = 0.04  # β: KL penalty coefficient
    clip_eps: float = 0.2  # PPO-style clipping epsilon
    dr_grpo: bool = True  # Enable Dr. GRPO length correction

    # Training
    learning_rate: float = 1e-6
    batch_size: int = 128  # Number of prompts per batch
    max_steps: int = 2000
    warmup_steps: int = 50
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0

    # Rewards
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "correctness": 1.0,
            "format": 0.5,
            "language_consistency": 0.2,
        }
    )

    # Logging
    log_interval: int = 10
    save_interval: int = 200
    eval_interval: int = 100

    # Infrastructure
    device: str = "auto"
    seed: int = 42
    output_dir: str = "outputs/grpo"
    wandb_project: str = "r1-micro"
    wandb_enabled: bool = True


class GRPOTrainer:
    """
    Group Relative Policy Optimization trainer.

    This is the core training loop that implements the GRPO algorithm.
    The key insight: by sampling multiple responses per prompt and computing
    relative advantages, we avoid training a value network entirely.
    """

    def __init__(
        self,
        config: GRPOConfig,
        policy_model: torch.nn.Module,
        ref_model: torch.nn.Module,
        tokenizer: Any,
        reward_fn: Any,
        train_prompts: list[str],
    ) -> None:
        self.config = config
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.train_prompts = train_prompts

        self.optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

        self._step = 0
        self._metrics: dict[str, list[float]] = {
            "loss": [],
            "reward_mean": [],
            "reward_std": [],
            "kl_divergence": [],
            "response_length_mean": [],
            "format_compliance_rate": [],
        }

    def compute_group_advantages(self, rewards: Tensor) -> Tensor:
        """
        Compute advantages relative to the group.

        Given rewards of shape (batch_size, group_size), compute:
            A_j = (R_j - mean(R_group)) / (std(R_group) + eps)

        This is the core GRPO mechanism: no value network needed,
        advantages are computed purely within-group.

        Args:
            rewards: Shape (B, G) — reward scores for each response in each group.

        Returns:
            advantages: Shape (B, G) — normalized advantages.
        """
        group_mean = rewards.mean(dim=-1, keepdim=True)
        group_std = rewards.std(dim=-1, keepdim=True)

        # Avoid division by zero for groups with identical rewards
        advantages = (rewards - group_mean) / (group_std + 1e-8)
        return advantages

    def compute_policy_loss(
        self,
        logprobs_policy: Tensor,
        logprobs_old: Tensor,
        logprobs_ref: Tensor,
        advantages: Tensor,
        response_lengths: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """
        Compute the GRPO policy gradient loss with optional Dr. GRPO correction.

        The loss has two components:
            1. Clipped policy gradient (standard PPO-style)
            2. KL penalty against the frozen reference model

        The Dr. GRPO correction (arXiv 2503.20783) divides per-token loss by
        response length to remove the implicit length bias in GRPO. Without
        this, models learn to be verbose rather than correct — a subtle but
        critical failure mode.

        Args:
            logprobs_policy: Per-token log probs under current policy. Shape (B*G, T).
            logprobs_old: Per-token log probs under the sampling policy. Shape (B*G, T).
            logprobs_ref: Per-token log probs under the reference model. Shape (B*G, T).
            advantages: Per-response advantages. Shape (B*G,).
            response_lengths: Number of tokens per response. Shape (B*G,).

        Returns:
            loss: Scalar loss tensor.
            metrics: Dict of metric values for logging.
        """
        # Log ratio for importance sampling
        log_ratio = logprobs_policy - logprobs_old
        ratio = torch.exp(log_ratio)

        # Clipped surrogate objective
        clipped_ratio = torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps)

        # Per-token advantages (broadcast response-level advantages to token level)
        # advantages shape: (B*G,) -> need to align with (B*G, T)
        adv_expanded = advantages.unsqueeze(-1)  # (B*G, 1)

        surrogate1 = ratio * adv_expanded
        surrogate2 = clipped_ratio * adv_expanded
        policy_loss = -torch.min(surrogate1, surrogate2)

        # Dr. GRPO correction: normalize by response length
        if self.config.dr_grpo:
            length_norm = response_lengths.unsqueeze(-1).float().clamp(min=1)
            policy_loss = policy_loss / length_norm

        # KL penalty: D_KL(π_θ || π_ref) ≈ exp(log_π_ref - log_π_θ) - (log_π_ref - log_π_θ) - 1
        # Using the Schulman approximation for stability
        kl_div = torch.exp(logprobs_ref - logprobs_policy) - (logprobs_ref - logprobs_policy) - 1

        total_loss = (policy_loss + self.config.kl_coeff * kl_div).mean()

        metrics = {
            "policy_loss": policy_loss.mean().item(),
            "kl_divergence": kl_div.mean().item(),
            "ratio_mean": ratio.mean().item(),
            "clip_fraction": ((ratio - 1).abs() > self.config.clip_eps).float().mean().item(),
        }

        return total_loss, metrics

    def detect_reasoning_patterns(self, response: str) -> dict[str, bool]:
        """
        Detect emergent reasoning behaviors in a response.

        These patterns are the "aha moment" — behaviors that emerge spontaneously
        from GRPO training without being explicitly prompted or supervised:

        - chain_of_thought: Multi-step reasoning with logical connectives
        - self_verification: The model checks its own work
        - backtracking: The model recognizes and corrects errors
        - exploration: The model considers multiple approaches

        Returns:
            Dict mapping pattern names to whether they were detected.
        """
        response_lower = response.lower()

        patterns = {
            "chain_of_thought": any(
                marker in response_lower
                for marker in [
                    "step 1",
                    "first,",
                    "therefore",
                    "thus,",
                    "so we get",
                    "which gives us",
                    "substituting",
                    "expanding",
                ]
            ),
            "self_verification": any(
                marker in response_lower
                for marker in [
                    "let me check",
                    "let me verify",
                    "to verify",
                    "double check",
                    "checking:",
                    "verification:",
                ]
            ),
            "backtracking": any(
                marker in response_lower
                for marker in [
                    "wait,",
                    "actually,",
                    "that's wrong",
                    "let me reconsider",
                    "i made an error",
                    "correction:",
                ]
            ),
            "exploration": any(
                marker in response_lower
                for marker in [
                    "alternatively,",
                    "another approach",
                    "we could also",
                    "method 1",
                    "method 2",
                    "let's try",
                ]
            ),
        }

        return patterns

    def log_step_metrics(
        self,
        step: int,
        loss: float,
        rewards: Tensor,
        responses: list[str],
        wall_time: float,
    ) -> None:
        """Log training metrics with reasoning emergence tracking."""
        # Aggregate reasoning pattern detection across batch
        pattern_counts = {
            "chain_of_thought": 0,
            "self_verification": 0,
            "backtracking": 0,
            "exploration": 0,
        }
        for resp in responses:
            patterns = self.detect_reasoning_patterns(resp)
            for k, v in patterns.items():
                pattern_counts[k] += int(v)

        n = len(responses) if responses else 1
        response_lengths = [len(r.split()) for r in responses]

        metrics = {
            "train/loss": loss,
            "train/reward_mean": rewards.mean().item(),
            "train/reward_std": rewards.std().item(),
            "train/response_length_mean": sum(response_lengths) / n,
            "train/response_length_max": max(response_lengths) if response_lengths else 0,
            "train/step_wall_time": wall_time,
            # Reasoning emergence metrics — the money charts
            "emergence/chain_of_thought_rate": pattern_counts["chain_of_thought"] / n,
            "emergence/self_verification_rate": pattern_counts["self_verification"] / n,
            "emergence/backtracking_rate": pattern_counts["backtracking"] / n,
            "emergence/exploration_rate": pattern_counts["exploration"] / n,
            "train/step": step,
        }

        if step % self.config.log_interval == 0:
            logger.info(
                f"Step {step}/{self.config.max_steps} | "
                f"loss={loss:.4f} | "
                f"reward={rewards.mean():.3f}±{rewards.std():.3f} | "
                f"len={sum(response_lengths) / n:.0f} | "
                f"CoT={pattern_counts['chain_of_thought']}/{n} | "
                f"verify={pattern_counts['self_verification']}/{n} | "
                f"wall={wall_time:.1f}s"
            )

        # W&B logging (when enabled)
        if self.config.wandb_enabled:
            try:
                import wandb

                wandb.log(metrics, step=step)
            except ImportError:
                pass

    def training_step(self, prompt_batch: list[str]) -> tuple[float, Tensor, list[str]]:
        """
        Execute one GRPO training step.

        This is a placeholder that documents the full algorithm flow.
        The actual implementation requires the generation infrastructure
        (vLLM for fast batched sampling) which is configured at runtime.

        Steps:
            1. For each prompt, sample G responses from current policy
            2. Score all responses with reward functions
            3. Compute group-relative advantages
            4. Compute log probs under policy, old policy, and reference
            5. Compute clipped surrogate loss + KL penalty
            6. Backward pass and optimizer step

        Returns:
            loss: Scalar loss value.
            rewards: Shape (B, G) reward tensor.
            responses: Flat list of all generated responses.
        """
        raise NotImplementedError(
            "Full training step requires vLLM generation engine. "
            "See scripts/train.py for the complete training script "
            "that wires up generation, reward scoring, and optimization."
        )

    def train(self) -> dict[str, Any]:
        """
        Main training loop.

        Returns:
            Final training metrics summary.
        """
        logger.info(f"Starting GRPO training: {self.config.max_steps} steps")
        logger.info(f"Group size: {self.config.group_size}")
        logger.info(f"Batch size: {self.config.batch_size} prompts")
        logger.info(f"Dr. GRPO correction: {self.config.dr_grpo}")
        logger.info(f"Effective samples/step: {self.config.batch_size * self.config.group_size}")

        for step in range(1, self.config.max_steps + 1):
            self._step = step
            t0 = time.monotonic()

            # Sample prompt batch
            batch_indices = torch.randint(0, len(self.train_prompts), (self.config.batch_size,))
            prompt_batch = [self.train_prompts[i] for i in batch_indices]

            # Execute training step
            loss, rewards, responses = self.training_step(prompt_batch)

            wall_time = time.monotonic() - t0
            self.log_step_metrics(step, loss, rewards, responses, wall_time)

            # Save checkpoint
            if step % self.config.save_interval == 0:
                self._save_checkpoint(step)

        return self._compile_final_metrics()

    def _save_checkpoint(self, step: int) -> None:
        """Save model checkpoint with training state."""
        save_dir = Path(self.config.output_dir) / f"checkpoint-{step}"
        save_dir.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "step": step,
                "model_state_dict": self.policy_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
                "metrics": self._metrics,
            },
            save_dir / "checkpoint.pt",
        )
        logger.info(f"Saved checkpoint at step {step} to {save_dir}")

    def _compile_final_metrics(self) -> dict[str, Any]:
        """Compile final training metrics summary."""
        return {
            "total_steps": self._step,
            "final_reward_mean": self._metrics["reward_mean"][-1]
            if self._metrics["reward_mean"]
            else 0.0,
            "config": self.config,
        }


def main() -> None:
    """
    Backwards-compatible module entrypoint.

    Historically the repo documented `python -m r1_micro.training.grpo_trainer`.
    The actual runnable implementation now lives in `r1_micro.training.runner`.
    """
    from r1_micro.training.runner import main as runner_main

    runner_main()


if __name__ == "__main__":
    main()
