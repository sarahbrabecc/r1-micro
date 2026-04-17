"""
Policy model wrapper — handles model loading, weight sync, and device management.

Provides a clean interface between the GRPO trainer and the underlying
HuggingFace model, handling:
    - Model loading with correct dtype and attention implementation
    - Weight synchronization between training and generation models
    - Gradient checkpointing for memory efficiency
    - Device placement
"""

from __future__ import annotations

import logging
import platform
from pathlib import Path
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)


def _choose_attention_implementation() -> str | None:
    """Return a portable attention implementation for the current environment."""
    if not torch.cuda.is_available():
        return None

    if platform.system() == "Windows":
        return None

    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return None

    return "flash_attention_2"


class PolicyModel(nn.Module):
    """
    Wrapper around a HuggingFace causal LM for GRPO training.

    Adds gradient checkpointing and provides utility methods
    for weight sync with the vLLM generation engine.
    """

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()

        from transformers import AutoModelForCausalLM

        torch_dtype = getattr(torch, dtype)
        attn_implementation = _choose_attention_implementation()

        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            logger.info("Gradient checkpointing enabled")

        self._param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"PolicyModel loaded: {model_name} ({self._param_count / 1e6:.1f}M params, {dtype})"
        )

    def forward(self, **kwargs: Any) -> Any:
        """Forward pass through the underlying model."""
        return self.model(**kwargs)

    def generate(self, **kwargs: Any) -> Any:
        """Generate tokens (delegates to model.generate)."""
        return self.model.generate(**kwargs)

    @property
    def param_count(self) -> int:
        return self._param_count

    def get_state_dict_for_vllm(self) -> dict[str, torch.Tensor]:
        """
        Extract state dict for syncing to vLLM engine.

        After each GRPO update, we need to reload updated weights
        into the vLLM engine. This returns the state dict in the
        format vLLM expects.
        """
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model checkpoint in HuggingFace format."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        logger.info(f"Checkpoint saved to {path}")

    def compute_mfu(
        self,
        tokens_per_second: float,
        gpu_flops: float = 312e12,  # A100 bf16 peak
    ) -> float:
        """
        Compute Model FLOPs Utilization (MFU).

        MFU = actual_flops / peak_flops

        For a transformer with P parameters and sequence length S:
            flops_per_token ≈ 6 * P (forward + backward ≈ 3× forward)
            actual_flops = flops_per_token * tokens_per_second
            MFU = actual_flops / gpu_peak_flops

        Reporting MFU in the README is a strong senior engineering signal.

        Args:
            tokens_per_second: Measured training throughput.
            gpu_flops: Peak GPU FLOPS (default: A100 BF16 peak).

        Returns:
            MFU as a fraction (e.g., 0.45 = 45%).
        """
        flops_per_token = 6 * self._param_count  # Rough estimate
        actual_flops = flops_per_token * tokens_per_second
        return actual_flops / gpu_flops
