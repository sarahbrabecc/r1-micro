"""
Determinism utilities — seed management and reproducibility controls.

Reproducibility is a first-class requirement for both audiences:
- IC: deterministic outputs for audit trails
- Research: exact reproduction of results

This module centralizes all seed-setting and documents the known
sources of non-determinism in the training pipeline.
"""

from __future__ import annotations

import logging
import os
import random

import torch

logger = logging.getLogger(__name__)


def set_deterministic(seed: int = 42) -> None:
    """
    Set all random seeds and enable deterministic operations.

    Known remaining sources of non-determinism even with this:
    1. vLLM sampling uses CUDA kernels that are non-deterministic
       by design (for performance). We mitigate by fixing temperature
       and top-p, but exact token sequences may vary across runs.
    2. NCCL all-reduce ordering in multi-GPU is non-deterministic.
    3. cuDNN autotuner selects different algorithms across runs.
       We disable this via torch.backends.cudnn.benchmark = False.
    4. Some PyTorch ops (scatter_add_, index_add_) are non-deterministic
       on CUDA. We enable torch.use_deterministic_algorithms where possible.

    Args:
        seed: Random seed for all generators.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic CUDA operations (may reduce performance)
    torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
    torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]

    # Enable PyTorch deterministic mode
    # Note: some operations will raise errors if no deterministic
    # implementation exists. Set warn_only=True to log instead.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        # Older PyTorch versions don't support warn_only
        torch.use_deterministic_algorithms(True)

    logger.info(f"Deterministic mode enabled with seed={seed}")
    logger.info("Note: vLLM sampling and NCCL remain non-deterministic")
