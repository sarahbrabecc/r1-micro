"""
Logging utilities — W&B integration and structured console logging.

Centralizes all logging configuration so training scripts don't
need to manage logging setup. Uses Rich for console output.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any


def setup_logging(
    level: str = "INFO",
    log_file: str | None = None,
) -> None:
    """
    Configure structured logging with Rich console output.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to write logs to file.
    """
    handlers: list[logging.Handler] = []

    # Console handler with formatting
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handlers.append(console)

    # File handler if requested
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            )
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        handlers=handlers,
        force=True,
    )

    # Quiet down noisy libraries
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def init_wandb(
    project: str = "r1-micro",
    name: str | None = None,
    config: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    enabled: bool = True,
) -> Any:
    """
    Initialize Weights & Biases run.

    Returns the wandb run object, or None if disabled.

    Args:
        project: W&B project name.
        name: Run name (auto-generated if None).
        config: Hyperparameter dict to log.
        tags: List of tags for filtering.
        enabled: If False, returns None without initializing.
    """
    if not enabled:
        return None

    try:
        import wandb

        run = wandb.init(
            project=project,
            name=name,
            config=config,
            tags=tags or [],
            save_code=True,
        )
        return run
    except ImportError:
        logging.getLogger(__name__).warning("wandb not installed. Install with: pip install wandb")
        return None
