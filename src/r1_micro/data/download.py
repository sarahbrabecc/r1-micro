"""Cross-platform data download helpers."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

from r1_micro.data.cyber_prompts import build_dataset

logger = logging.getLogger(__name__)

ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
)


def download_file(url: str, destination: Path) -> None:
    """Download a file if it does not already exist."""
    if destination.exists():
        logger.info("Already present: %s", destination)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, destination)
    urllib.request.urlretrieve(url, destination)


def ensure_datasets(data_dir: Path) -> None:
    """Prepare local artifacts required by the project."""
    attack_path = data_dir / "enterprise-attack.json"
    cyber_path = data_dir / "cyber_prompts.jsonl"

    download_file(ATTACK_URL, attack_path)
    if cyber_path.exists():
        logger.info("Already present: %s", cyber_path)
    else:
        logger.info("Generating cyber prompts at %s", cyber_path)
        build_dataset(str(cyber_path))

    logger.info("Math datasets are downloaded lazily by the Hugging Face datasets library")
