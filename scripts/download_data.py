#!/usr/bin/env python3
"""Cross-platform dataset setup helper."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from r1_micro.data.download import ensure_datasets


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the download CLI parser."""
    parser = argparse.ArgumentParser(description="Download and prepare R1-Micro datasets")
    parser.add_argument("--data-dir", type=str, default="data")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    ensure_datasets(Path(args.data_dir))


if __name__ == "__main__":
    main()
