#!/usr/bin/env python3
"""Generate the synthetic cyber triage dataset."""

from __future__ import annotations

import argparse
import logging

from r1_micro.data.cyber_prompts import build_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare the cyber triage dataset")
    parser.add_argument("--output", type=str, default="data/cyber_prompts.jsonl")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    count = build_dataset(args.output)
    print(f"Generated {count} cyber triage prompts")


if __name__ == "__main__":
    main()
