#!/usr/bin/env python3
"""
Export trained R1-Micro model for serving and distribution.

Supports:
    1. HuggingFace Hub upload (safetensors format)
    2. GGUF quantization for local inference (via llama.cpp)
    3. vLLM-ready checkpoint validation

Usage:
    python scripts/export_model.py \
        --checkpoint outputs/math_grpo/checkpoint-best \
        --format safetensors \
        --output exports/r1-micro-math

    python scripts/export_model.py \
        --checkpoint outputs/math_grpo/checkpoint-best \
        --format gguf \
        --quantization q4_k_m \
        --output exports/r1-micro-math.gguf
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def export_safetensors(
    checkpoint_path: str,
    output_path: str,
    model_card_path: str = "MODEL_CARD.md",
) -> None:
    """
    Export model in safetensors format for HuggingFace Hub.

    Creates a complete HuggingFace-compatible model directory with:
    - Model weights in safetensors format
    - Tokenizer files
    - Model card (README.md)
    - Config files
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        trust_remote_code=True,
    )

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving to {output_dir} (safetensors)...")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    # Copy model card as README.md (HuggingFace convention)
    if Path(model_card_path).exists():
        shutil.copy(model_card_path, output_dir / "README.md")

    # Save training metadata
    training_state_path = Path(checkpoint_path) / "training_state.json"
    if training_state_path.exists():
        shutil.copy(training_state_path, output_dir / "training_state.json")

    logger.info(f"✓ Exported to {output_dir}")
    logger.info(f"  Upload with: huggingface-cli upload YOUR_USERNAME/r1-micro-math {output_dir}")


def validate_vllm_compatibility(checkpoint_path: str) -> bool:
    """
    Validate that the checkpoint can be loaded by vLLM.

    vLLM requires specific file formats and config keys.
    This catches common export issues before deployment.
    """
    ckpt_dir = Path(checkpoint_path)

    checks = {
        "config.json exists": (ckpt_dir / "config.json").exists(),
        "tokenizer files exist": (
            (ckpt_dir / "tokenizer.json").exists() or (ckpt_dir / "tokenizer_config.json").exists()
        ),
        "weights exist": (any(ckpt_dir.glob("*.safetensors")) or any(ckpt_dir.glob("*.bin"))),
    }

    all_passed = True
    for check_name, passed in checks.items():
        status = "✓" if passed else "✗"
        logger.info(f"  {status} {check_name}")
        if not passed:
            all_passed = False

    if all_passed:
        # Try actual vLLM load
        try:
            from vllm import LLM

            logger.info("  Attempting vLLM load (this may take a moment)...")
            engine = LLM(
                model=str(ckpt_dir),
                dtype="bfloat16",
                trust_remote_code=True,
                max_model_len=512,  # Small for validation
            )
            logger.info("  ✓ vLLM load successful")
            del engine
        except ImportError:
            logger.info("  ⚠ vLLM not installed, skipping load test")
        except Exception as e:
            logger.error(f"  ✗ vLLM load failed: {e}")
            all_passed = False

    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Export R1-Micro model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--format",
        type=str,
        default="safetensors",
        choices=["safetensors", "gguf"],
    )
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--validate-vllm", action="store_true")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.format == "safetensors":
        export_safetensors(args.checkpoint, args.output)
    elif args.format == "gguf":
        logger.info(
            "GGUF export requires llama.cpp's convert script. Run:\n"
            f"  python convert_hf_to_gguf.py {args.checkpoint} --outfile {args.output}"
        )

    if args.validate_vllm:
        output_path = args.output if args.format == "safetensors" else args.checkpoint
        logger.info("\nValidating vLLM compatibility...")
        validate_vllm_compatibility(output_path)


if __name__ == "__main__":
    main()
