"""
Evaluation harness for trained R1-Micro checkpoints.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import yaml

logger = logging.getLogger(__name__)


def load_config(path: str | None) -> dict[str, Any]:
    """Load an optional YAML config file."""
    if path is None:
        return {}

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Eval config at {path} did not parse to a dictionary")
    return data


def evaluate_gsm8k(
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Evaluate a checkpoint on the GSM8K test set."""
    from datasets import load_dataset

    from r1_micro.rewards.math_reward import compute_math_reward
    from r1_micro.training.grpo_trainer import GRPOConfig, GRPOTrainer
    from r1_micro.training.rollout import format_prompt
    from r1_micro.utils.metrics import estimate_pass_at_k

    logger.info("Evaluating on GSM8K")
    dataset = load_dataset("openai/gsm8k", "main", split="test")

    eval_cfg = config.get("evaluation", {}).get("benchmarks", {}).get("gsm8k", {})
    num_samples = eval_cfg.get("num_samples") or len(dataset)
    pass_at_k_values = eval_cfg.get("pass_at_k", [1, 4, 8])
    temperature = eval_cfg.get("temperature", 0.7)
    max_tokens = eval_cfg.get("max_tokens", 2048)
    n_generations = max(pass_at_k_values)

    results = {
        "benchmark": "gsm8k",
        "num_problems": 0,
        "pass_at_k": {},
        "avg_response_length": 0.0,
        "reasoning_patterns": {},
    }

    correct_counts: list[int] = []
    response_lengths: list[int] = []
    pattern_totals = {
        "chain_of_thought": 0,
        "self_verification": 0,
        "backtracking": 0,
        "exploration": 0,
    }

    detector = GRPOTrainer.__new__(GRPOTrainer)
    detector.config = GRPOConfig()

    for idx, item in enumerate(dataset):
        if idx >= num_samples:
            break

        ground_truth = item["answer"].split("####")[-1].strip()
        prompt = format_prompt(item["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        n_correct = 0
        for _ in range(n_generations):
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )

            response_ids = output[0][prompt_len:]
            response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
            if compute_math_reward(response_text, ground_truth) > 0.5:
                n_correct += 1

            response_lengths.append(len(response_text.split()))
            patterns = detector.detect_reasoning_patterns(response_text)
            for key, value in patterns.items():
                pattern_totals[key] += int(value)

        correct_counts.append(n_correct)
        if (idx + 1) % 50 == 0:
            logger.info("  GSM8K: %s/%s problems evaluated", idx + 1, num_samples)

    for k in pass_at_k_values:
        results["pass_at_k"][f"pass@{k}"] = sum(
            estimate_pass_at_k(n_generations, count, k) for count in correct_counts
        ) / max(len(correct_counts), 1)

    results["num_problems"] = len(correct_counts)
    results["avg_response_length"] = sum(response_lengths) / max(len(response_lengths), 1)
    total_responses = len(correct_counts) * n_generations
    results["reasoning_patterns"] = {
        key: value / max(total_responses, 1) for key, value in pattern_totals.items()
    }

    return results


def evaluate_attack_bench(
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Evaluate a checkpoint on the prepared cyber benchmark."""
    from r1_micro.rewards.cyber_reward import extract_technique_ids, get_technique_family
    from r1_micro.training.rollout import format_cyber_prompt

    logger.info("Evaluating on ATT&CK bench")

    eval_cfg = config.get("evaluation", {}).get("benchmarks", {}).get("attack_bench", {})
    data_path = Path(eval_cfg.get("path", "data/cyber_prompts.jsonl"))
    if not data_path.exists():
        raise FileNotFoundError(
            f"ATT&CK benchmark file not found at {data_path}. Run prepare_cyber first."
        )

    max_tokens = eval_cfg.get("max_tokens", 1024)
    temperature = eval_cfg.get("temperature", 0.3)

    prompts_data: list[dict[str, Any]] = []
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            prompts_data.append(json.loads(line))

    exact_correct = 0
    family_correct = 0

    for item in prompts_data:
        prompt = format_cyber_prompt(item["prompt"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        response_ids = output[0][prompt_len:]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        predicted = extract_technique_ids(response_text)[:3]
        ground_truth = set(item["ground_truth"])
        ground_truth_families = {get_technique_family(tid) for tid in item["ground_truth"]}

        if any(pred in ground_truth for pred in predicted):
            exact_correct += 1
        if any(get_technique_family(pred) in ground_truth_families for pred in predicted):
            family_correct += 1

    total = len(prompts_data)
    return {
        "benchmark": "attack_bench",
        "num_problems": total,
        "top3_exact_accuracy": exact_correct / max(total, 1),
        "top3_family_accuracy": family_correct / max(total, 1),
    }


def print_results_table(all_results: list[dict[str, Any]]) -> str:
    """Render evaluation results as a markdown table."""
    lines = [
        "## Evaluation Results",
        "",
        "| Benchmark | Metric | Score |",
        "|-----------|--------|-------|",
    ]

    for result in all_results:
        name = result["benchmark"]
        n = result["num_problems"]
        if "pass_at_k" in result:
            for metric, score in result["pass_at_k"].items():
                lines.append(f"| {name} (n={n}) | {metric} | {score:.4f} |")
        if "top3_exact_accuracy" in result:
            lines.append(f"| {name} (n={n}) | top-3 exact | {result['top3_exact_accuracy']:.4f} |")
            lines.append(
                f"| {name} (n={n}) | top-3 family | {result['top3_family_accuracy']:.4f} |"
            )
        if "reasoning_patterns" in result:
            for pattern, rate in result["reasoning_patterns"].items():
                lines.append(f"| {name} | {pattern} rate | {rate:.4f} |")

    table = "\n".join(lines)
    print(table)
    return table


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the evaluation CLI parser."""
    parser = argparse.ArgumentParser(description="R1-Micro evaluation")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint directory")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        choices=["gsm8k", "aime_2024", "attack_bench"],
        help="Benchmarks to run",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    config = load_config(args.config)
    checkpoint = args.checkpoint or config.get("model", {}).get("checkpoint_path")
    if checkpoint is None:
        raise ValueError("A checkpoint path is required via --checkpoint or the eval config file")

    if args.output_dir is not None:
        config.setdefault("output", {})["dir"] = args.output_dir
    if args.num_samples is not None:
        config.setdefault("evaluation", {}).setdefault("benchmarks", {}).setdefault("gsm8k", {})[
            "num_samples"
        ] = args.num_samples

    configured_benchmarks: list[str] = []
    bench_cfg = config.get("evaluation", {}).get("benchmarks", {})
    if args.benchmarks:
        configured_benchmarks = args.benchmarks
    else:
        for name, settings in bench_cfg.items():
            if isinstance(settings, dict) and settings.get("enabled", True):
                configured_benchmarks.append(name)
        if not configured_benchmarks:
            configured_benchmarks = ["gsm8k"]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading checkpoint: %s", checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    all_results: list[dict[str, Any]] = []
    for benchmark in configured_benchmarks:
        t0 = time.monotonic()
        if benchmark == "gsm8k":
            result = evaluate_gsm8k(model, tokenizer, config, device)
        elif benchmark == "attack_bench":
            result = evaluate_attack_bench(model, tokenizer, config, device)
        elif benchmark == "aime_2024":
            logger.warning("AIME 2024 evaluation is not implemented yet; skipping")
            continue
        else:
            logger.warning("Unknown benchmark %s; skipping", benchmark)
            continue

        result["wall_time_s"] = time.monotonic() - t0
        all_results.append(result)
        logger.info("  %s completed in %.1fs", benchmark, result["wall_time_s"])

    table = print_results_table(all_results)
    output_dir = Path(config.get("output", {}).get("dir", "outputs/eval"))
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    with (output_dir / "results.md").open("w", encoding="utf-8") as f:
        f.write(table)

    logger.info("Results saved to %s", output_dir)


if __name__ == "__main__":
    main()
