"""
Runnable GRPO training entrypoint.

This module contains the training code that used to live only in
``scripts/train.py``. Keeping it inside ``src/`` makes it usable from:

- ``uv run python scripts/train.py ...``
- ``uv run python -m r1_micro.training.grpo_trainer --config ...``
- the installed ``r1-micro train`` CLI
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import torch
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config file and apply dot-path overrides."""
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Config at {config_path} did not parse to a dictionary")

    for key, value in (overrides or {}).items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            next_value = target.get(part)
            if not isinstance(next_value, dict):
                next_value = {}
                target[part] = next_value
            target = next_value
        target[parts[-1]] = value

    return config


def infer_mode(config: dict[str, Any]) -> str:
    """Infer whether we are training on math or cyber prompts."""
    explicit_task = str(config.get("data", {}).get("task", "")).lower()
    if explicit_task in {"math", "cyber"}:
        return explicit_task

    data_path = str(config.get("data", {}).get("path", "")).lower()
    if "cyber" in data_path or "attack" in data_path:
        return "cyber"

    return "math"


def load_math_prompts(config: dict[str, Any]) -> list[dict[str, str]]:
    """Load a combined GSM8K + MATH prompt set."""
    from r1_micro.data.math_prompts import create_combined_math_dataset, load_gsm8k_prompts

    data_cfg = config.get("data", {})
    datasets = [str(name).lower() for name in data_cfg.get("datasets", ["openai/gsm8k"])]
    max_total = data_cfg.get("max_total")

    if any("math" in name for name in datasets) and len(datasets) > 1:
        return create_combined_math_dataset(max_total=max_total)

    return load_gsm8k_prompts("train")


def load_cyber_prompts(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Load prepared cyber prompts from JSONL."""
    data_path = Path(config.get("data", {}).get("path", "data/cyber_prompts.jsonl"))
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cyber data not found at {data_path}. Run `uv run python scripts/prepare_cyber.py` first."
        )

    prompts: list[dict[str, Any]] = []
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            prompts.append(json.loads(line))

    logger.info("Loaded %s cyber prompts from %s", len(prompts), data_path)
    return prompts


def resolve_device(requested: str) -> str:
    """Resolve the requested training device."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    """Translate config dtype strings to torch dtypes."""
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return getattr(torch, dtype_name)


def choose_attention_implementation(device: str, training: bool = True) -> str | None:
    """
    Select an attention implementation that matches the current environment.

    ``flash_attention_2`` is great when available, but it is not portable
    across CPU-only setups or many Windows environments. Falling back cleanly
    is more important than forcing one kernel path.
    """
    if not device.startswith("cuda"):
        return None

    if platform.system() == "Windows":
        return None

    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return None

    return "flash_attention_2" if training else "sdpa"


def setup_models(config: dict[str, Any]) -> tuple[Any, Any, Any, str]:
    """Initialize the policy model, frozen reference model, tokenizer, and device."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = config["model"]
    training_cfg = config["training"]
    device = resolve_device(training_cfg.get("device", "auto"))
    torch_dtype = resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
    attn_impl = choose_attention_implementation(device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
    }
    if attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl
    else:
        logger.info("Using default attention implementation on %s", device)

    logger.info("Loading policy model %s", model_cfg["name"])
    policy_model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], **model_kwargs)
    policy_model.train()

    logger.info("Loading frozen reference model %s", model_cfg["name"])
    ref_model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], **model_kwargs)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    policy_model = policy_model.to(device)
    ref_model = ref_model.to(device)

    logger.info(
        "Models loaded on %s with dtype=%s",
        device,
        model_cfg.get("dtype", "bfloat16"),
    )
    return policy_model, ref_model, tokenizer, device


def setup_generation_backend(config: dict[str, Any], device: str) -> None:
    """
    Resolve the generation backend.

    The original repo tried to keep a vLLM engine alive during training without
    synchronizing fresh weights into it after every optimizer step. That makes
    the policy updates mathematically wrong. Until weight sync is implemented
    correctly, we keep the supported training backend as Hugging Face generation.
    """
    backend = str(config.get("generation", {}).get("backend", "hf")).lower()
    if backend == "vllm":
        logger.warning(
            "vLLM was requested, but training falls back to Hugging Face generation so rollouts "
            "always use the latest policy weights. Set generation.backend=hf to silence this."
        )
    elif backend not in {"hf", "auto"}:
        logger.warning("Unknown generation backend %s, falling back to Hugging Face", backend)

    if device == "cpu":
        logger.info("Training will use CPU generation")


def _generate_hf(
    prompts: list[str],
    model: Any,
    tokenizer: Any,
    group_size: int,
    max_tokens: int,
    device: str,
) -> list[list[dict[str, Any]]]:
    """Generate grouped responses with Hugging Face ``generate``."""
    results: list[list[dict[str, Any]]] = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]

        group: list[dict[str, Any]] = []
        for _ in range(group_size):
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )

            response_ids = output[0][prompt_len:]
            response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
            group.append(
                {
                    "text": response_text,
                    "token_ids": response_ids.tolist(),
                    "logprobs": [],
                    "finish_reason": "stop",
                }
            )
        results.append(group)

    return results


def generate_responses(
    prompts: list[str],
    tokenizer: Any,
    policy_model: Any,
    config: dict[str, Any],
    device: str,
) -> list[list[dict[str, Any]]]:
    """Generate G responses per prompt."""
    return _generate_hf(
        prompts=prompts,
        model=policy_model,
        tokenizer=tokenizer,
        group_size=config["training"]["group_size"],
        max_tokens=config["model"]["max_response_length"],
        device=device,
    )


def score_responses(
    prompts_data: list[dict[str, Any]],
    responses: list[list[dict[str, Any]]],
    mode: str,
    config: dict[str, Any],
) -> torch.Tensor:
    """Score generated responses with the configured reward functions."""
    from r1_micro.rewards.composite import RewardWeights, compute_composite_reward
    from r1_micro.rewards.cyber_reward import compute_cyber_reward
    from r1_micro.rewards.format_reward import (
        compute_format_reward,
        compute_language_consistency_reward,
    )
    from r1_micro.rewards.math_reward import compute_math_reward

    reward_cfg = config.get("rewards", {})
    weights = RewardWeights(
        correctness=reward_cfg.get("correctness_weight", 1.0),
        format=reward_cfg.get("format_weight", 0.5),
        language_consistency=reward_cfg.get("language_consistency_weight", 0.2),
    )

    batch_size = len(prompts_data)
    group_size = len(responses[0])
    rewards = torch.zeros(batch_size, group_size)

    for i in range(batch_size):
        for j in range(group_size):
            response_text = responses[i][j]["text"]

            if mode == "math":
                r_correct = compute_math_reward(response_text, prompts_data[i]["answer"])
            elif mode == "cyber":
                r_correct = compute_cyber_reward(response_text, prompts_data[i]["ground_truth"])
            else:
                raise ValueError(f"Unknown mode: {mode}")

            r_format = compute_format_reward(response_text)
            r_lang = compute_language_consistency_reward(response_text)
            rewards[i, j] = compute_composite_reward(r_correct, r_format, r_lang, weights=weights)

    return rewards


def grpo_step(
    policy_model: Any,
    ref_model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    formatted_prompts: list[str],
    responses: list[list[dict[str, Any]]],
    advantages: torch.Tensor,
    config: dict[str, Any],
) -> dict[str, float]:
    """Run a single parameter update."""
    device = next(policy_model.parameters()).device
    training_cfg = config["training"]

    flat_prompts: list[str] = []
    flat_responses: list[str] = []
    flat_advantages: list[float] = []

    batch_size = len(formatted_prompts)
    group_size = len(responses[0])

    for i in range(batch_size):
        for j in range(group_size):
            flat_prompts.append(formatted_prompts[i])
            flat_responses.append(responses[i][j]["text"])
            flat_advantages.append(advantages[i, j].item())

    advantages_tensor = torch.tensor(flat_advantages, device=device)

    mini_batch_size = training_cfg.get("gradient_accumulation_steps", 4)
    total_loss = 0.0
    total_kl = 0.0
    n_minibatches = 0

    optimizer.zero_grad()
    policy_model.train()

    for mb_start in range(0, len(flat_prompts), mini_batch_size):
        mb_end = min(mb_start + mini_batch_size, len(flat_prompts))
        mb_prompts = flat_prompts[mb_start:mb_end]
        mb_responses = flat_responses[mb_start:mb_end]
        mb_advantages = advantages_tensor[mb_start:mb_end]

        mb_loss = torch.tensor(0.0, device=device, requires_grad=True)
        mb_kl_sum = 0.0

        for idx, (prompt, response) in enumerate(zip(mb_prompts, mb_responses, strict=False)):
            full_text = prompt + response
            inputs = tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=config["model"]["max_response_length"] + 512,
            ).to(device)
            prompt_inputs = tokenizer(prompt, return_tensors="pt")
            prompt_len = prompt_inputs["input_ids"].shape[1]

            if inputs["input_ids"].shape[1] <= prompt_len:
                continue

            outputs = policy_model(**inputs)
            logits = outputs.logits
            shift_logits = logits[:, prompt_len - 1 : -1, :]
            shift_labels = inputs["input_ids"][:, prompt_len:]

            log_probs_policy = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            token_lp_policy = (
                log_probs_policy.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)
            )

            with torch.no_grad():
                ref_outputs = ref_model(**inputs)
                ref_logits = ref_outputs.logits
                shift_ref_logits = ref_logits[:, prompt_len - 1 : -1, :]
                log_probs_ref = torch.nn.functional.log_softmax(shift_ref_logits, dim=-1)
                token_lp_ref = (
                    log_probs_ref.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)
                )

            response_len = token_lp_policy.shape[0]
            adv = mb_advantages[idx]
            per_token_loss = -adv * token_lp_policy

            if training_cfg.get("dr_grpo", True):
                per_token_loss = per_token_loss / max(response_len, 1)

            kl = torch.exp(token_lp_ref - token_lp_policy) - (token_lp_ref - token_lp_policy) - 1
            kl_penalty = training_cfg.get("kl_coeff", 0.04) * kl

            response_loss = (per_token_loss + kl_penalty).sum()
            mb_loss = mb_loss + response_loss / max(mb_end - mb_start, 1)
            mb_kl_sum += kl.mean().item()

        mb_loss.backward()
        total_loss += mb_loss.item()
        total_kl += mb_kl_sum / max(mb_end - mb_start, 1)
        n_minibatches += 1

    torch.nn.utils.clip_grad_norm_(
        policy_model.parameters(),
        training_cfg.get("max_grad_norm", 1.0),
    )
    optimizer.step()

    return {
        "loss": total_loss / max(n_minibatches, 1),
        "kl_divergence": total_kl / max(n_minibatches, 1),
    }


def train(config: dict[str, Any]) -> None:
    """Run the end-to-end GRPO loop."""
    from r1_micro.rewards.cyber_reward import extract_technique_ids
    from r1_micro.rewards.math_reward import extract_answer
    from r1_micro.training.dr_grpo import compute_dr_grpo_advantages
    from r1_micro.training.grpo_trainer import GRPOConfig, GRPOTrainer
    from r1_micro.training.rollout import format_cyber_prompt, format_prompt
    from r1_micro.utils.determinism import set_deterministic
    from r1_micro.utils.logging import init_wandb, setup_logging
    from r1_micro.utils.metrics import compute_answer_entropy, compute_response_length_stats

    setup_logging(config.get("logging", {}).get("level", "INFO"))
    set_deterministic(config["training"].get("seed", 42))

    mode = infer_mode(config)
    logger.info("Training mode: %s", mode)

    prompts_data = load_math_prompts(config) if mode == "math" else load_cyber_prompts(config)

    policy_model, ref_model, tokenizer, device = setup_models(config)
    setup_generation_backend(config, device)

    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=config["training"]["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=config["training"].get("weight_decay", 0.01),
    )

    wandb_run = init_wandb(
        project=config.get("wandb", {}).get("project", "r1-micro"),
        name=config.get("wandb", {}).get("name"),
        config=config,
        tags=config.get("wandb", {}).get("tags", []),
        enabled=config.get("wandb", {}).get("enabled", True),
    )

    max_steps = config["training"]["max_steps"]
    batch_size = config["training"]["batch_size"]
    group_size = config["training"]["group_size"]
    log_interval = config.get("logging", {}).get("log_interval", 10)
    save_interval = config.get("logging", {}).get("save_interval", 200)
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = GRPOTrainer.__new__(GRPOTrainer)
    trainer.config = GRPOConfig()

    logger.info("=" * 60)
    logger.info("R1-Micro GRPO Training")
    logger.info("=" * 60)
    logger.info("Mode: %s", mode)
    logger.info("Model: %s", config["model"]["name"])
    logger.info("Max steps: %s", max_steps)
    logger.info("Batch size: %s prompts", batch_size)
    logger.info("Group size: %s responses/prompt", group_size)
    logger.info("Effective samples/step: %s", batch_size * group_size)
    logger.info("Output: %s", output_dir)
    logger.info("=" * 60)

    best_reward = -float("inf")

    for step in range(1, max_steps + 1):
        t0 = time.monotonic()
        indices = torch.randint(0, len(prompts_data), (batch_size,))
        batch_data = [prompts_data[i] for i in indices]

        if mode == "math":
            formatted_prompts = [format_prompt(d["prompt"]) for d in batch_data]
        else:
            formatted_prompts = [format_cyber_prompt(d["prompt"]) for d in batch_data]

        t_gen = time.monotonic()
        responses = generate_responses(formatted_prompts, tokenizer, policy_model, config, device)
        gen_time = time.monotonic() - t_gen

        t_reward = time.monotonic()
        rewards = score_responses(batch_data, responses, mode, config)
        reward_time = time.monotonic() - t_reward

        advantages = compute_dr_grpo_advantages(
            rewards,
            use_unbiased_variance=config["training"].get("dr_grpo", True),
        )

        t_update = time.monotonic()
        update_metrics = grpo_step(
            policy_model=policy_model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            formatted_prompts=formatted_prompts,
            responses=responses,
            advantages=advantages,
            config=config,
        )
        update_time = time.monotonic() - t_update
        wall_time = time.monotonic() - t0

        flat_responses = [item["text"] for group in responses for item in group]
        length_stats = compute_response_length_stats(flat_responses)

        if mode == "math":
            answers = [extract_answer(text) or "" for text in flat_responses]
        else:
            answers = [",".join(extract_technique_ids(text)) for text in flat_responses]

        answer_entropy = compute_answer_entropy(answers)

        pattern_counts = {
            "chain_of_thought": 0,
            "self_verification": 0,
            "backtracking": 0,
            "exploration": 0,
        }
        for response_text in flat_responses:
            patterns = trainer.detect_reasoning_patterns(response_text)
            for key, value in patterns.items():
                pattern_counts[key] += int(value)

        n_responses = len(flat_responses) or 1
        metrics = {
            "train/loss": update_metrics["loss"],
            "train/reward_mean": rewards.mean().item(),
            "train/reward_std": rewards.std().item(),
            "train/reward_max": rewards.max().item(),
            "train/kl_divergence": update_metrics["kl_divergence"],
            "train/answer_entropy": answer_entropy,
            "length/mean": length_stats["mean"],
            "length/median": length_stats["median"],
            "length/p90": length_stats["p90"],
            "length/max": length_stats["max"],
            "emergence/chain_of_thought": pattern_counts["chain_of_thought"] / n_responses,
            "emergence/self_verification": pattern_counts["self_verification"] / n_responses,
            "emergence/backtracking": pattern_counts["backtracking"] / n_responses,
            "emergence/exploration": pattern_counts["exploration"] / n_responses,
            "time/generation_s": gen_time,
            "time/reward_s": reward_time,
            "time/update_s": update_time,
            "time/total_s": wall_time,
            "time/samples_per_sec": (batch_size * group_size) / wall_time,
        }

        if wandb_run is not None:
            try:
                import wandb

                wandb.log(metrics, step=step)
            except Exception as exc:  # pragma: no cover - networked side effect
                logger.warning("W&B logging error: %s", exc)

        if step % log_interval == 0:
            logger.info(
                "Step %5d/%d | loss=%.4f | reward=%.3f±%.3f | len=%.0f | CoT=%d/%d | entropy=%.2f | %.1fs",
                step,
                max_steps,
                update_metrics["loss"],
                rewards.mean().item(),
                rewards.std().item(),
                length_stats["mean"],
                pattern_counts["chain_of_thought"],
                n_responses,
                answer_entropy,
                wall_time,
            )

        if step % save_interval == 0:
            checkpoint_dir = output_dir / f"checkpoint-{step}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            policy_model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
            with (checkpoint_dir / "training_state.json").open("w", encoding="utf-8") as f:
                json.dump({"step": step, "metrics": metrics}, f, indent=2)
            logger.info("Saved checkpoint at step %s -> %s", step, checkpoint_dir)

        mean_reward = rewards.mean().item()
        if mean_reward > best_reward:
            best_reward = mean_reward
            best_dir = output_dir / "checkpoint-best"
            best_dir.mkdir(parents=True, exist_ok=True)
            policy_model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            logger.info("New best reward: %.4f", best_reward)

    logger.info("=" * 60)
    logger.info("Training complete")
    logger.info("Best reward: %.4f", best_reward)
    logger.info("Checkpoints saved to: %s", output_dir)
    logger.info("=" * 60)

    if wandb_run is not None:
        try:
            import wandb

            wandb.finish()
        except Exception:  # pragma: no cover - networked side effect
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the train CLI parser."""
    parser = argparse.ArgumentParser(description="R1-Micro GRPO Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for training."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.max_steps is not None:
        overrides["training.max_steps"] = args.max_steps
    if args.batch_size is not None:
        overrides["training.batch_size"] = args.batch_size
    if args.group_size is not None:
        overrides["training.group_size"] = args.group_size
    if args.lr is not None:
        overrides["training.learning_rate"] = args.lr
    if args.no_wandb:
        overrides["wandb.enabled"] = False
    if args.seed is not None:
        overrides["training.seed"] = args.seed
    if args.output_dir is not None:
        overrides["training.output_dir"] = args.output_dir

    config = load_config(args.config, overrides)
    train(config)


if __name__ == "__main__":
    main()
