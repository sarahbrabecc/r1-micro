# R1-Micro

R1-Micro is a small-scale research repo for experimenting with Group Relative
Policy Optimization (GRPO) on two tasks:

- math reasoning with verifiable answers
- cyber threat triage with MITRE ATT&CK technique labels

The project originally had strong research intent but several broken execution
paths. This version is wired to run as a real repo:

- package CLI now exists
- training and evaluation entrypoints live inside `src/`
- Windows installs no longer fail on Linux-only `vllm` wheels
- the documented commands match the implemented CLIs
- the training loop always samples from the latest policy weights

## Status

What works today:

- reward unit tests
- cross-platform install and local development workflow through `uv`
- math training via Hugging Face generation
- cyber dataset preparation
- GSM8K and ATT&CK-bench evaluation
- optional Linux-only `vllm` extra for future acceleration work

What is still intentionally limited:

- AIME evaluation is still a placeholder
- training uses Hugging Face generation by default instead of live `vllm`
  sampling, because stale-weight sampling is worse than slower but correct
  sampling
- full training still expects substantial GPU memory

## Quick Start

### 1. Install

```bash
uv sync --extra dev
```

### 2. Run tests

```bash
uv run pytest tests -v
```

### 3. Prepare local data

```bash
uv run python scripts/download_data.py
```

### 4. Run a tiny training smoke test

```bash
uv run python -m r1_micro.training.grpo_trainer \
  --config configs/train_math.yaml \
  --max-steps 2 \
  --group-size 2 \
  --batch-size 2 \
  --no-wandb
```

### 5. Evaluate a checkpoint

```bash
uv run python -m r1_micro.evaluation.run_eval \
  --config configs/eval.yaml \
  --checkpoint outputs/math_grpo/checkpoint-best
```

## Package CLI

After installation, the project exposes an `r1-micro` CLI:

```bash
r1-micro train --config configs/train_math.yaml --max-steps 2 --group-size 2 --batch-size 2 --no-wandb
r1-micro prepare-cyber
r1-micro eval --config configs/eval.yaml --checkpoint outputs/math_grpo/checkpoint-best
```

## Project Layout

```text
r1-micro/
├── configs/
│   ├── eval.yaml
│   ├── train_cyber.yaml
│   └── train_math.yaml
├── scripts/
│   ├── download_data.py
│   ├── export_model.py
│   ├── prepare_cyber.py
│   └── train.py
├── src/r1_micro/
│   ├── cli.py
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── rewards/
│   ├── training/
│   └── utils/
└── tests/
```

## Main Commands

```bash
uv run python -m r1_micro.training.grpo_trainer --config configs/train_math.yaml
uv run python -m r1_micro.training.grpo_trainer --config configs/train_cyber.yaml
uv run python -m r1_micro.evaluation.run_eval --config configs/eval.yaml
uv run python scripts/prepare_cyber.py
uv run python scripts/download_data.py
```

If you prefer `make`, the provided `Makefile` mirrors the same flows on systems
that have GNU Make available.

## Notes For Windows

- `uv sync --extra dev` is the recommended setup path
- `vllm` is not installed on Windows by default
- a system Python is not required if `uv` can provision one
- the repo avoids hardcoding `flash_attention_2` on unsupported setups

## Research Notes

The implementation keeps the original project direction:

- composite rewards combine correctness, format, and language consistency
- Dr. GRPO length normalization is implemented and unit tested
- cyber reward scoring supports exact and family-level ATT&CK matches
- emergence tracking looks for chain-of-thought, verification, backtracking,
  and exploration markers

## License

Apache 2.0
