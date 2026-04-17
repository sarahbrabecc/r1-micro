.PHONY: help install install-dev test lint format typecheck ci train-sanity train-math train-cyber eval download-data prepare-cyber clean docker-build docker-run

help:
	@echo "Available targets:"
	@echo "  install        Install runtime dependencies"
	@echo "  install-dev    Install runtime + dev dependencies"
	@echo "  test           Run the unit test suite"
	@echo "  lint           Run ruff checks"
	@echo "  format         Auto-format the codebase"
	@echo "  typecheck      Run mypy"
	@echo "  train-sanity   Tiny math training smoke test"
	@echo "  train-math     Start math GRPO training"
	@echo "  train-cyber    Start cyber GRPO training"
	@echo "  eval           Evaluate the configured checkpoint"
	@echo "  download-data  Download ATT&CK data and build cyber prompts"
	@echo "  prepare-cyber  Build the synthetic cyber dataset"
	@echo "  clean          Remove caches and generated outputs"

install:
	uv sync

install-dev:
	uv sync --extra dev
	uv run pre-commit install

test:
	uv run pytest tests/ -x --timeout=60

lint:
	uv run ruff check src/ tests/ scripts/
	uv run ruff format --check src/ tests/ scripts/

format:
	uv run ruff check --fix src/ tests/ scripts/
	uv run ruff format src/ tests/ scripts/

typecheck:
	uv run mypy src/

ci: lint typecheck test

train-sanity:
	uv run python -m r1_micro.training.grpo_trainer --config configs/train_math.yaml --max-steps 2 --group-size 2 --batch-size 2 --no-wandb

train-math:
	uv run python -m r1_micro.training.grpo_trainer --config configs/train_math.yaml

train-cyber:
	uv run python -m r1_micro.training.grpo_trainer --config configs/train_cyber.yaml

eval:
	uv run python -m r1_micro.evaluation.run_eval --config configs/eval.yaml

download-data:
	uv run python scripts/download_data.py

prepare-cyber:
	uv run python scripts/prepare_cyber.py

clean:
	uv run python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['outputs', 'htmlcov', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.venv']]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"

docker-build:
	docker build -t r1-micro:latest .

docker-run:
	docker run --gpus all -it --rm -v $(PWD)/outputs:/app/outputs -v $(PWD)/data:/app/data r1-micro:latest
