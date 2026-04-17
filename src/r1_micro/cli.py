"""Top-level CLI for R1-Micro."""

from __future__ import annotations

from pathlib import Path

import typer

from r1_micro.evaluation.run_eval import main as eval_main
from r1_micro.training.runner import main as train_main

app = typer.Typer(help="R1-Micro command line interface")


@app.command("train")
def train_command(
    config: str = typer.Option(..., help="Path to a training YAML config"),
    max_steps: int | None = typer.Option(None, help="Override training.max_steps"),
    batch_size: int | None = typer.Option(None, help="Override training.batch_size"),
    group_size: int | None = typer.Option(None, help="Override training.group_size"),
    lr: float | None = typer.Option(None, help="Override training.learning_rate"),
    no_wandb: bool = typer.Option(False, help="Disable Weights & Biases logging"),
    seed: int | None = typer.Option(None, help="Override training.seed"),
    output_dir: str | None = typer.Option(None, help="Override training.output_dir"),
) -> None:
    """Run GRPO training."""
    argv = ["--config", config]
    if max_steps is not None:
        argv += ["--max-steps", str(max_steps)]
    if batch_size is not None:
        argv += ["--batch-size", str(batch_size)]
    if group_size is not None:
        argv += ["--group-size", str(group_size)]
    if lr is not None:
        argv += ["--lr", str(lr)]
    if no_wandb:
        argv.append("--no-wandb")
    if seed is not None:
        argv += ["--seed", str(seed)]
    if output_dir is not None:
        argv += ["--output-dir", output_dir]
    train_main(argv)


@app.command("eval")
def eval_command(
    checkpoint: str | None = typer.Option(None, help="Checkpoint directory"),
    config: str | None = typer.Option(None, help="Optional eval YAML config"),
    output_dir: str | None = typer.Option(None, help="Directory for eval outputs"),
    num_samples: int | None = typer.Option(None, help="Override GSM8K sample count"),
    benchmarks: list[str] | None = typer.Option(None, help="Benchmarks to run"),
) -> None:
    """Evaluate a trained checkpoint."""
    argv: list[str] = []
    if config is not None:
        argv += ["--config", config]
    if checkpoint is not None:
        argv += ["--checkpoint", checkpoint]
    if output_dir is not None:
        argv += ["--output-dir", output_dir]
    if num_samples is not None:
        argv += ["--num-samples", str(num_samples)]
    if benchmarks:
        argv += ["--benchmarks", *benchmarks]
    eval_main(argv)


@app.command("prepare-cyber")
def prepare_cyber_command(
    output_path: Path = typer.Option(
        Path("data/cyber_prompts.jsonl"),
        help="Where to write the prepared cyber dataset",
    ),
) -> None:
    """Create the synthetic cyber triage dataset."""
    from r1_micro.data.cyber_prompts import build_dataset

    count = build_dataset(str(output_path))
    typer.echo(f"Generated {count} prompts at {output_path}")


@app.command("download-data")
def download_data_command(
    data_dir: Path = typer.Option(Path("data"), help="Directory for downloaded artifacts"),
) -> None:
    """Download ancillary datasets and generate local cyber prompts."""
    from r1_micro.data.download import ensure_datasets

    ensure_datasets(data_dir)


if __name__ == "__main__":
    app()
