# © 2026 The MITRE Corporation. All Rights Reserved.

"""Supervised fine-tuning of Gemma with Unsloth LoRA adapters.

Create and activate the dedicated environment described in
``requirements-gemma4-unsloth-sft.txt`` before running on a CUDA-capable host.

Example:

    .venv-gemma4-sft/bin/python \\
      src/fine_tuning/sft/gemma4-sft-cpsa.py \\
      --max-steps 200 --run-name gemma4-sft-baseline

Pass ``--help`` to see all options and their defaults.
``MLFLOW_TRACKING_URI`` overrides the ``--tracking-uri`` option when set.
"""

from __future__ import annotations

import os
import warnings
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Annotated, Any

# torchao's regex example in a docstring triggers a SyntaxWarning on Python 3.12.
# Match compiler filenames as well as module names for import-time warnings.
warnings.filterwarnings(
    "ignore",
    message=r"^invalid escape sequence",
    category=SyntaxWarning,
    module=r".*torchao[./\\]quantization[./\\]quant_api(?:\.py)?$",
)

# Unsloth must load before Transformers/PEFT so its performance patches apply.
from unsloth import FastLanguageModel

from datasets import Dataset
import mlflow
import typer
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from rich.console import Console
from rich.table import Table
from rich.text import Text
from transformers import TrainerCallback

from cpsa_assistant.fine_tuning.grpo.adapter import load_train_examples
from cpsa_assistant.fine_tuning.grpo.experiments import Experiment

app = typer.Typer()
console = Console()

DEFAULT_MODEL = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"
experiment_info = Experiment(
    model=DEFAULT_MODEL,
    prompt_spec="ESG",
    database_spec="interleavings",
)


class MlflowLoggingCallback(TrainerCallback):
    """Mirror numeric trainer metrics to the active MLflow run."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and state.is_world_process_zero:
            for key, value in logs.items():
                if isinstance(value, Real):
                    mlflow.log_metric(key, value, step=state.global_step)
        return control


def to_messages(example: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Return the chat messages stored in a formatted adapter example."""
    return {"messages": example["prompt"]}


def load_dataset() -> Dataset:
    """Load the training split configured by ``experiment_info``."""
    train_examples = load_train_examples(
        experiment_info.prompt_path,
        experiment_info.input_spec,
        experiment_info.database_path,
        experiment_info.n,
        experiment_info.seed,
    )
    if not train_examples:
        raise ValueError("No training examples were loaded.")

    return Dataset.from_list([to_messages(example) for example in train_examples])


@app.command()
def train(
    base_model_name: Annotated[
        str,
        typer.Option(
            "--base-model",
            "--model-name",
            help="Model checkpoint to fine-tune.",
            rich_help_panel="Model",
        ),
    ] = DEFAULT_MODEL,
    max_seq_length: Annotated[
        int,
        typer.Option(
            help="Maximum total sequence length in tokens.",
            rich_help_panel="Token limits",
        ),
    ] = 2048,
    batch_size: Annotated[
        int,
        typer.Option(
            help="Training batch size per device.", rich_help_panel="Training"
        ),
    ] = 1,
    gradient_accumulation_steps: Annotated[
        int,
        typer.Option(
            help="Training batches accumulated before each optimizer step.",
            rich_help_panel="Training",
        ),
    ] = 4,
    learning_rate: Annotated[
        float, typer.Option(help="Optimizer learning rate.", rich_help_panel="Training")
    ] = 2e-4,
    warmup_steps: Annotated[
        int,
        typer.Option(
            help="Number of learning-rate warmup steps.", rich_help_panel="Training"
        ),
    ] = 5,
    max_steps: Annotated[
        int,
        typer.Option(
            help="Maximum number of training steps.", rich_help_panel="Training"
        ),
    ] = 200,
    seed: Annotated[
        int, typer.Option(help="Training and LoRA random seed.", rich_help_panel="Training")
    ] = 3407,
    tracking_uri: Annotated[
        str,
        typer.Option(
            "--tracking-uri",
            "--mlflow-tracking-uri",
            help="MLflow server URI; overridden by MLFLOW_TRACKING_URI when set.",
            rich_help_panel="Tracking",
        ),
    ] = "http://127.0.0.1:5010",
    experiment_name: Annotated[
        str,
        typer.Option(
            "--experiment-name",
            "--mlflow-experiment",
            help="MLflow experiment name.",
            rich_help_panel="Tracking",
        ),
    ] = "AICPSA-Gemma4-SFT",
    run_name: Annotated[
        str | None,
        typer.Option(
            help="MLflow run name; defaults to the experiment name plus a timestamp.",
            rich_help_panel="Tracking",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            help="Directory for training checkpoints and the saved LoRA adapter.",
            rich_help_panel="Output",
        ),
    ] = Path("gemma4_sft_lora_082226"),
) -> None:
    """Fine-tune Gemma 4 with Unsloth SFT and save its LoRA adapter.

    Requires a CUDA-capable GPU and the dedicated Gemma 4 SFT environment.

    Example: python src/fine_tuning/sft/gemma4-sft-cpsa.py --max-steps 200 --run-name gemma4-sft-baseline
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", tracking_uri)
    if run_name is None:
        run_name = f"{experiment_name}-{datetime.now():%Y-%m-%d-%H-%M-%S}"

    summary = Table(title="Gemma 4 SFT configuration", show_lines=False)
    summary.add_column("Setting", style="cyan", no_wrap=True)
    summary.add_column("Value", overflow="fold")
    for label, value in (
        ("Base model", base_model_name),
        ("Prompt", experiment_info.prompt_path),
        ("Dataset", experiment_info.database_path),
        ("Input specification", experiment_info.input_spec),
        ("Example limit (0 = all)", experiment_info.n),
        ("Dataset seed", experiment_info.seed),
        ("Maximum sequence tokens", max_seq_length),
        ("Batch size per device", batch_size),
        ("Gradient accumulation steps", gradient_accumulation_steps),
        ("Learning rate", learning_rate),
        ("Warmup steps", warmup_steps),
        ("Training steps", max_steps),
        ("Training seed", seed),
        ("MLflow tracking URI", tracking_uri),
        ("MLflow experiment", experiment_name),
        ("MLflow run", run_name),
        ("Output directory", output_dir),
    ):
        summary.add_row(label, Text(str(value)))
    console.print(summary)

    # Import the trainer when training starts, after Unsloth has applied its patches.
    from trl import SFTConfig, SFTTrainer

    console.print("Loading model and configuring LoRA…", style="cyan")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    console.print("Loading examples…", style="cyan")
    dataset = load_dataset()

    def format_example(example: dict[str, list[dict[str, str]]]) -> dict[str, str]:
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    console.print("Connecting to MLflow…", style="cyan")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        experiment_id = client.create_experiment(experiment_name)
    except MlflowException:
        experiment_id = mlflow.set_experiment(experiment_name).experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.log_params(
            {
                "model_name": base_model_name,
                "prompt_spec": experiment_info.prompt_spec.value,
                "database_spec": experiment_info.database_spec.value,
                "prompt_path": str(experiment_info.prompt_path),
                "database_path": str(experiment_info.database_path),
                "num_train_examples": len(dataset),
                "max_seq_length": max_seq_length,
                "batch_size": batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "warmup_steps": warmup_steps,
                "max_steps": max_steps,
                "seed": seed,
            }
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=SFTConfig(
                max_length=max_seq_length,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                learning_rate=learning_rate,
                warmup_steps=warmup_steps,
                max_steps=max_steps,
                logging_steps=1,
                optim="adamw_8bit",
                output_dir=str(output_dir),
                seed=seed,
                dataset_num_proc=1,
            ),
            callbacks=[MlflowLoggingCallback],
        )
        console.print("Training…", style="cyan")
        trainer.train()
        console.print("Saving LoRA adapter…", style="cyan")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        mlflow.log_artifacts(str(output_dir), artifact_path="adapter")

    console.print("Training complete.", style="green")
    console.print(f"MLflow run ID: {run.info.run_id}", markup=False)
    console.print(f"LoRA adapter saved to: {output_dir.resolve()}", markup=False)


if __name__ == "__main__":
    app()
