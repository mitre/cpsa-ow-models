# © 2026 The MITRE Corporation. All Rights Reserved.

"""Fine-tune GPT-OSS 20B for CPSA suggestions with Unsloth GRPO.

Run ``bash scripts/setup_gptoss_unsloth_grpo.sh`` on the CUDA host to create
the independent ``.venv-gptoss-grpo`` environment. The setup expects an
``cpsa-assistant/`` checkout in the repository root, or at ``AICPSA_SOURCE_DIR``.
The Python import package is ``cpsa_assistant``.
This recipe uses regular Unsloth generation (``use_vllm=False``).

Example:

    .venv-gptoss-grpo/bin/python \\
      src/fine_tuning/grpo/gptoss-grpo-cpsa.py \\
      --max-steps 40 --run-name gptoss-baseline

Pass ``--help`` to see all options and their defaults.
System metrics are logged to MLflow every five seconds during training and
export. Use ``--metrics-interval`` to change the interval or
``--no-track-system-metrics`` to disable monitoring.
Failed reward evaluations are recorded as diagnostic error traces in MLflow;
per-batch error counts, error rates, and unparsed counts use the training step.
"""

import logging
import pathlib
import warnings
from datetime import datetime
from numbers import Real
from typing import Annotated

# Filter known dependency deprecations before the training stack is imported.
warnings.filterwarnings(
    "ignore",
    message=r"^starlette\.middleware\.wsgi is deprecated",
    module=r"^(fastapi|starlette)\.middleware\.wsgi$",
)
warnings.filterwarnings(
    "ignore",
    message=r"^'has_(cuda|cudnn|mps|mkldnn)' is deprecated, please use ",
    category=UserWarning,
    module=r"^unsloth\.import_fixes$",
)

import typer

import unsloth  # Must load before TRL/Transformers so its performance patches apply.

# TRL 0.24's optional-dependency probe can report llm-blender as available
# even when the module is absent. GRPO does not use pairwise judges here, and
# llm-blender itself is incompatible with the Transformers 5 GPT-OSS stack.
# Set this before TRL lazily imports GRPOTrainer and its callback module.
import trl.import_utils as trl_import_utils

trl_import_utils._llm_blender_available = False

from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel

import mlflow
import torch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from rich.console import Console
from rich.table import Table
from rich.text import Text
from transformers import TrainerCallback

app = typer.Typer()
console = Console()

# Installed without dependency changes by scripts/setup_gptoss_unsloth_grpo.sh.
from cpsa_assistant.fine_tuning.grpo.adapter import load_train_examples
from cpsa_assistant.fine_tuning.grpo.experiments import Experiment
from cpsa_assistant.fine_tuning.grpo.parsers import extract_goal, summarize_response
from cpsa_assistant.fine_tuning.grpo.specs import REWARD_FIELDS

experiment_info = Experiment(
    model="unsloth/gpt-oss-20b",
    prompt_spec="ESG",
    database_spec="payloadaugs",
)


def reward_with_experiment(experiment: Experiment, question: str, response: str):
    reward_spec = experiment.reward_spec
    cfg = REWARD_FIELDS[reward_spec]

    kwargs = cfg["args"](question, response)
    out = cfg["function"](**kwargs)

    result, ps, ss = out
    ps.defgoal = extract_goal(question)
    return result, ps, ss


class CustomLoggingCallback(TrainerCallback):
    """Copy Trainer metrics into the currently active MLflow run."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and state.is_world_process_zero:
            for key, value in logs.items():
                if isinstance(value, Real):
                    mlflow.log_metric(key, value, step=state.global_step)
        return control


def completion_text(completion) -> str:
    """Handle both chat-message and plain-text completion representations."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list) and completion:
        return completion_text(completion[-1])
    return ""


def log_reward_error(error, question, suggestion, completion_index, step) -> None:
    """Record a failed suggestion without changing the reward fallback behavior."""
    try:
        run = mlflow.active_run()
        if run is None:
            raise RuntimeError("No active MLflow run is visible; the reward error was not traced.")
        # This diagnostic span describes the error, not scoring execution time.
        with mlflow.start_span(
            "cpsa.reward_error",
            attributes={
                "training_step": step,
                "completion_index": completion_index,
                "reward_spec": str(experiment_info.reward_spec),
                "error_type": type(error).__name__,
            },
        ) as span:
            if span.span_id is None:
                raise RuntimeError(
                    "MLflow returned a non-recording span; check whether tracing is disabled "
                    "or span creation failed."
                )
            span.set_inputs({"question": question, "suggestion": suggestion})
            span.set_outputs({"fallback_score": -0.05})
            span.record_exception(error)
            mlflow.update_current_trace(
                tags={
                    "stage": "reward",
                    "training_step": str(step),
                    "error_type": type(error).__name__,
                },
            )
        # An ID identifies the trace attempt; backend export errors are reported by MLflow.
        console.print(
            f"MLflow reward trace ID: {span.trace_id} (run {run.info.run_id})",
            markup=False,
            highlight=False,
        )
    except Exception as logging_error:
        console.print(
            f"Could not record reward error trace in MLflow: {logging_error}",
            style="yellow",
            markup=False,
            highlight=False,
        )


def log_reward_metrics(error_count, unparsed_count, completion_count, step) -> None:
    """Log batch diagnostics, including zeros, without interrupting scoring."""
    if not completion_count:
        return
    try:
        if mlflow.active_run() is None:
            return
        mlflow.log_metrics(
            {
                "reward/error_count": error_count,
                "reward/error_rate": error_count / completion_count,
                "reward/unparsed_count": unparsed_count,
                "reward/completion_count": completion_count,
            },
            step=step,
        )
    except Exception as logging_error:
        console.print(
            f"Could not record reward metrics in MLflow: {logging_error}",
            style="yellow",
            markup=False,
            highlight=False,
        )


def reward_one(prompts, completions, **kwargs):
    """Score generated CPSA suggestions with the existing LLM-based reward."""
    scores = []
    error_count = 0
    unparsed_count = 0
    # TRL supplies its live TrainerState to custom reward functions.
    step = getattr(kwargs.get("trainer_state"), "global_step", 0)
    for completion_index, (prompt, completion) in enumerate(zip(prompts, completions)):
        question = None
        suggestion = None
        try:
            question = prompt[-1]["content"]
            suggestion = completion_text(completion)
            suggestion = summarize_response(suggestion)
            if suggestion is None:
                unparsed_count += 1
                scores.append(0.0)
                continue

            reward, ps, ss = reward_with_experiment(experiment_info, question, suggestion)
            if isinstance(reward, tuple):
                reward = reward[0]
            scores.append(float(reward))
        except Exception as error:
            error_count += 1
            console.print(
                f"Error processing suggestion state: {error}\nSuggestion: {suggestion}\n",
                style="red",
                markup=False,
                highlight=False,
            )
            scores.append(-0.05)
            log_reward_error(error, question, suggestion, completion_index, step)
    log_reward_metrics(error_count, unparsed_count, len(scores), step)
    return scores


@app.command()
def train(
    base_model_name: Annotated[
        str,
        typer.Option(
            "--base-model",
            help="Model checkpoint to fine-tune.",
            rich_help_panel="Model",
        ),
    ] = "unsloth/gpt-oss-20b",
    lora_rank: Annotated[
        int, typer.Option(help="LoRA adapter rank.", rich_help_panel="Model")
    ] = 8,
    max_seq_length: Annotated[
        int,
        typer.Option(
            help="Maximum total sequence length in tokens.",
            rich_help_panel="Token limits",
        ),
    ] = 20000,
    max_prompt_length: Annotated[
        int,
        typer.Option(
            help="Maximum prompt length in tokens.",
            rich_help_panel="Token limits",
        ),
    ] = 7000,
    max_completion_length: Annotated[
        int,
        typer.Option(
            min=1,
            help="Maximum generated tokens; defaults to 12000, retaining the existing sequence headroom.",
            rich_help_panel="Token limits",
        ),
    ] = 12000,
    min_completion_length: Annotated[
        int,
        typer.Option(
            help="Minimum generated tokens before EOS is allowed.",
            rich_help_panel="Token limits",
        ),
    ] = 5500,
    max_steps: Annotated[
        int,
        typer.Option(
            help="Maximum number of training steps.", rich_help_panel="Training"
        ),
    ] = 40,
    num_generations: Annotated[
        int,
        typer.Option(
            help="Completions generated per prompt.", rich_help_panel="Training"
        ),
    ] = 2,
    gradient_accumulation_steps: Annotated[
        int,
        typer.Option(
            min=1,
            help="Gradient accumulation steps; must be divisible by the number of generations.",
            rich_help_panel="Training",
        ),
    ] = 2,
    learning_rate: Annotated[
        float,
        typer.Option(help="Optimizer learning rate.", rich_help_panel="Training"),
    ] = 1e-5,
    temperature: Annotated[
        float,
        typer.Option(
            help="Sampling temperature for completions.", rich_help_panel="Training"
        ),
    ] = 1.0,
    tracking_uri: Annotated[
        str,
        typer.Option(
            help="MLflow tracking server URI.",
            envvar="MLFLOW_TRACKING_URI",
            rich_help_panel="Tracking",
        ),
    ] = "http://127.0.0.1:5000",
    experiment_name: Annotated[
        str, typer.Option(help="MLflow experiment name.", rich_help_panel="Tracking")
    ] = "CPSA-ASSISTANT-GPTOSS-GRPO",
    run_name: Annotated[
        str | None,
        typer.Option(
            help="MLflow run name; defaults to CPSA-ASSISTANT-GPTOSS-GRPO plus a timestamp.",
            rich_help_panel="Tracking",
        ),
    ] = None,
    track_system_metrics: Annotated[
        bool,
        typer.Option(
            "--track-system-metrics/--no-track-system-metrics",
            help="Log device-wide GPU utilization, VRAM, and other system metrics to MLflow after model loading.",
            rich_help_panel="Tracking",
        ),
    ] = True,
    metrics_interval: Annotated[
        int,
        typer.Option(
            min=1,
            help="System metrics sampling interval in seconds when monitoring is enabled.",
            rich_help_panel="Tracking",
        ),
    ] = 5,
    checkpoint_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            help="Checkpoint directory; defaults to <base-model>-<MM-DD-YYYY>_grpo_outputs.",
            rich_help_panel="Output",
        ),
    ] = None,
    export_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            help="Merged 16-bit model directory; defaults to <base-model>-<MM-DD-YYYY>.",
            rich_help_panel="Output",
        ),
    ] = None,
    export_model: Annotated[
        bool,
        typer.Option(
            "--export-model/--no-export-model",
            help="Export the merged model after training.",
            rich_help_panel="Output",
        ),
    ] = True,
) -> None:
    """Fine-tune GPT-OSS for CPSA suggestions with Unsloth GRPO.

    Requires a CUDA-capable GPU with bfloat16 support and the dedicated environment.

    Example: python src/fine_tuning/grpo/gptoss-grpo-cpsa.py --max-steps 40 --run-name gptoss-baseline
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not torch.cuda.is_available():
        raise RuntimeError("GPT-OSS GRPO requires a CUDA-capable GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPT-OSS 20B GRPO requires a GPU with bfloat16 support.")
    if max_prompt_length + max_completion_length > max_seq_length:
        raise ValueError("max_prompt_length + max_completion_length exceeds max_seq_length.")
    if not 0 < min_completion_length <= max_completion_length:
        raise ValueError(
            "min_completion_length must be positive and no larger than max_completion_length."
        )
    if num_generations <= 0 or gradient_accumulation_steps % num_generations:
        raise ValueError(
            "num_generations must be positive and divide gradient_accumulation_steps."
        )
    model_date = f"{pathlib.Path(base_model_name).name}-{datetime.now():%m-%d-%Y}"
    if checkpoint_dir is None:
        checkpoint_dir = pathlib.Path(f"{model_date}_grpo_outputs")
    if export_dir is None:
        export_dir = pathlib.Path(model_date)
    if run_name is None:
        run_name = f"CPSA-ASSISTANT-GPTOSS-GRPO-{datetime.now():%m-%d-%Y-%H-%M-%S}"

    summary = Table(title="GPT-OSS GRPO configuration", show_lines=False)
    summary.add_column("Setting", style="cyan", no_wrap=True)
    summary.add_column("Value", overflow="fold")
    for label, value in (
        ("Base model", base_model_name),
        ("LoRA rank", lora_rank),
        ("Prompt", experiment_info.prompt_path),
        ("Dataset", experiment_info.database_path),
        ("Input specification", experiment_info.input_spec),
        ("Example limit (0 = all)", experiment_info.n),
        ("Dataset seed", experiment_info.seed),
        ("Maximum sequence tokens", max_seq_length),
        ("Maximum prompt tokens", max_prompt_length),
        ("Maximum completion tokens", max_completion_length),
        ("Minimum completion tokens", min_completion_length),
        ("Training steps", max_steps),
        ("Generations per prompt", num_generations),
        ("Gradient accumulation steps", gradient_accumulation_steps),
        ("Learning rate", learning_rate),
        ("Temperature", temperature),
        ("MLflow tracking URI", tracking_uri),
        ("MLflow experiment", experiment_name),
        ("MLflow run", run_name),
        ("Track system metrics", track_system_metrics),
        (
            "Metrics interval (seconds)",
            metrics_interval if track_system_metrics else "Disabled",
        ),
        ("Checkpoint directory", checkpoint_dir),
        ("Export merged model", export_model),
        ("Export directory", export_dir if export_model else "Disabled"),
    ):
        summary.add_row(label, Text(str(value)))
    console.print(summary)

    console.print("Loading examples…", style="cyan")
    formatted_examples = load_train_examples(
        experiment_info.prompt_path,
        experiment_info.input_spec,
        experiment_info.database_path,
        experiment_info.n,
        experiment_info.seed,
    )

    if not formatted_examples:
        raise ValueError("No CPSA training examples were loaded.")

    console.print("Loading model and configuring LoRA…", style="cyan")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    console.print("Connecting to MLflow…", style="cyan")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        experiment_id = client.create_experiment(name=experiment_name)
    except MlflowException:
        experiment_id = mlflow.set_experiment(experiment_name).experiment_id

    if track_system_metrics:
        mlflow.system_metrics.set_system_metrics_sampling_interval(metrics_interval)
        mlflow.system_metrics.set_system_metrics_samples_before_logging(1)

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
        log_system_metrics=track_system_metrics,
    ) as run:
        mlflow.log_params(
            {
                "base_model_name": base_model_name,
                "num_generations": num_generations,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "max_steps": max_steps,
                "max_seq_length": max_seq_length,
                "max_prompt_length": max_prompt_length,
                "max_completion_length": max_completion_length,
                "min_completion_length": min_completion_length,
                "temperature": temperature,
                "prompt_path": str(experiment_info.prompt_path),
                "track_system_metrics": track_system_metrics,
                "metrics_interval": metrics_interval,
                "use_vllm": False,
                "reward_funcs": "reward_one",
            }
        )

        training_args = GRPOConfig(
            temperature=temperature,
            learning_rate=learning_rate,
            weight_decay=0.001,
            warmup_steps=20,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            logging_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_generations=num_generations,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            generation_kwargs={"min_new_tokens": min_completion_length},
            max_steps=max_steps,
            save_steps=100,
            report_to="none",
            output_dir=str(checkpoint_dir),
            use_vllm=False,
        )
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[reward_one],
            args=training_args,
            train_dataset=formatted_examples,
            callbacks=[CustomLoggingCallback],
        )
        console.print("Training…", style="cyan")
        trainer.train()

        if export_model:
            console.print("Exporting merged model…", style="cyan")
            model.save_pretrained_merged(
                str(export_dir), tokenizer, save_method="merged_16bit"
            )

    console.print("Training complete.", style="green")
    console.print(f"MLflow run ID: {run.info.run_id}", markup=False)
    console.print(f"Checkpoint directory: {checkpoint_dir.resolve()}", markup=False)
    if export_model:
        console.print(f"Merged model saved to: {export_dir.resolve()}", markup=False)


if __name__ == "__main__":
    app()
