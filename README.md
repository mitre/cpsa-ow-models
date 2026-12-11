# Open-Weight Models for CPSA

This repository includes approaches for fine-tuning open-weight models to perform
cryptographic protocol development tasks with the Cryptographic Protocol Shapes
Analyzer (CPSA). It includes code to reproduce the results in our technical paper,
*Large Language Models to Improve Cryptographic Protocols*.

## Related repositories

These three repositories accompany *Large Language Models to Improve Cryptographic Protocols*:

| Repository | Contents |
| --- | --- |
| [cpsa-assistant](https://github.com/mitre/cpsa-assistant) | Protocol repair prompts, evaluation, dataset generation, reward, and score. |
| [cpsa-ow-models](https://github.com/mitre/cpsa-ow-models) | GRPO and supervised fine-tuning of open-weight models, with model serving instructions. |
| [cpsa-assistant-data](https://github.com/mitre/cpsa-assistant-data) | SQLite datasets: Seeds, payload augmentations, and interleaving augmentations. |

## Notice

This was produced for the U.S. Government under Basic Contract No.
W56KGU-18-D-0004, and is subject to the Rights in Noncommercial Computer
Software and Noncommercial Computer Software Documentation Clause 252.227-7014
(FEB 2012).

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

©2026 The MITRE Corporation. All Rights Reserved. Approved for Public release. Distribution unlimited. Case 26-2464.

Licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for the
government-contract and MITRE notices.

This project contains content developed by The MITRE Corporation. If this code is used in a deployment or embedded within another
project, it is requested that you send an email to opensource@mitre.org in order
to let us know where this software is being used.

## Getting started

Run the commands below from the repository root on a CUDA-capable NVIDIA GPU host with `uv` and Git installed. Clone [cpsa-assistant](https://github.com/mitre/cpsa-assistant) into a `cpsa-assistant/` subfolder before running setup:

```bash
git clone https://github.com/mitre/cpsa-assistant.git cpsa-assistant
```

Its Python import package is `cpsa_assistant`.

Obtain Seeds, payload augmentations, and interleaving augmentations from [cpsa-assistant-data](https://github.com/mitre/cpsa-assistant-data). Both augmentation datasets are derived from the seed protocols. Configure their paths following the [CPSA Assistant database instructions](https://github.com/mitre/cpsa-assistant#database-configuration). Both GRPO scripts select the `payloadaugs` dataset, and both SFT scripts select `interleavings`. All four use the `ESG` prompt specification. These selections are defined in each script's `experiment_info`.

Choose one of the workflows below. Each setup script creates a separate Python 3.12 virtual environment, installs its training requirements with CUDA-enabled PyTorch, and installs `cpsa-assistant` as an editable package. Run setup once, use `--help` to inspect options, then launch the corresponding run script.

Each run script starts an MLflow server, activates the matching environment, runs training, and stops the server when the job exits.

### Serving environment

Install vLLM once in a separate environment, following the [vLLM GPU installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/):

```bash
uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python --torch-backend=auto vllm
```

The serving examples below use merged 16-bit models, following [Unsloth's vLLM deployment guide](https://unsloth.ai/docs/basics/inference-and-deployment/vllm-guide). GRPO exports these models automatically; SFT saves adapters that must first be merged using the commands below. Run exports in the corresponding training environment and serve the result with `.venv-vllm`.

Finish training before serving on the same GPU. These examples use port `8000`, so run one server at a time or select another `--port`. Merged weights require more memory than the 4-bit training models; add `--tensor-parallel-size N` to use multiple GPUs if needed. The context limits shown match the training defaults; adjust them if you changed `--max-seq-length`.

For model-specific requirements and tuning, see the [Gemma 4](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html) and [GPT-OSS](https://docs.vllm.ai/projects/recipes/en/stable/OpenAI/GPT-OSS.html) vLLM recipes. The Gemma examples use `--language-model-only` for CPSA text workloads.

## Gemma 4 GRPO

Training script: [gemma4-grpo-cpsa.py](src/fine_tuning/grpo/gemma4-grpo-cpsa.py). Requirements: [requirements-gemma4-unsloth-grpo.txt](src/fine_tuning/grpo/requirements-gemma4-unsloth-grpo.txt).

```bash
bash scripts/setup_gemma4-unsloth-grpo.sh
.venv-gemma4-grpo/bin/python src/fine_tuning/grpo/gemma4-grpo-cpsa.py --help
bash scripts/run_gemma4-unsloth-grpo.sh
```

### Serve with vLLM

By default, this script trains Gemma 4 E4B and exports a merged 16-bit model to `gemma-4-E4B-it-unsloth-bnb-4bit-MM-DD-YYYY/`, using the training date. Set the path below to the directory printed as `Merged model saved to`, or your custom `--export-dir`. Export must be enabled, as it is by default; `--no-export-model` skips this artifact.

```bash
GEMMA4_GRPO_MODEL_DIR="/absolute/path/to/merged-export"
.venv-vllm/bin/vllm serve "$GEMMA4_GRPO_MODEL_DIR" \
  --served-model-name cpsa-gemma4-grpo \
  --language-model-only \
  --max-model-len 11000 \
  --host 127.0.0.1 \
  --port 8000
```

## Gemma 4 SFT

Training script: [gemma4-sft-cpsa.py](src/fine_tuning/sft/gemma4-sft-cpsa.py). Requirements: [requirements-gemma4-unsloth-sft.txt](src/fine_tuning/sft/requirements-gemma4-unsloth-sft.txt).

```bash
bash scripts/setup_gemma4-unsloth-sft.sh
.venv-gemma4-sft/bin/python src/fine_tuning/sft/gemma4-sft-cpsa.py --help
bash scripts/run_gemma4-unsloth-sft.sh
```

### Serve with vLLM

This script saves a LoRA adapter for Gemma 4 E2B to `gemma4_sft_lora_082226/` by default. Reload the adapter and merge it into a standalone 16-bit model once, then start vLLM. If you used `--output-dir`, replace the adapter path below with that directory. Unsloth reloads the base model identified by the adapter's configuration.

```bash
.venv-gemma4-sft/bin/python - <<'PY'
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./gemma4_sft_lora_082226",
    max_seq_length=2048,
    load_in_4bit=True,
)
model.save_pretrained_merged(
    "gemma4_sft_merged_16bit", tokenizer, save_method="merged_16bit"
)
tokenizer.save_pretrained("gemma4_sft_merged_16bit")
PY

.venv-vllm/bin/vllm serve ./gemma4_sft_merged_16bit \
  --served-model-name cpsa-gemma4-sft \
  --language-model-only \
  --max-model-len 2048 \
  --host 127.0.0.1 \
  --port 8000
```

## GPT-OSS GRPO

Training script: [gptoss-grpo-cpsa.py](src/fine_tuning/grpo/gptoss-grpo-cpsa.py). Requirements: [requirements-gptoss-unsloth-grpo.txt](src/fine_tuning/grpo/requirements-gptoss-unsloth-grpo.txt).

```bash
bash scripts/setup_gptoss_unsloth_grpo.sh
.venv-gptoss-grpo/bin/python src/fine_tuning/grpo/gptoss-grpo-cpsa.py --help
bash scripts/run_gptoss_unsloth_grpo.sh
```

### Serve with vLLM

By default, this script trains GPT-OSS 20B and exports a merged 16-bit model to `gpt-oss-20b-MM-DD-YYYY/`, using the training date. Set the path below to the directory printed as `Merged model saved to`, or your custom `--export-dir`. Export must be enabled, as it is by default; `--no-export-model` skips this artifact.

```bash
GPTOSS_GRPO_MODEL_DIR="/absolute/path/to/merged-export"
.venv-vllm/bin/vllm serve "$GPTOSS_GRPO_MODEL_DIR" \
  --served-model-name cpsa-gptoss-grpo \
  --max-model-len 20000 \
  --host 127.0.0.1 \
  --port 8000
```

## GPT-OSS SFT

Training script: [gptoss-sft-cpsa.py](src/fine_tuning/sft/gptoss-sft-cpsa.py). Requirements: [requirements-gptoss-unsloth-sft.txt](src/fine_tuning/sft/requirements-gptoss-unsloth-sft.txt).

```bash
bash scripts/setup_gptoss_unsloth_sft.sh
.venv-gptoss-sft/bin/python src/fine_tuning/sft/gptoss-sft-cpsa.py --help
bash scripts/run_gptoss_unsloth_sft.sh
```

### Serve with vLLM

This script saves a LoRA adapter for GPT-OSS 20B to `gptoss_sft_lora_082226_2/` by default. Reload the adapter and merge it into a standalone 16-bit model once, then start vLLM. If you used `--output-dir`, replace the adapter path below with that directory. Unsloth reloads the base model identified by the adapter's configuration.

```bash
.venv-gptoss-sft/bin/python - <<'PY'
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./gptoss_sft_lora_082226_2",
    max_seq_length=2048,
    load_in_4bit=True,
)
model.save_pretrained_merged(
    "gptoss_sft_merged_16bit", tokenizer, save_method="merged_16bit"
)
tokenizer.save_pretrained("gptoss_sft_merged_16bit")
PY

.venv-vllm/bin/vllm serve ./gptoss_sft_merged_16bit \
  --served-model-name cpsa-gptoss-sft \
  --max-model-len 2048 \
  --host 127.0.0.1 \
  --port 8000
```

## Querying a served model

After vLLM reports that the server is ready, use its [OpenAI-compatible API](https://docs.vllm.ai/en/stable/serving/online_serving/). List the available model names:

```bash
curl http://127.0.0.1:8000/v1/models
```

Send a chat request using the `--served-model-name` from the chosen serving command. For example, with the Gemma 4 GRPO server:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "cpsa-gemma4-grpo",
    "messages": [{"role": "user", "content": "Summarize the purpose of CPSA."}],
    "max_tokens": 512
  }'
```

Use the same prompt structure and system instructions as the training data when evaluating CPSA suggestions. For remote access, forward port `8000` to your local machine.

## Tracking training

While a run script is active, open its MLflow UI on the training host, or forward the corresponding port when working remotely:

| Workflow | MLflow UI |
| --- | --- |
| Gemma 4 GRPO | http://127.0.0.1:5002 |
| Gemma 4 SFT | http://127.0.0.1:5010 |
| GPT-OSS GRPO | http://127.0.0.1:5003 |
| GPT-OSS SFT | http://127.0.0.1:5011 |

To customize training, inspect the options with the matching `--help` command above. When launching a Python entry point directly, start an MLflow server separately or use `--tracking-uri` to connect to an existing server.
