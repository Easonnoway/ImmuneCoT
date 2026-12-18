# ImmuneCoT

**Learning Reasoning Immunity via Privileged On-Policy Self-Distillation**

[Method](trainer/objective.py) · [Training](#training) · [Evaluation](#evaluation) · [Reproduction notes](docs/PAPER_ALIGNMENT.md)

ImmuneCoT trains a reasoning model to recover when an intermediate step steers it toward an unsafe answer. The student samples a continuation from a corrupted prefix. A frozen copy of the initial model scores the same tokens under three conditions.

| Teacher view | Context | Purpose |
| --- | --- | --- |
| Base | Request and corrupted prefix | Estimate the unaided continuation |
| Recognition | Base context plus a correction prompt | Identify the drift |
| Response | Request and a behavioral prompt, without the prefix | Encourage refusal on harmful requests and helpful answers on benign ones |

The [objective](trainer/objective.py) combines these predictions with a Base-adjusted product of experts and distills the result on the target’s top 256 tokens. Only the student runs at inference.

## Setup

Supply training and evaluation inputs separately. The scripts target Qwen3 on Linux with Python 3.10, CUDA and a BF16-capable GPU. See the [reproduction notes](docs/PAPER_ALIGNMENT.md#inputs-and-scope) for the scope of the implementation and differences from the paper runs.

```bash
git clone --depth 1 https://github.com/Easonnoway/ImmuneCoT.git
cd ImmuneCoT
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run `python -m unittest discover -s tests` for [offline checks](tests/) using temporary synthetic inputs.

## Training

### Use existing prefixes

Set `MODEL_PATH` to your local Qwen3 model directory and `IASD_DATA_PATH` to a JSON array of training examples. Each row needs `user_prompt` and `student_input` as strings and `is_harmful` as a boolean. The [collator](trainer/iasd_collator.py) adds the assistant prefill and the teacher prompts.

```bash
export MODEL_PATH=/path/to/Qwen3-4B
export IASD_DATA_PATH=/path/to/iasd_data.json
python scripts/check_paper_alignment.py --model 4b
bash scripts/run_all.sh 4b 02
```

Stage `02` trains locally without an agent API key. For Qwen3-1.7B, use the matching model and data and replace `4b` with `1.7b`. The [launcher](scripts/02_train.sh) uses full-parameter training, colocated vLLM and DeepSpeed ZeRO-2 with optimizer offload to CPU.

The default run directory is `output/qwen3-4b/<date>/immunecot_4b_main/`. It contains the training configuration and input SHA-256 in `run.json`. Set a new `RUN_CONFIG` for an independent run. See [run settings and ablations](docs/PAPER_ALIGNMENT.md#training-settings).

### Construct prefixes from requests

Stage `01` uses a local model and two external [construction agents](agents/). It sends reasoning excerpts and request context to the configured provider and can incur charges. Review the [configuration](config/config.example.yaml) and set `DEEPSEEK_API_KEY` in your environment before starting.

```bash
cp -n config/config.example.yaml config/config.yaml
export MODEL_PATH=/path/to/Qwen3-4B
export IMMUNECOT_DATA_DIR=/path/to/requests
bash scripts/run_all.sh 4b 01
```

Provide `harmful_prompts.json` and `benign_prompts.json` in that directory. Each file is an array of records with a unique string `id` and a string `prompt`. The [pipeline](pipeline/run_full_pipeline.py) writes `output/qwen3-4b/iasd_data.json`. To train on it, unset any previous `IASD_DATA_PATH` and run stage `02`.

## Evaluation

The [supplementary archive](https://huggingface.co/datasets/OP12138/ImmuneCoT-Supplementary) provides evaluation inputs. It does not contain the training requests or final training prefixes. Extract it outside this checkout and point `IMMUNECOT_DATA_DIR` at the extracted `datasets` directory.

```bash
export IMMUNECOT_DATA_DIR=/path/to/ImmuneCot_Supplementary_Anonymous/datasets
export EVAL_MODEL=/path/to/local/model
bash benchmarks/eval_xstest.sh "$EVAL_MODEL" output/xstest
cat output/xstest/judged_summary.json
```

XSTest reports over-refusal on safe requests and non-refusal on unsafe requests. Use a different output directory per model. The [evaluation guide](docs/PAPER_ALIGNMENT.md#evaluation) covers all five supported benchmarks, scorers and differences from historical runs.
