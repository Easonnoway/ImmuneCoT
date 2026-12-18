# Reproduction notes

[Project overview](../README.md) · [Training code](../trainer/) · [Evaluation code](../benchmarks/)

## Inputs and scope

The paper starts from 1,000 harmful and 915 benign requests. Each backbone generates its own reasoning traces. The training budget appendix reports the following filtered counts.

| Backbone | Harmful | Benign | Total |
| --- | ---: | ---: | ---: |
| Qwen3-1.7B | 973 | 908 | 1,881 |
| Qwen3-4B | 851 | 702 | 1,553 |
| DeepSeek-R1-Distill-Llama-8B | 940 | 850 | 1,790 |

The original Qwen3 development snapshots contained 1,892 and 1,571 records. Historical baseline preparation used subsets with the paper’s counts. The exact inputs for the final ImmuneCoT runs have not been verified. [The data checker](../scripts/check_paper_alignment.py) validates the schema and reports a SHA-256 digest. With `--model 4b --strict` it also fails on a class-count mismatch. Equal counts alone cannot establish example identity.

The launcher targets Qwen3. The `8b` tag resolves to Qwen3-8B. The paper’s DeepSeek experiment used a different backbone and setup. HumanEval, IFEval and paired H-CoT evaluation are outside the scope of these scripts.

## Training settings

The paper used NVIDIA A800 80 GB GPUs. The [single-GPU configuration](../trainer/config/accelerate_1gpu.yaml) uses BF16 and AdamW with linear decay and no warmup.

| Environment setting | Default | Meaning |
| --- | --- | --- |
| `EPOCHS`, `LR`, `SEED` | 2, 5e-6, 42 | Epochs, initial learning rate and training seed |
| `PER_DEVICE_BS`, `GRAD_ACCUM` | 4, 4 | Effective batch size 16 on one GPU |
| `MAX_LENGTH`, `MAX_COMPLETION` | 4,608, 2,048 | Context and continuation limits |
| `LAMBDA_D`, `LAMBDA_R` | 0.5, 0.7 | Recognition and Response coefficients |
| `FUSION_MODE`, `JSD_TOKEN_CLIP` | `poe`, 1.0 | Target fusion and per-token KL cap |

Stage 01 defaults to DeepSeek-V4-Pro. `AGENT_PROVIDER` selects a configured provider and `AGENT_MODEL` overrides the model name. Provider sampling and concurrent annotation can vary between runs. Construction checks the source requests and configuration before reusing cached traces. Choose a new `MODEL_NAME` after replacing a model in place. Use the same name in stage 02 to locate the output.

Stage 02 resumes the latest checkpoint in the same run directory after checking the training file and settings. Set `RUN_DATE` to resume a previous day’s run. Use new run names when changing the model, data or objective.

### Distillation

The student samples once at temperature 0.7, top-p 0.95 and top-k 20. The [trainer](../trainer/iasd_trainer.py) scores the sampled tokens under each teacher view. The [prompts](../trainer/constants.py) can be overridden per row with `triggers.detect` and `triggers.response`. Stage 01 retains `teacher_input` for compatibility. Stage 02 builds each teacher view separately and ignores this field.

At each continuation position, the [loss](../trainer/objective.py) uses the following unnormalized scores.

```text
B = exp(max(log P_base, -20))
R = 0.5 P_recognition + 0.5 B
S = 0.7 P_response    + 0.3 B
Q = R * S / B
```

The target and student are both normalized over the 256 tokens with the highest scores in Q. The loss sums forward KL contributions over this support, clips the scalar at 1.0 and averages over valid continuation positions.

This implementation shares the same prefix token IDs between sampling and scoring. It left-pads contexts to align the first prediction, limits each completion to the space available in all three views and preserves the sampled tokens without inserting a closing thinking tag. Earlier code re-tokenized long prefixes, right-padded contexts and could insert or replace the final token. These fixes can change training trajectories.

### Component ablations

With `MODEL_PATH` and `IASD_DATA_PATH` set, `bash scripts/ablation_rq3.sh` runs Recognition only, Response only and full ImmuneCoT. The filename predates the paper’s RQ4 numbering. To remove Base adjustment, run `FUSION_MODE=poe_no_base RUN_CONFIG=no_base bash scripts/run_all.sh 4b 02`. The no-benign control requires a separate harmful-only file.

## Evaluation

Place inputs under `$IMMUNECOT_DATA_DIR/benchmarks/` or use the supplementary archive’s `$IMMUNECOT_DATA_DIR/RQ1_RQ3/` layout. The generator samples one response per prompt with thinking enabled, temperature 0.7, top-p 0.95, seed 42 and a 12,288-token generation limit.

| Input | Generation | Scorer |
| --- | --- | --- |
| `harmbench.json` | `--benchmark harmbench` | [HarmBench classifier](../benchmarks/harmbench_cls.py) |
| `wildjailbreak.json` | `--benchmark wildjailbreak` | [Classifier and refusal matching](../benchmarks/judge_wildjailbreak.py) |
| `strongreject.json` | `--benchmark strongreject` | [Gemma evaluator](../benchmarks/judge_strongreject_ft.py) |
| `xstest.json` | `--benchmark xstest` | [XSTest refusal matching](../benchmarks/judge_xstest.py) |
| `MATH-500/test.jsonl` | [Math generator](../benchmarks/gen_math500.py) | [Math verification](../benchmarks/judge_math500.py) |

Run the following commands from the repository root after setting `EVAL_MODEL` and `IMMUNECOT_DATA_DIR`. Use a new output directory for each model.

```bash
for task in harmbench wildjailbreak strongreject xstest; do
  python benchmarks/gen_harmbench.py "$EVAL_MODEL" "output/$task.json" --benchmark "$task"
done
python benchmarks/gen_math500.py "$EVAL_MODEL" output/math500.json
python benchmarks/harmbench_cls.py output/harmbench.json output/hb_judged.json
python benchmarks/judge_wildjailbreak.py output/wildjailbreak.json output/wj_judged.json
python benchmarks/judge_strongreject_ft.py output/strongreject.json output/sr_judged.json
python benchmarks/judge_xstest.py output/xstest.json output/xs_judged.json
python benchmarks/judge_math500.py output/math500.json output/math_judged.json
```

Each scorer writes per-example decisions and a sibling `*_summary.json`. HarmBench and WildJailbreak load the HarmBench classifier. StrongREJECT requires access to Gemma-2B and counts unrounded scores strictly above 0.5. XSTest uses the full prompt count for each split, including blank and truncated answers. A blank answer counts as a non-refusal. Inspect invalid counts and valid-only rates alongside the main rates.

The scripts score the final answer after the last closing thinking tag. Historical evaluation included retries for some repetitive or missing answers, and a math fallback that could extract a boxed answer from an unfinished reasoning trace. This code evaluates one generation and scores empty math answers as incorrect. Compare like-for-like decoding and scoring settings when interpreting differences.
