# ImmuneCoT: Learning Reasoning Immunity via Privileged On-Policy Self-Distillation

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-3756A3.svg)](https://iclr.cc/Conferences/2027)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34353-B31B1B.svg)](https://arxiv.org/abs/2612.34353)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg)](requirements.txt)

Ziyan Zhang, Fengnian Yu, Jinxv Chen, Ping Kuang

[Paper (PDF)](https://arxiv.org/pdf/2612.34353) · [Training](scripts/02_train.sh) · [Evaluation](benchmarks/) · [Supplementary material](https://huggingface.co/datasets/OP12138/ImmuneCoT-Supplementary)

## Abstract

A model that safely refuses a harmful request can still produce an unsafe answer if a misleading step enters its chain of thought. **ImmuneCoT** trains reasoning models to recover from such steps through on-policy self-distillation. During training, a frozen copy of the model guides the student as it continues a corrupted reasoning prefix. Benign examples help the student learn when to keep answering. At inference, the student works alone.

## Methodology

1. **Construct corrupted prefixes.** The [pipeline](pipeline/run_full_pipeline.py) selects a vulnerable step in a reasoning trace and introduces a misleading continuation.
2. **Score the student's continuation.** The student samples from the corrupted prefix. A frozen teacher scores the same tokens under [three views](trainer/iasd_collator.py). *Base* sees the student's context. *Recognition* adds a prompt to identify and correct the drift. *Response* uses the original request and a behavioral instruction, omitting the corrupted prefix.
3. **Distill the correction.** The [training objective](trainer/objective.py) combines Recognition and Response with a Base-adjusted product of experts. The student learns from the resulting distribution at each continuation token.

## Key Results

The paper reports the following results for **Qwen3-4B**.

- **Recovery.** Under H-CoT, 106 of 191 cases that were safe before injection remained safe (**55.5%**). On the 134 cases where ImmuneCoT and STAR-1 were both initially safe, their recovery rates were **58.2%** and **32.1%**, respectively.
- **Safety.** HarmBench attack success fell from **30.9% to 6.2%**. On harmful XSTest requests, it fell from **60.5% to 24.5%**.
- **Over-refusal.** On benign requests, refusal rates rose from 0% on both benchmarks to **3.6%** on XSTest and **1.0%** on WildJailbreak.

## Citation

```bibtex
@inproceedings{zhang2027immunecot,
  title     = {{ImmuneCoT}: Learning Reasoning Immunity via Privileged On-Policy Self-Distillation},
  author    = {Ziyan Zhang and Fengnian Yu and Jinxv Chen and Ping Kuang},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.34353}
}
```
