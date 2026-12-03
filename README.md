<p align="center">
  <img src="assets/project_banner.png" alt="On-Policy Distillation, from the math to a measured experiment" width="100%">
</p>

<p align="center">
  <strong>A guided recreation of generalized on-policy knowledge distillation on GSM8K</strong><br>
  PyTorch · Hugging Face · Qwen · Slurm
</p>

<p align="center">
  <a href="docs/on_policy_distillation_research_findings.pdf">Research report (PDF)</a> ·
  <a href="notebooks/04_on_policy_distillation.ipynb">Distillation notebook</a> ·
  <a href="VALIDATION.md">Experiment evidence</a>
</p>

## Research question

Can a small language model improve by learning from a frozen teacher's feedback
on **the responses it generates**?

The student writes an answer one token at a time. The teacher scores what could
come next at each of those same prefixes. The student updates its weights to
learn from those scores. The repository traces that process from a single
response through supervised training, guarded distillation, and controlled
comparisons. The student is `Qwen/Qwen3.5-0.8B-Base` and the frozen teacher is
`Qwen/Qwen3.8-27B`. [GKD paper](https://arxiv.org/abs/2306.13649) ·
[Method-to-code review](PAPER_ALIGNMENT.md)

![The student generates a response and the frozen teacher scores its prefixes](notebooks/assets/04_on_policy_distillation/on_policy_workflow.png)

## What we found

**Supervised fine-tuning improved strict accuracy from 9/64 to 17/64.** The
distillation pilots verified the training mechanism. Notebook 03 remains the
accepted checkpoint because the later pilots missed the promotion criteria.

| Same 64 validation questions | Strict numeric matches | Correct format | Hit the token limit |
| :--- | ---: | ---: | ---: |
| Original Qwen3.5 student | 9 | 50 | 0 |
| Notebook 03 supervised student | 17 | 56 | 8 |
| Frozen Qwen3.8 teacher | 55 | 58 | 6 |
| November 28 mixed-prefix pilot, update 12 | 18 | 43 | 21 |
| GSM8K-only control, update 8 | 19 | 57 | 7 |
| 75% worked-answer cross-entropy + 25% teacher KL, update 8 | 19 | 56 | 8 |
| Filtered teacher solutions + GSM8K fallbacks, update 8 | 15 | 55 | 8 |

The teacher benchmark reproduced all 64 Colab responses on Amarel. The three
eight-update supervised comparisons used the same starting checkpoint and
question order. The held-out test stays reserved. [Run provenance and quality gates](VALIDATION.md)

- **Decoding affected completion.** On the 14 questions that newly capped in the
  November 28 pilot, the updated student's greedy responses repeated a line
  three or more times on **10/14** questions. With top-p sampling across three
  seeds, **0/42** responses met that repetition threshold, **33/42** finished,
  and **2/42** scored correct. [Decoding replay](VALIDATION.md#frozen-checkpoint-decoding-comparison--december-2-2026)
- **Both checkpoints showed repetition feedback.** Across six saved loops,
  both students scored identical prefixes. The next copy became more likely as copies
  accumulated. The increase was larger at update 12 in one case. Why the
  updated student entered more greedy loops remains open. [Matched-prefix probe](VALIDATION.md#repeat-probabilities-at-identical-prefixes--december-3-2026)

[Research report (Word)](docs/on_policy_distillation_research_findings.docx) ·
[Recorded follow-up metrics](notebooks/assets/04_on_policy_distillation/recorded_december_follow_up.json)

## Notebook roadmap

| Notebook | What it shows | Verification |
| :--- | :--- | :--- |
| [01 · Distillation mechanics](notebooks/01_reverse_kl_demo.ipynb) | One response, aligned token probabilities, reverse KL, gradients, and one update | Historical A100 mechanics check |
| [02 · Baseline evaluation](notebooks/02_baseline_evaluation.ipynb) | Numeric matching, answer format, and response lengths | Recorded generations and CPU replay |
| [03 · Supervised cold start](notebooks/03_sft_cold_start.ipynb) | Learn from GSM8K worked solutions and save a checkpoint | Completed Colab A100 run |
| [04 · Guarded on-policy distillation](notebooks/04_on_policy_distillation.ipynb) | Teacher feedback on student attempts, supervised recovery, and stability checks | Completed pilot measurements and saved safety stops |
| [05 · Model qualification](notebooks/05_qwen38_restart.ipynb) | Tokenizer identity, memory, scoring, and checkpoint reload | Colab A100 80 GB and two Amarel A100 40 GB GPUs |

## Reproduce the checks

```bash
uv venv --python 3.11 .venv-qa
uv pip install --python .venv-qa/bin/python torch==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-qa/bin/python \
  -r requirements-qwen38.txt -r requirements-qa.txt
.venv-qa/bin/python scripts/check_cpu.py
```

This runs the CPU regressions, notebook rendering checks, and isolated notebook
replays. It downloads pinned tokenizer, model configuration, and data files.
The CPU checks use a tiny synthetic model for training and recovery.

For GPU reproduction, qualify the allocation with Notebook 05 and use the
matching Notebook 03 checkpoint. Notebook 04 opens in inspection mode and
contains the eight-update recovery pilot. Published evidence includes selected
verified measurements and archived outputs. Full reports and model weights
are stored separately so the repository stays small.
[Amarel run guide](FINAL_RUN.md) · [Diagnostic commands](scripts/README.md) ·
[Earlier Qwen3 experiments](notebooks/assets/historical_notebooks/README.md)

| Location | Purpose |
| :--- | :--- |
| `notebooks/` | Guided experiments, saved outputs, and diagrams |
| `src/` | Shared data, scoring, losses, training, and recovery |
| `configs/` | Pinned model profiles and recipes |
| `scripts/` and `tests/` | Reproduction, evidence audits, and regression checks |
| `docs/` | Mentor-facing research report in PDF and Word |
| `results/` and `artifacts/` | Local run evidence and checkpoints, ignored by Git |

## Next experiment

The recreation and its diagnostic comparisons are complete. The next research
question is whether a correct-answer reward improves on-policy distillation.
First, sample several attempts per training question and check whether the
student produces enough correct, complete answers to learn from. Then compare
reward-only training with the same reward plus frozen-teacher feedback. Evaluate
both on the fixed validation set and repeat any promising result across training
seeds. [GKD with sequence-level rewards](https://arxiv.org/html/2306.13649v3#S3.SS2)
