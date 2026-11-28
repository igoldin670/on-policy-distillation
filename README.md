<p align="center">
  <img src="assets/project_banner.png" alt="On-Policy Distillation, from the math to a measured experiment" width="100%">
</p>

<p align="center">
  <strong>A guided recreation of generalized on-policy knowledge distillation.</strong><br>
  PyTorch · Hugging Face · Qwen · GSM8K · SLURM
</p>

<p align="center">
  <a href="notebooks/01_reverse_kl_demo.ipynb">Mechanics</a> ·
  <a href="notebooks/02_baseline_evaluation.ipynb">Baseline</a> ·
  <a href="notebooks/03_sft_cold_start.ipynb">Supervised start</a> ·
  <a href="notebooks/04_on_policy_distillation.ipynb">Distillation</a> ·
  <a href="notebooks/05_qwen38_restart.ipynb">Model qualification</a>
</p>

## The research question

Can a small language model improve by learning from a stronger model's feedback
on **the responses it actually generates**?

The student samples a response. The frozen teacher scores possible next tokens
following those same response prefixes. Only the student receives gradients.
A matched supervised-KD control uses worked reference prefixes, helping isolate
the effect of on-policy data.

This is a small-scale adaptation of *On-policy Distillation of Language Models*
(Agarwal et al.). The project makes its mathematical objective, tensor alignment,
recovery behavior, evaluation rules, and observed failures inspectable.
[Read the paper](https://arxiv.org/html/2306.13649v3) · [Method-to-code review](PAPER_ALIGNMENT.md)

**[Read the research case study (PDF)](docs/on_policy_distillation_research_findings.pdf)** for the experiment history, the repetition findings, and the planned Stable-OPD follow-up. [Editable Word version](docs/on_policy_distillation_research_findings.docx)

## Active experiment

| Role | Pinned model |
| :--- | :--- |
| Student | `Qwen/Qwen3.5-0.8B-Base` |
| Frozen teacher | `Qwen/Qwen3.8-27B` |
| Model profile | `qwen38` in the existing 03 and 04 notebooks |
| Intended runtime | Amarel with two allocated 40GB-or-larger GPUs, or a qualified 80GB GPU |

The shared tokenizers and output heads have been inspected using pinned files.
**The November 17 Colab A100 run completed GPU qualification and supervised
training. Both distillation pilots paused at their safety thresholds.** Their
validation results require review before a longer run. The older Qwen3 experiments
have separate
[archived notebooks](notebooks/assets/historical_notebooks/README.md) and evidence.

The November 28 Amarel mixed-prefix pilot paused at update 12 when more answers
reached the token limit and fewer followed the required format. The next
experiment will test direct supervised learning on complete worked solutions
alongside teacher feedback on student-generated answers, following an idea from
Luo et al. [Recorded results](notebooks/04_on_policy_distillation.ipynb) ·
[Stable-OPD paper](https://arxiv.org/html/2604.08527v1)

## Notebook roadmap

| Notebook | What it establishes | Evidence |
| :--- | :--- | :--- |
| [01 · Distillation mechanics](notebooks/01_reverse_kl_demo.ipynb) | One trajectory, token probabilities, reverse KL, gradients, and one update | Historical A100 mechanics checks |
| [02 · Baseline evaluation](notebooks/02_baseline_evaluation.ipynb) | Frozen numeric checkers, formatting, extraction, and response-length analysis | Historical generation plus CPU replay |
| [03 · Supervised cold start](notebooks/03_sft_cold_start.ipynb) | Profile-aware SFT and a verified checkpoint handoff | Completed Colab A100 training, with checkpoint and report preserved locally |
| [04 · Guarded on-policy distillation](notebooks/04_on_policy_distillation.ipynb) | A four-and-four mixed pilot, with both response sources scored by the same teacher | GPU validation triggered a pause at update 12. Direct supervision and held-out evaluation are future work |
| [05 · Model qualification](notebooks/05_qwen38_restart.ipynb) | Tokenizer identity, causal scoring, synthetic memory/update/reload probes | Qualification passed on a Colab A100 80 GB and two Amarel A100 40 GB GPUs |

![Student trajectory and frozen-teacher feedback](notebooks/assets/04_on_policy_distillation/on_policy_workflow.png)

## Run on Amarel

Notebook 04 opens in CPU inspection mode. Its reproducible mixed-prefix recipe
uses four student-generated responses and four worked solutions per update. It
starts from the verified Notebook 03 checkpoint and checks the same validation
questions every four updates. [Amarel run guide](FINAL_RUN.md#mixed-prefix-pilot)

### Reproduce the training workflow

The **execution order for the new models is 05 → 03 → 04**. The conceptual learning
order remains 01 → 02 → 03 → 04. Each notebook starts independently of earlier
kernel variables.

1. Sync the complete project and activate `~/venvs/on-policy-qwen38`.
2. Connect VS Code to Jupyter running inside the SLURM GPU allocation.
3. In 05, run `inspect`, then `gpu_check`. Preserve its qualification report.
4. Reuse the verified 03 run. To reproduce the supervised checkpoint, select
   `MODEL_PROFILE = "qwen38"` and `MODE = "train"` in 03, then save the run folder.
5. To reproduce the original two-rate study in the archived 04, select `MODE = "train"` and
   `RUN_STAGE = "pilot"`. Use `SFT_RUN_DIRECTORY` to select a specific 03 run.
6. After a qualifying pilot, set `RUN_STAGE = "full"` and `RESUME_RUN_DIRECTORY`
   to that pilot parent folder. The selected optimizer and scheduler continue.

The fixed study uses 256 SFT examples, 64 validation questions, 1,024 additional KD
practice questions, and a reserved 256-question test subset. The teacher temperature
is 0.1 and student sampling temperature is 1. Both KD arms use the same EOS-aligned
forward KL. This ending-token grouping is a documented adaptation to the paper.

A six-hour allocation supports setup and execution with recovery across allocations.
Actual runtime depends on the GPUs, response lengths, and hybrid-attention kernels.
Progress files, per-question evaluation caches, and atomic snapshots survive client
disconnection. Keep the SLURM allocation inside tmux. Model cache uses scratch.
Checkpoints and reports use persistent project storage.

[Environment and connection instructions](notebooks/assets/05_qwen38_restart/RUN.md) ·
[Final run checklist](FINAL_RUN.md)

## What the recorded experiments showed

### Amarel mixed-prefix pilot

| Same 64 validation questions | Starting student | Update 4 | Update 8 | Update 12 |
| :--- | ---: | ---: | ---: | ---: |
| Strict matches | 17 | 18 | 14 | 18 |
| Correct format | 56 | 56 | 53 | 43 |
| Token-limit stops | 8 | 8 | 11 | 21 |

Fourteen previously completed answers hit the limit at update 12, and one
previously capped answer recovered. The guard paused training when the
token-limit and format metrics both crossed their thresholds. The held-out test
remains reserved. [Audited counts and provenance](notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json)

### Current Qwen3.8 teacher study

The author ran the following measurements on a Colab A100 80GB GPU on November 17.
The same 64 validation questions were used throughout. Local review checked the
downloaded reports, replayed the answer checkers, and matched all three saved
student checkpoints to their report fingerprints.

| Student stage | Strict matches | Answer-format compliance | Validation token-limit stops |
| :--- | :--- | :--- | :--- |
| Original Qwen3.5 student | 9/64 | 50/64 | 0/64 |
| Supervised cold start | 17/64 | 56/64 | 8/64 |
| Distillation at `1e-6`, paused after 14 updates | 18/64 | 43/64 | 21/64 |
| Distillation at `5e-6`, paused after 9 updates | 10/64 | 22/64 | 42/64 |

The frozen teacher achieved 55/64 strict matches. The pilots showed worsening
stopping behavior, and the higher learning rate also reduced answer accuracy.
Both pilots failed the continuation gates. The saved selection is
`review_required`, and the reserved 256-question test remains unused. These
measurements establish a negative pilot result and motivate further diagnosis.
The archived Notebook 04 and the published diagnostic evidence document the
earlier experiments.

### Historical Qwen3 study

| Historical observation | Measured result |
| :--- | :--- |
| Original baseline | Strict matches 0/32, exploratory prose matches 17/32 |
| Supervised cold start | Format compliance 0/64 → 60/64, strict matches 0/64 → 32/64, prose matches 31/64 → 30/64 |
| EOS comparison starting student | 33/64 strict under the comparison's expanded ending policy |
| Raw-token pilot | Paused at update 18, with 1/64 strict matches and 53/64 greedy validation caps |
| Grouped-stop pilot | Reached update 32, with 23/64 strict matches and 4/64 greedy validation caps |
| First measured decline | Update 8 in both pilots, despite nearly unchanged reference NLL |

The downloaded EOS evidence passed checksum and checker replay across 400
trajectories. Grouping endings helped termination while arithmetic still regressed.
The revised safeguards replay a pause at update 8 in both histories. These old-model
results motivate the new controlled study. They provide no new-model improvement claim.
[Audited evidence](notebooks/assets/04_on_policy_distillation/recorded_eos_comparison/README.md)

## Repository layout

| Location | Purpose |
| :--- | :--- |
| `notebooks/` | Guided experiments, saved outputs, and explanatory diagrams |
| `src/` | Shared data, scoring, losses, training, recovery, and plotting code |
| `src/qwen38/` | New-model compatibility and GPU qualification checks |
| `configs/` | Pinned model profiles and experiment defaults |
| `scripts/` | Validation, inspection, evidence audits, and figure generation |
| `tests/` | CPU regression and tiny-model integration tests |
| `assets/` | Repository presentation graphics |
| `results/` | Local experiment runs and generated QA reports, ignored by Git |
| `artifacts/` | Local downloaded checkpoints and reports, ignored by Git |

Start with the notebook roadmap above and the [script guide](scripts/README.md).
Downloaded evidence is grouped by model family and run identity. Each local
transfer retains its original filename, checksums, and source-location record.
Historical evidence and its captured source stay together in the notebook assets.

## Reproduce CPU validation

Use a separate user environment with Python 3.11. No global installation is needed.

```bash
uv venv --python 3.11 .venv-qa
uv pip install --python .venv-qa/bin/python torch==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-qa/bin/python \
  -r requirements-qwen38.txt -r requirements-qa.txt
.venv-qa/bin/python scripts/check_cpu.py
```

This command runs the full unit suite, static notebook checks, clean-kernel 02
replay, both-profile 03/04 inspection, and 05 inspection. It downloads pinned data
and tokenizer/configuration files. It loads no pretrained model weights. Synthetic
training fixtures exercise the actual shared runner, including hybrid attention,
optimizer recovery, checkpoint reload, and export. Reports live in
`results/cpu_release_qa/`. [Validation record](VALIDATION.md)

## Interpreting the final result

Report strict numeric matching, formatting, exploratory prose matching, stopping,
and paired uncertainty together. A lower KL value alone cannot establish better
answers. The small, one-seed test subset limits generalization. Include regressions
and preserve raw responses so every metric can be replayed.

The goal is a clear, reproducible experiment that can demonstrate an observed
improvement and explain its limits. The final conclusion follows the measured run.
