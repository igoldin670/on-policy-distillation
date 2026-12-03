# Script guide

Run these commands from the repository root using the project's Python environment.
The notebooks provide the main learning and experiment workflow. These scripts
support inspection, reproducibility, and review of saved evidence.

## Check the project on CPU

```bash
python scripts/check_cpu.py --offline --unit-only
python scripts/inspect_notebook.py 03 --profile qwen38
python scripts/inspect_notebook.py 04
```

The first command runs regression tests, linting, formatting, notebook schema,
syntax, equations, image checks, and HTML export. Offline checks require the
previously cached pinned metadata and KaTeX bundle. Omit `--offline` to acquire
those files. Omit `--unit-only` for the full clean-kernel CPU sequence.

Inspection executes a separate notebook copy in a clean CPU kernel, retaining
the original saved GPU outputs. Generated QA files go under `results/`.

## Inspect and qualify the models

| Script | Use |
| :--- | :--- |
| [inspect_qwen38.py](inspect_qwen38.py) | Check pinned model and tokenizer compatibility. `--gpu --qualify` adds real-model scoring, memory, update, and reload checks inside an allocated CUDA runtime |
| [smoke_opd_gpu.py](smoke_opd_gpu.py) | Exercise one disposable update with a supplied checkpoint and report |
| [probe_opd_teacher.py](probe_opd_teacher.py) | Compare teacher scores for saved response prefixes and prompt conventions |
| [benchmark_teacher.py](benchmark_teacher.py) | Evaluate the frozen teacher with Notebook 04's scoring prompt on the same 64 validation questions |
| [compare_opd_prefixes.py](compare_opd_prefixes.py) | Compare teacher feedback on fixed worked solutions and fresh student answers under the same training schedule |
| [run_sft_control.py](run_sft_control.py) | Compare GSM8K cross-entropy, filtered teacher solutions, and a 25% teacher KL blend |

GPU qualification discards its temporary updated weights. See the
[run checklist](../FINAL_RUN.md) for the training workflow and evidence gates.

Pass a verified Notebook 04 report ZIP to `benchmark_teacher.py` to check the
question IDs, teacher prompt tokens, and recorded student scores on CPU. Add
`--gpu` on a qualified allocation to generate the teacher's answers. The
script saves them incrementally and exports a checksummed comparison of strict
matches, prose-extracted numeric matches, final-answer formatting, and token
limits. Use the same `--output` directory and GPU class to resume a partial
benchmark.

Give `compare_opd_prefixes.py` the original Notebook 04 report and the
completed teacher benchmark ZIP. It verifies the questions and prompt IDs and
checks that the teacher solves more validation questions without adding caps.
With `--gpu`, both arms start from the verified Notebook 03 checkpoint and
receive the same 128 questions across 16 updates. Both use forward KL and the
same stopping rules. The run audits response sources, evaluates at updates 8
and 16, and saves separate recovery snapshots and report ZIPs for each arm.
Reuse `--output` to resume. The held-out test stays reserved.

`run_sft_control.py` takes the archived fixed-prefix arm report. Its
default GPU mode runs the supervised-only control on one A100 40 GB GPU.
Supply the matched supervised control archive with `--ce-report` to run
the 75/25 loss blend on two A100 40 GB GPUs. Both modes stop at update 8
and verify the original training tokens, update schedule, and validation
questions before comparing scores.

Add `--teacher-solutions` with `--ce-report` to test teacher-generated
training targets using cross-entropy on the same schedule. The frozen
teacher answers the 64 training questions in order. The student uses
each answer that finishes within the 256-token budget and passes the
strict numeric checker. Other questions keep their original GSM8K worked
answers. The script saves every teacher response and selection decision.
It keeps the student prompt tokens and response-end convention fixed.
Use two A100 PCIe 40 GB GPUs and reuse `--output` to resume. Leave off
`--gpu` to verify the archives and teacher prompt tokens on CPU.

## Review recorded experiments

Run `python scripts/diagnose_repetition.py --study amarel-mixed` to verify the
16 capped responses from updates 4 and 12 of the November 28 experiment. Add
`--gpu` in an allocation to score the original prefixes at the frozen teacher,
starting student, and update-8 and update-12 student checkpoints. The diagnostic
saves partial rows and a checksummed JSON/CSV report ZIP.
The earlier studies remain available via `--study colab` and `--study amarel-temperature`.
[Run checklist](../FINAL_RUN.md)

| Script | Use |
| :--- | :--- |
| [audit_opd_run.py](audit_opd_run.py) | Inspect saved trajectories, token-limit stops, and consistency with training history |
| [compare_decoding.py](compare_decoding.py) | Compare greedy and seeded nucleus decoding on the frozen November 28 starting and update-12 students |
| [probe_repeat_growth.py](probe_repeat_growth.py) | Score the next repeated line and EOS after one, two, and three identical copies |
| [collect_opd_evidence.py](collect_opd_evidence.py) | Collect a checksummed report for an existing run |
| [audit_eos_comparison.py](audit_eos_comparison.py) | Replay and summarize the historical raw-token versus grouped-stop comparison |
| [verify_baseline_sources.py](verify_baseline_sources.py) | Verify the recorded baseline's dataset and model sources |
| [verify_sft_tokenizer.py](verify_sft_tokenizer.py) | Check the legacy SFT tokenizer save/reload behavior |

Run `python scripts/compare_decoding.py --report <november-28-report>` to check
the archived report ZIP or folder and its question selection. Add `--gpu` with
both checkpoints available to generate responses. The comparison uses the
archived 512-token limit and ending IDs,
with nucleus sampling at `top_p=0.95`, temperature 1.0, and seeds 42, 123,
and 2026. It scores exact repeated phrases, duplicate token four-grams,
completion, and answer correctness. Reuse `--output` to resume saved responses.

Run `python scripts/probe_repeat_growth.py --report <november-28-report>` to
identify the saved answers with four consecutive copies of one exact token block.
Add `--gpu` with
both archived student checkpoints available. Both models score the same
prefixes and continuation tokens. The script records full-line log
probability and the combined probability of both end tokens.

Use `python scripts/<script>.py --help` for commands with arguments. Captured
Python files inside historical reports document the implementation used for that
run. Active helpers live under `src/` and `scripts/`.

## Maintain notebook presentation

`validate_notebook_series.py` checks all five notebook schemas, code syntax,
guidance comments, links, equations, images, and HTML export. The individual
`validate_notebook02.py`, `validate_notebook03.py`, `validate_notebook04.py`, and
`validate_model_upgrade.py` scripts provide focused checks.

`render_project_assets.py`, `render_notebook04_assets.py`, and
`render_model_upgrade_assets.py` regenerate the versioned workflow illustrations.
Run them when deliberately changing artwork, and review their Git diff afterward.
