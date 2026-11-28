# Script guide

Run these commands from the repository root using the project's Python environment.
The notebooks provide the main learning and experiment workflow. These scripts
support inspection, reproducibility, and review of saved evidence.

## Check the project on CPU

```bash
python scripts/check_cpu.py --offline --unit-only
python scripts/inspect_notebook.py 03 --profile qwen38
python scripts/inspect_notebook.py 04 --profile qwen38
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

GPU qualification discards its temporary updated weights. See the
[run checklist](../FINAL_RUN.md) for the training workflow and evidence gates.

## Review recorded experiments

`python scripts/diagnose_repetition.py` prepares the six recorded Qwen3.8 failure
cases using the complete pilot report and the three checkpoint inventories.
Add `--gpu` in an allocated runtime to measure frozen teacher/student predictions.
Use `--study amarel-temperature` for the six newly capped November 19 questions,
the Notebook 03 checkpoint, and the temperature-1.0 update-8 checkpoint.
The diagnostic writes partial JSON rows and a final verified JSON/CSV report ZIP.
The [run checklist](../FINAL_RUN.md) describes paths and notebook mode selection.

| Script | Use |
| :--- | :--- |
| [audit_opd_run.py](audit_opd_run.py) | Inspect saved trajectories, token-limit stops, and consistency with training history |
| [collect_opd_evidence.py](collect_opd_evidence.py) | Collect a checksummed report for an existing run |
| [audit_eos_comparison.py](audit_eos_comparison.py) | Replay and summarize the historical raw-token versus grouped-stop comparison |
| [verify_baseline_sources.py](verify_baseline_sources.py) | Verify the recorded baseline's dataset and model sources |
| [verify_sft_tokenizer.py](verify_sft_tokenizer.py) | Check the legacy SFT tokenizer save/reload behavior |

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
