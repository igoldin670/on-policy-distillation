# Final Amarel run checklist

## Mixed-prefix pilot

On November 28, 2026 the two-A100 run paused at update 12. Validation moved from
17 to 18 strict matches, 56 to 43 formatted answers, and 8 to 21 token-limit
stops on the same 64 questions. The update-8 and update-12 snapshots serve as
diagnostic evidence. Keep the held-out test reserved.
[Verified counts](notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json)

Open [Notebook 04](notebooks/04_on_policy_distillation.ipynb) in CPU inspection
mode to check the recipe. To reproduce the mixed pilot on qualified GPUs, set
`MODE = "train"` and leave `RUN_STAGE = "mixed_prefix_pilot"`. Select the verified
Notebook 03 run or let the notebook find it. Leave `RESUME_RUN_DIRECTORY = None`
for the first launch.

Each update averages four fresh student responses and four worked solutions
with the same frozen teacher, grouped-EOS forward KL, temperature 1.0, and
learning rate 1e-6. The run stops by update 16. It saves a boundary and measures
the same 64 validation questions every four updates. Teacher qualification
still applies. The completed teacher benchmark is already recorded, so the
pilot spends its validation time comparing student checkpoints.

Use the reported `gkd_mixed_prefix_*` directory to recover a walltime pause
with the same source and recipe. A quality pause preserves the evidence for
review. The longer-run gates require at least 17 strict matches, at least 56
formatted answers, and at most 8 capped answers at update 16. The held-out
test stays reserved.

### Planned Stable-OPD follow-up

Start again from the verified Notebook 03 checkpoint. Keep four on-policy
responses per update, the same grouped-EOS forward KL for those responses, and
the same four worked solutions. Replace the teacher KL on the worked solutions
with response-only cross-entropy including each real end token. Keep the
question order, validation set, safety guard, and 16-update limit fixed.

Luo et al. used a sampled reverse-KL objective and also penalized KL drift from
a frozen starting student. The forward-KL supervised-loss experiment isolates
the effect of direct instruction on complete answers. The reference penalty
remains a separate experiment. [Stable-OPD, Section 4](https://arxiv.org/html/2604.08527v1#S4)

## Recorded Amarel diagnostics

The November 19 Amarel pilot passed GPU qualification on two A100 40 GB GPUs and
paused at update 8. The same 64 validation questions went from 8 to 12 token-limit
stops and from 56 to 52 correctly formatted answers. Both changes crossed the
version 3 safety limits. The update-8 snapshot is available for frozen inspection.
The last acceptable model is the Notebook 03 starting checkpoint.

The Amarel report passed all 86 inventory checks. The CPU audit replayed both
answer checkers on all 64 paired responses and located original token boundaries
for the six newly capped questions. Inspect those prefixes with frozen models
before changing the recipe. Keep the held-out questions reserved.

### Compare the teacher prompt

The frozen scoring run completed in Slurm job 64053098. At 38 of 48 selected
loop positions, the teacher assigned more probability to the observed next
token than the update-8 student. These cases were selected after they reached
the cap. The measurement describes the local feedback on those prefixes.

The follow-up compares the original prompt with one instruction appended to it.
The teacher scores the same 48 loop positions and six completed-answer endings
in both conditions. The student response IDs and model weights stay fixed.
Slurm job 64070699 completed this comparison on two L40S GPUs. Observed-token
probability fell at 20 loop positions and rose at 28. The teacher's top choice
stayed the same at all six loop starts. The extra instruction gave no consistent
reduction in preference for the repeated continuation on these selected cases.

To reproduce it, run the following command from an allocated GPU shell.

```bash
export HF_HOME="/scratch/$USER/huggingface"
"$HOME/venvs/on-policy-qwen38/bin/python" -u scripts/probe_amarel_teacher_prompt.py \
  results/amarel_repetition_diagnostic_20261120T033417745519Z/report.zip --gpu
```

The command preserves partial rows and exports a checksummed report in
`results/amarel_teacher_prompt_probe_*`. Omit `--gpu` to check the saved input
IDs and both new context lengths on CPU.

### Score the six Amarel failures

To run the frozen diagnostic, use the project directory inside an allocated Amarel shell:

```bash
export HF_HOME="/scratch/$USER/huggingface"
"$HOME/venvs/on-policy-qwen38/bin/python" -u scripts/diagnose_repetition.py \
  --study amarel-temperature --gpu
```

The command finds the saved Amarel report and both student checkpoints on the
shared project filesystem. It verifies checkpoint bytes, loads one frozen
teacher and one frozen student at a time, and scores the saved answers at
temperature 1.0. All six newly capped answers have a repetition onset. Four use
repeated lines, and two use manually reviewed anchors for a repeated clause or
a repeated calculation with changing numbers. Every boundary uses the original
response IDs.

For a CPU preview, omit `--gpu`. Use `--sources` when the pinned tokenizer files
are available in offline folders. The GPU run writes a checksummed report under
`results/amarel_repetition_diagnostic_*`. In `measurements.csv`, filter
`trajectory_source` to `temperature1_step8` and compare the two checkpoint rows
for the same `example_id` and `response_prefix_length`. The observed-token
probabilities show how much each model favors the next token in the loop. The
top-token and stopping probabilities show what each model favors instead.

### Frozen repetition evidence and diagnostic reruns

The November 17 Qwen3.8 pilots paused after repetition increased. The frozen
diagnostic subsequently completed on the existing Colab A100, producing 696 rows.
Review the archived notebook for the full measurements and setup.

In the archived notebook, `MODE = "diagnose"` scores six saved validation questions,
their 18 recorded response trajectories, and three student checkpoints with
frozen weights. Teacher temperatures 0.1 and 1.0 are compared on identical prefixes.

Sync the updated helpers, notebook, and configs to the GPU server. On the original
Colab A100 80GB runtime, the default diagnostic paths reuse the existing run and
checkpoint folders. On another server, set `DIAGNOSTIC_REPORT` and the three
`DIAGNOSTIC_CHECKPOINTS` paths to the verified transferred artifacts.

```bash
python scripts/diagnose_repetition.py
python scripts/diagnose_repetition.py --gpu
```

The first command verifies report integrity, replays answer checkers, checks
checkpoint inventory identities, and selects the questions on CPU. The second
verifies checkpoint-file hashes, loads one frozen teacher and one frozen student
at a time, and saves measurements. Run it inside an allocated GPU runtime.
Both commands accept explicit report and checkpoint paths through `--help`.

Partial JSON rows are written after each student/trajectory pair. A completed
diagnostic publishes a checksummed JSON/CSV report and a ZIP under its own
`results/repetition_diagnostic_*` directory. Rerunning creates a separate directory.

Review the next-token choices and loss pressure at the repeated-line boundaries
before choosing a revised training recipe. New training uses version 3 safety
checks on validation completion and formatting as well as accuracy, reference NLL,
and sampled training caps. Historical reports retain their version 2 policy.

## Reproduce the training experiments

### Dedicated temperature-1.0 training pilot

The [archived Notebook 04](notebooks/assets/historical_notebooks/04_qwen38_pilot_history.ipynb)
preserves the `temperature_pilot` instructions. For a fresh reproduction,
select that stage and training mode in the archived notebook. The recipe uses
teacher temperature 1.0, learning rate
1e-6, seed 42, eight responses per update, a 32-update pilot limit, and the original
128-update scheduler horizon. The verified 03 checkpoint supplies the starting weights.

Leave `RESUME_RUN_DIRECTORY = None` for a fresh run. Its directory starts with
`gkd_temperature1_`. After a walltime interruption, set that variable to the
printed folder and keep the same stage. Qualification, version 3 validation
guards, recovery snapshots, and incremental evaluation remain active.

The stage runs one learning rate and returns a checksummed report for review.
`pilot_passed_review` means its engineering gates passed. `review_required` means
the saved pause or final measurements need attention. Full continuation requires
a separately reviewed recipe. The stage uses the existing validation questions.
The held-out test remains reserved for the later fixed full study.

### Before requesting GPUs

- Sync the final `dev` checkout, including helpers, configs, requirements, assets,
  and notebooks. Keep existing results, archives, and caches.
- Run the portable CPU check in the matching environment. Review `VALIDATION.md`
  and the independent Cloud result for the exact candidate revision.
- Use the `on-policy-qwen38` environment. Python 3.11 and the pinned Transformers
  version match the intended Amarel path.

### Qualify the allocated kernel

Run inside the allocated node, preserving SLURM's visible GPU mapping. Check the
hostname, visible devices, GPU names, and memory. Use one Jupyter kernel for this
experiment so a second teacher does not occupy its memory budget.

Run 05 in `inspect`, then `gpu_check`. Its qualification records real scoring,
synthetic worst-shape probes, one disposable update, reload verification, timing,
and per-device memory. The disposable weights are discarded. Keep the report.

### Build the supervised start

Reuse the completed 03 checkpoint and its report to reproduce the pilots. To
rebuild that starting point, open 03 and select `MODEL_PROFILE = "qwen38"` and
`MODE = "train"`.
Leave `RESUME_RUN_DIRECTORY = None` for a new experiment. Save the printed folder.
The shared loop checkpoints every eight updates. If interrupted, put that same
folder into `RESUME_RUN_DIRECTORY` and rerun from the top with the same software.

Inspect validation results and actual responses. Preserve the new checkpoint and
its report together. The historical checkpoint remains separate.

### Run the controlled pilots

Open the archived 04 with the same profile. Leave `SFT_RUN_DIRECTORY = None` to discover a
matching completed 03 run under `results/`, or set a specific run path.
Select `MODE = "train"` and `RUN_STAGE = "pilot"`. It runs learning rates `1e-6` and
`5e-6` sequentially from that same checkpoint, with a shared frozen teacher.

The 32-update pilots retain the full 128-update scheduler horizon. Selection uses
strict validation accuracy, then NLL, then the lower rate among qualifying pilots.
Safety pauses protect quality and stopping behavior. If both fail, preserve the
negative result and finish the predeclared validation study.

### Continue and evaluate

For a qualified pilot, set `RUN_STAGE = "full"` and `RESUME_RUN_DIRECTORY` to its
parent run folder. The winning optimizer continues. The reference-prefix KD control
starts from the same SFT weights. Held-out evaluation begins after both full arms
complete. A quality-paused run can finish evaluation without restarting its optimizer.
The saved selection is checked against the measured pilot records and locked when
full continuation starts. Keep `RUN_STAGE = "full"` when reopening that experiment.

Keep raw responses, histories, selection, runtime metadata, and checkpoints. The
small report supports review and contains no weights. Measured PNG/SVG figures are
created from actual histories. Final metrics include paired question-level intervals.
Each run captures its source before training. Reports and ZIPs publish only after
their inventories are complete; interrupted packaging can reuse the verified folder.

A six-hour allocation can end before all stages finish. The runner reserves ten
minutes, saves an optimizer boundary, and resumes unfinished validation by question.
A matching software environment and CUDA device count are required for optimizer
recovery. Abrupt loss can discard work after the last published checkpoint.
