# Reproduce the Stable-OPD recovery pilot on Amarel

This guide reproduces the completed eight-update Stable-OPD pilot in
[Notebook 04](notebooks/04_on_policy_distillation.ipynb). It starts from the
verified Qwen3.8-profile supervised run in
[Notebook 03](notebooks/03_sft_cold_start.ipynb). Prior student checkpoints
serve as evidence for the repetition probe. Notebook 03 remains the accepted
checkpoint. See the [published findings](docs/on_policy_distillation_research_findings.pdf)
and [CPU and GPU diagnostic commands](scripts/README.md) for the follow-up work.

## 1. Check the allocation and the starting artifacts

1. Open the project on the allocated node using the `on-policy-qwen38`
   environment. Confirm PyTorch sees the two assigned GPUs. Keep Jupyter on
   the allocation and use one training kernel.
1. Set `HF_HOME="/scratch/$USER/huggingface"` to reuse the Amarel model cache.
   Check your user quota before training. The pilot saves model weights and
   optimizer state at each boundary. If home is full, stage a project copy
   on scratch from inside the allocated node. The login node can see a
   different scratch mount. Retrieve reports and any needed snapshots before
   releasing the allocation.
1. Reuse the verified 03 run. The notebook resolves its model profile and
   checks the report and weights. Set `SFT_RUN_DIRECTORY` explicitly if several
   matching runs exist. The recorded Amarel start is
   `results/sft_cold_start_qwen38_20261117T162140352022Z`.
1. Check that [Notebook 05](notebooks/05_qwen38_restart.ipynb) has a qualification
   record for the current GPU class and software. Run its `gpu_check` if the
   fingerprint differs.

[Environment and VS Code connection guide](notebooks/assets/05_qwen38_restart/RUN.md)

## 2. Review the recovery examples

Eight training questions have a reviewed recovery continuation. Each uses a
prefix from a real sampled attempt in the paired pilot. The notebook checks the
token IDs, the correct final answer, and that each example belongs to a question
scheduled for training. The examples replace only their worked answers.
[Reviewed examples](configs/stable_opd_recovery.yaml)

### Reproduce the earlier frozen diagnostic

From the Amarel project directory inside the GPU allocation:

```bash
export HF_HOME="/scratch/$USER/huggingface"
"$HOME/venvs/on-policy-qwen38/bin/python" -u scripts/diagnose_repetition.py \
  --study amarel-mixed --gpu
```

Omit `--gpu` to check saved response IDs, point selection, and offsets with
pinned tokenizers. GPU mode verifies checkpoint file hashes and compares the
teacher, starting student, and update-8 and update-12 students at temperature
1.0. Every model sees the same preceding response IDs, with the teacher's own
question prefix and its corresponding causal offset. All weights stay frozen.

The diagnostic scores 16 saved response trajectories. It examines the first
differing tokens from the starting answer and the first verifiable repeated
line where present. Some responses repeat an operation with changing wording or
numbers, so a missing exact repeat boundary stays marked as missing. Compare
`example_id`, `trajectory_source`, and `response_prefix_length` together.
The same question can appear at both updates. The run saves partial rows and
publishes a checksummed JSON/CSV archive under
`results/amarel_mixed_repetition_diagnostic_*`.

## 3. Check the new loss and run the eight-update pilot

1. Run 04 in `inspect` mode to check the pinned inputs and recipe.
1. Set `MODE = "train"` and leave `RESUME_RUN_DIRECTORY = None`. Run from the top.
   The helper loads the frozen teacher and reference, then tests the combined
   loss in one disposable long-shape update. It checks finite loss and gradients,
   near-zero reference KL at the start, and at least 2 GiB of headroom per GPU.
1. The pilot reloads fresh starting weights, then trains for at most eight
   updates. Each group uses a current student response and a supervised
   response for each of four questions. The reviewed recovery examples use
   the failed prefix as context and apply loss to the correction.
   Validation runs on the same 64 questions at updates 4 and 8.
   The report tracks teacher KL, reference KL, and worked-solution cross-entropy
   separately.

This test compares eight recovery examples with the earlier four-example
and paired pilots, using the same sampled prompts, loss weights, and
validation gates. The
paired full-vocabulary teacher KL and frozen-start penalty follow the
project's Stable-OPD adaptation.
[GKD, Section 3.1](https://arxiv.org/html/2306.13649v3#S3.SS1) ·
[Stable-OPD, Section 4](https://arxiv.org/html/2604.08527v1#S4)

## 4. Read the result and recover if interrupted

| Result | Meaning |
| :--- | :--- |
| `pilot_passed_review` | Eight updates completed. Strict matches and format met the starting counts, no newly capped answers appeared, and reference loss was within 10% of the starting value |
| `review_required` | Read the guard reasons and saved responses. The most recent accepted checkpoint remains protected |
| `walltime_paused` | Use the printed run folder in `RESUME_RUN_DIRECTORY` and rerun from the top with the same source and environment |
| `stage_failure.json` | Read the error and last saved boundary before retrying |

Slurm's ten-minute reserve lets the runner save a recoverable boundary. An
abrupt stop can lose work after the last published snapshot. Recovery reuses
completed validation answers. A quality-paused run can finish its validation
without performing another optimizer update. The held-out test remains reserved.

Checkpoint and report paths appear in the run directory. Keep the stage report
ZIP for review and the `resume/on_policy/step_*` folders for restoring weights
and optimizer state. Progress is written to `progress.jsonl` while the cell runs.

## Earlier experiments

The November 28 mixed-prefix pilot paused after 12 updates. Validation cap
stops went from 8 to 21 and formatted responses from 56 to 43. Its earlier
update-4 total hid two newly capped questions. Those measurements informed
the new guard and checkpoint gates.

The December 1 follow-ups tested same-question supervision, stronger reference
regularization, and smaller optimizer steps. Each completed eight updates and
still produced newly capped answers. The recovery tests used the same-question
recipe with reference weight 1 and learning rate `1e-6` as their comparison.
Both finished and missed the validation gate. The accepted model remains the
Notebook 03 supervised student. [Measured results](VALIDATION.md)

[Recorded mixed-pilot counts](notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json) ·
[Archived pilot notebooks](notebooks/assets/historical_notebooks/README.md) ·
[Instructions and source for the previous experiment](https://github.com/igoldin670/on-policy-distillation/blob/b38c112959e75f9bcfbf5b7e015a577680dff593/FINAL_RUN.md)
