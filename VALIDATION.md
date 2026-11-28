# Release validation

Reviewed November 17, 2026. The active experiment uses the pinned `qwen38` profile.
Historical GPU measurements remain linked from the notebook evidence directories.

## November 17 Colab execution and artifact preservation

The author completed the new-model GPU qualification, 03 supervised training, and
both 04 learning-rate pilots on a Colab A100 80GB. Saved notebook outputs and
downloaded reports provide this GPU evidence. Local review covered artifact
integrity, saved metrics, and CPU behavior.

- Qualification passed real-model scoring, the disposable update, long-shape
  probes, and checkpoint reload. Its readiness report is preserved locally.
- Supervised training completed 32 optimizer steps. Strict validation matches
  changed from 9/64 to 17/64, with format compliance changing from 50/64 to 56/64.
  Validation token-limit stops increased from 0 to 8.
- The `1e-6` distillation pilot paused after 14 updates. Final strict matches were
  18/64, format compliance was 43/64, and 21 validation responses reached the cap.
- The `5e-6` pilot paused after 9 updates. Final strict matches were 10/64, format
  compliance was 22/64, and 42 validation responses reached the cap.
- The selection remains `review_required`. The full continuation, reference-prefix
  control, and reserved 256-question held-out comparison remain pending.

Local artifact review replayed 384 evaluation responses and checked 184 training
trajectory records from the complete pilot-stage report. All five subsequently
downloaded ZIPs passed their 62 internal SHA-256 checks. The three model checkpoint
inventories match their corresponding experiment reports. Their local provenance
is recorded under `artifacts/qwen38/colab_backups_20261117/`.
Full optimizer-resume snapshots remain on Colab.

The organization pass moved 16 identified project files from Downloads into
model-family and experiment folders under ignored `artifacts/`. Before/after
SHA-256 hashes match for every move. Nonempty ZIP exports passed CRC checks, with
member SHA-256 verification where the original export included an inventory.
A zero-byte historical `checkpoint.zip` is preserved under
`artifacts/incomplete_downloads/`. Its empty-file status is recorded explicitly.

Notebook 04's ad hoc report-export cell now uses the current experiment directory
and skips export during CPU inspection. Import and formatting cleanup preserved
all saved outputs, execution counts, and cell identities in 03, 04, and 05.
The subsequent local QA run passed all 175 regression tests, Ruff linting and
formatting, notebook schema and syntax checks, equation rendering, image integrity,
and HTML export. Clean-kernel CPU inspection of the current Qwen3.8-profile 03 and
04 notebooks also passed. Local Markdown links and all 16 moved-file hashes were
checked again after organization.

## What is implemented

The same profile-aware SFT and KD paths support notebook execution and CPU tests.
The new workflow includes a reference-prefix KD control, two fixed learning-rate
pilots, quality pauses, atomic recovery, deferred held-out testing, and recursive
source provenance. The mathematical correspondence is recorded in
[PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md).

Concrete fixes include the removed Transformers 5 generation argument, an obsolete
mandatory ZIP-upload cell, split mutation during teacher-prefix preparation,
final-update recovery, reference-log truncation, and pilot/full source identity.
Editing mode, run paths, stage selection, or Markdown preserves resume identity.
Changes to training code or resolved scientific inputs create a new identity.

The final review also corrected the new SFT entry point to use a pooled response-token
mean. Unequal-length gradient tests and the shared-runner integration cover that wiring.
SFT reports and ZIPs publish atomically and can recover interrupted packaging. Source
files are captured before training, checked against the signed implementation, and
used for exports even if the live checkout changes. Full continuation rechecks the
complete measured pilot records and locks the qualifying recipe. Editing a selection
file cannot start an untested rate or restart a completed run in pilot mode.

## Local checks

Fresh, separate Python 3.11.16 environments ran both release sequences. The new-model
suite ran **175 tests, all passing**. The legacy suite reported **173 tests,
OK (skipped=2)**, with its two new-architecture classes explicitly skipped. All
**10 new-profile commands** and **7 legacy commands** returned exit code zero.
Both sequences include Ruff formatting, equation rendering, and clean notebook kernels.
Fresh installation exposed missing kernel/widget dependencies and display-math
delimiter compatibility; these were corrected before the successful complete runs.
Notebook 02 replay redirects newly generated artwork to the ignored QA directory;
the versioned notebooks, original figures, and recorded results remain unchanged.

The final portable command records each actual exit code in
`results/cpu_release_qa/qwen38_checks.json`. It also records commit identity and
whether the checkout has unpublished edits. The full source remains unchanged by QA.

- The full suite runs under Transformers 5.3.0 with tiny randomly initialized CPU
  models. It includes the actual SFT → reload → two pilots → full on-policy and
  reference-prefix controls → held-out evaluation → export → reopen sequence.
- The legacy Transformers 4.57.6 suite remains a separate compatibility check.
  New-architecture classes are explicitly skipped in that environment.
- Clean kernels execute 02 replay, both-profile 03/04 inspection, and 05 inspection.
- Static checks cover all five notebook schemas, code syntax, guidance comments,
  equations rendered with KaTeX, relative links, image integrity, and HTML export.
- Regression tests cover exact loss/gradients, causal offsets, response masks,
  genuine EOS targets, teacher freezing, partial groups, RNG isolation, snapshot
  retention, paused recovery, serialization, metric replay, and export integrity.
- Source and notebook outputs from the original 03/04 revisions are preserved in
  [historical notebooks](notebooks/assets/historical_notebooks/README.md). The later
  local missing-upload error has its own untouched snapshot.

The final clean environments use PyTorch 2.10.0+cpu, Python 3.11.16, Transformers
5.3.0 / 4.57.6, and the pinned portable QA requirements. An earlier Python 3.14.7
suite provided additional local coverage. The final notebook inspections used pinned
cached metadata, tokenizers, and GSM8K data, acquired and checked separately online.
All 65 equations and 50 PNG/SVG assets passed static rendering/integrity checks.
Desktop and narrow-screen Chrome previews were inspected; focused 03/04 HTML
previews also typeset the equations with MathJax. These previews are local HTML,
not a claim of live GitHub or Amarel execution. Tiny-model measurements establish
code behavior and supply no pretrained Qwen task-performance evidence.

## Independent Cloud check

Independent Cloud validation has not passed. The first task-creation attempt was
blocked by automatic approval review's account usage limit. A retry after the stated
reset has not returned a task ID or execution evidence. The successful Python 3.11
checks above were run locally and are recorded as local QA. Cloud results must name
the exact tested commit before they can be added as independent evidence.

## GPU qualification scope

Notebook 05 first preserves one real student response and teacher scores. Its
additional synthetic probes exercise response-length-256 backward propagation,
one disposable optimizer update, cached student generation to 1,024 positions,
a teacher forward to 1,056 positions, and checkpoint reload. Temporary updated
weights are discarded. The report records memory, timing, and a fingerprint of
models, software, qualification source, and GPU class.

The `qwen38` KD path requires matching completed qualification evidence. A new
hardware/software combination needs its own qualification. Existing cached data
and old-model reports cannot establish these checks.

The Colab evidence above establishes qualification, completed SFT, and safety
pauses during actual pilot optimization. Runtime over the full question set,
full-arm comparisons, and improved distillation task performance remain pending.
An Amarel hardware/software combination needs its own matching qualification.
The six-hour allocation has a ten-minute reserve, with tested continuation
across allocations. Abrupt loss can discard work after the last complete snapshot.
[Run checklist](FINAL_RUN.md)

## Frozen repetition diagnostic and revised safety policy

New training uses `ValidationSafetyConfig`, version 3. It adds maximum validation
cap-rate growth and format-compliance decline of 0.05 relative to the starting
student. Existing accuracy, NLL, and training-cap checks remain active. The shared
runner assesses these measurements before publishing an acceptable checkpoint.
New pilot selection applies the same baseline-relative checks. The original
version 2 dataclass and its serialization remain available for historical replay.

The reduced, checksummed November 17 records reproduce the original version 2
pauses at updates 14 and 9. Version 3 requests pauses at updates 14 and 8. A tiny
CPU runner test verifies that generated-validation failure pauses before another
update, retains the starting accepted pointer, and recovers completed validation.
The pause summary now labels its final validation with the resulting pause status.

The existing Colab A100 80GB runtime subsequently ran the new frozen diagnostic
through the official CLI in a dedicated kernel. An isolated source bundle had
SHA-256 `edea2d7c96b88438399ecd3edd369058a13e3ae313b5ecbab19f9dc4377ead28`.
The run used PyTorch 2.10.0+cu128, Transformers 5.3.0, and BF16 inference. All three
checkpoint inventories were matched to the recorded experiment and their file
hashes verified before loading. The teacher was loaded once, and each saved
student was loaded sequentially. Model parameters stayed frozen. Detached CPU
logit copies supplied the explanatory KL gradients.

The GPU run completed six questions, 18 recorded response trajectories, 116
boundaries, three student checkpoints, and two teacher temperatures, yielding
696 rows. The downloaded report passed all 35 member checksums. Local review
checked finite scalar measurements, 232 rows per student, and identical teacher
predictions across student checkpoints for each shared prefix. The complete report
and source snapshot are preserved locally under
`artifacts/qwen38/repetition_diagnostic_20261117T223612044599Z/`.

[Recorded selection and measurements](notebooks/assets/04_on_policy_distillation/recorded_qwen38_pilots/README.md)
include a reduced safety replay and full frozen-probe data. These selected,
correlated prefix measurements support a controlled temperature follow-up.
Improved training behavior and final held-out performance remain pending.

The local expanded suite passed 188 tests, including selection, causal boundaries,
Unicode display, temperature views, detached gradients, frozen weights, report
round trips, guard thresholds, accepted-pointer protection, and historical replay.
Both model profiles passed clean-kernel 04 inspection. Schema, syntax, comments,
links, KaTeX equations, all 52 PNG/SVG assets, and HTML export passed. All original
saved 04 outputs and execution counts were preserved. The diagnostic cell's GPU
execution count stays empty because the measured run used the shared CLI helper.

The final mapper handles a BPE token that crosses a line break. Its second A100
run reproduced all 696 diagnostic rows exactly. The scored helper files matched the
implementation used for that diagnostic. The legacy Transformers environment ran 186 tests,
OK with two explicitly skipped new-architecture classes.

## Dedicated temperature-1.0 pilot entry point

The archived Notebook 04 selected `temperature_pilot`, with model execution
controlled by its explicit `MODE`. The recipe fixes teacher temperature
1.0, learning rate 1e-6, seed 42, eight sampled responses per update, a 32-update
pilot boundary, and the original 128-update scheduler horizon. It runs the single
low-rate arm from the verified 03 checkpoint and returns for recipe review.
Version 3 guards apply before accepting checkpoints. The new study uses a separate
run namespace and rejects directories belonging to other study stages.

The existing tiny-model CPU pipeline integration now runs this entry point through
its normal setup, training, validation, and export path. It checks the one-rate
result, recorded temperature, version 3 policy, and reserved held-out evaluation.
Recipe and directory-isolation regressions cover the real default horizon and
protection of existing experiment files. Historical backup packaging is opt-in,
so a new pilot's sequential notebook execution uses its own exported report.

The November 19 Amarel run qualified two A100 40 GB GPUs and completed eight
pretrained Qwen updates. The token-limit and answer-format guards fired at the first
scheduled check. The report archive passed all 86 inventory checks. CPU replay
reproduced both saved answer checker results for the starting and update-8
responses on the same 64 validation questions. The update-8 snapshot is saved on
Amarel. Reload and frozen scoring of that snapshot remain pending. The earlier
frozen GPU diagnostic retains its own source and measurements.

## Mixed-prefix pilot

The active Notebook 04 defaults to CPU inspection. The saved notebook archive
retains the original training code and outputs. The mixed recipe preserves the
temperature-1.0 optimizer settings, uses four sampled responses and four worked
solutions per update, and measures validation every four updates until update 16.

The tiny-model integration interrupted and resumed the mixed pilot across an
optimizer boundary. It checked the two response sources, the sampled-only cap
rate, rejection of a changed source label, and the reserved held-out evaluation.
The recipe and review-gate tests also exercise the exact run settings and the
starting-quality thresholds.

On November 28, 2026, a two-A100 Amarel run reached update 12 and paused on
the validation cap and format guards. The four checkpoints used the same 64
questions. The source report passed 91 checksum checks. See the [recorded
counts](notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json)
for the comparison and the [run guide](FINAL_RUN.md#planned-stable-opd-follow-up)
for the proposed direct supervised loss experiment.
