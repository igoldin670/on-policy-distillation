# Release validation

## README figures

With the local archives in place, `python scripts/record_readme_evidence.py` verifies the source files against their SHA-256 inventories, re-scores saved answers with the strict checker, joins questions by ID and exports [outcomes, short excerpts, decoding results and token probabilities](notebooks/assets/04_on_policy_distillation/recorded_readme.json) with the archive or inventory hashes.

## Matched supervised controls · December 2, 2026

Amarel job `64646845` completed eight optimizer updates in 10 minutes and
16 seconds on an A100 PCIe 40 GB GPU. It reused the fixed-prefix arm's
Notebook 03 checkpoint, exact worked-answer tokens, per-response weighting,
and learning rates through update 8. It replaced forward KL with
cross-entropy on the worked tokens, including each real ending token.
The archived starting validation responses matched token for token.

| Same 64 validation questions | Strict matches | Correct format | Token-limit stops | Newly capped | Reference NLL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Notebook 03 starting student | 17 | 56 | 8 | 0 | 0.7755 |
| Fixed-prefix teacher KL at update 8 | 15 | 48 | 16 | 11 | 0.7777 |
| Worked-answer cross-entropy at update 8 | 19 | 57 | 7 | 1 | 0.7664 |
| 75% cross-entropy + 25% teacher KL at update 8 | 19 | 56 | 8 | 4 | 0.7667 |
| Cross-entropy on filtered teacher and GSM8K solutions at update 8 | 15 | 55 | 8 | 5 | 0.7677 |

Amarel job `64647453` completed the loss blend on two A100 PCIe 40 GB GPUs
in 12 minutes and 16 seconds. Strict accuracy tied the cross-entropy
control. One fewer response had the required format, and one more
response reached the token limit. Both candidates introduced newly capped
questions, so Notebook 03 remains the accepted checkpoint.

Amarel job `64658711` changed the source of the cross-entropy targets.
The frozen teacher finished and passed the strict checker on 16 training
questions within 256 tokens. The remaining 48 used their original GSM8K
solutions. The matched run completed eight updates. Four answers that
the GSM8K-only control got right failed the strict checker in this arm.
The teacher-solution arm gained zero strict matches against that control.
Notebook 03 remains the accepted checkpoint and the held-out test stays
reserved.

The local control report passed all 72 file checksums and reproduced its
validation scores. The archive SHA-256 is
`a5651473f519f747eee2b198d457abf63deceff1c8f38a5f25ffecaf41ee7312`.
The blend report passed all 75 file checksums and reproduced its validation
scores. Its archive SHA-256 is
`a4f878ec6f3c77bb04e027dabd5e053f3ddf7ebf9ac0c9c93cfd3756027a70eb`.
The teacher-solution report passed all 74 file checksums and local metric
replay. Its archive SHA-256 is
`8b247810cd7ac56435f7730b51557d7c8b17578d2972dacbe4969b46538f5648`.

## Matched prefix comparison · December 1 to 2, 2026

Amarel job `64641154` completed in 33 minutes and 55 seconds on two A100
40 GB GPUs. Each arm started from the same Notebook 03 weights and was
scheduled for the same 128 questions over 16 updates, with two warmup
steps. The teacher, forward KL, ending-token grouping, and validation
policy were shared. The fixed arm used worked solutions for prefixes.
The on-policy arm generated responses with its current student.

| Same 64 validation questions | Updates | Strict matches | Correct format | Prose matches | Capped | Newly capped |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Notebook 03 starting student | 0 | 17 | 56 | 17 | 8 | 0 |
| Fixed worked solutions | 8 | 15 | 48 | 14 | 16 | 11 |
| Student-generated answers | 7 | 17 | 45 | 16 | 19 | 12 |

The fixed arm paused after validation showed worse formatting and completion.
The on-policy arm reached the rollout guard at update 7, with 11 of the last
32 sampled responses hitting their 256-token limit. Its saved greedy evaluation
also showed worse formatting and completion. Eight previously finishing
questions reached the 512-token validation limit in both arms. Each arm had
eight newly capped answers containing an exact repeated line.

The audits reproduced the validation scores and checked all 120 training
trajectories across the two archives. The runs shared their starting
checkpoint, configuration, and question order. Each score in the table is
measured at that arm's safety stop. The two arms stopped at different update
counts, so a matched final ranking remains open. The experiment shows that a
stopping regression can occur with fixed worked answers. Both arms retained
the supervised checkpoint, and the held-out test stayed reserved.

| Local report | SHA-256 |
| :--- | :--- |
| `report_matched_20261202T045502524935Z.zip` | `be8811b8318a5c7b67655341b159ed46703bd09c9ebe1aded6d11f978c0141b2` |
| `report_matched_20261202T050948058725Z.zip` | `4b04e2c49f011113ead75edf6d384e1ac07faa66b54ef98f83db778cf2b83224` |

## Amarel teacher benchmark repeat · December 1, 2026

Slurm job `64639884` completed the 64-question benchmark in 43 minutes
and 50 seconds on two A100 40 GB GPUs. The pinned Qwen3.8 teacher was frozen
and used the non-thinking distillation prompt. All 64 generated token
sequences matched the archived Colab 80 GB run exactly.

| Same 64 validation questions | Strict matches | Correct format | Prose numeric matches | Capped |
| :--- | ---: | ---: | ---: | ---: |
| Notebook 03 supervised student | 17 | 56 | 17 | 8 |
| Qwen3.8-27B teacher on Amarel | 55 | 58 | 45 | 6 |

The teacher answered all 17 questions the student got right and 38 additional
questions under the strict checker. The result verifies a teacher advantage
on these questions and qualifies the matched prefix comparison. The archive
passed all four file checksums and local metric replay. Its SHA-256 is
`13171bc9728927a4fa70ab103926f55cd3805beb0942ba508a6da835a91c088a`.

## Research checkpoint · December 1, 2026

The offline suite passed 194 tests, lint and format checks, and notebook
schema, equation, asset, and HTML checks. Clean kernels replayed 02 and
inspected 03, 04, and 05. Local replay verified the saved response metrics,
all six December training logs, the recorded prompt IDs, and source archive
inventories. [Compact checkpoint evidence](notebooks/assets/04_on_policy_distillation/recorded_december_checkpoint.json)

The archived November 17 Colab report contains a frozen Qwen3.8 teacher
evaluation. On the same 64 questions, the teacher produced 55 strict matches,
58 correctly formatted answers, 45 exploratory prose numeric matches, and
6 caps. The supervised student produced 17 strict matches, 56 correctly
formatted answers, 17 prose matches, and 8 caps. The two checkers use separate
extraction rules, so their counts can differ. Local replay reproduced each
count and matched all 64 archived teacher prompt token sequences to the new
benchmark. The Amarel repeat was pending when this checkpoint was published.
[Benchmark script](scripts/benchmark_teacher.py)

## Recovery pilot · December 1, 2026

The first recovery pilot substituted four checked corrections for ordinary worked
solutions on the same training questions. The question and the saved failed
prefix are masked from the supervised targets. The labels start at the
correction and include the true end token.

An offline audit reconstructed all four prefixes from the paired pilot's
checksummed report. Their numeric answers match the pinned GSM8K labels, and
the corrections use 68 to 76 tokens including the end token. The rollout
question order, all 64 validation rows, and both reserved test splits matched
the comparison. The tiny-model test exercised a recovery example through
training, checkpointing, and an exact interrupted resume.

All 194 CPU tests, Ruff, notebook rendering, and clean-kernel inspection passed
before the GPU run. On two Amarel A100 40 GB GPUs, the disposable update passed
and Notebook 04 completed eight updates and both validation passes. The report
inventory verified 82 files. The audit verified all 64 training records and
matched the first four sampled trajectories with the paired pilot.

| Same 64 validation questions | Strict matches | Correct format | Capped | Newly capped | Reference NLL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Notebook 03 starting student | 17 | 56 | 8 | 0 | 0.7755 |
| Four reviewed recovery examples, update 4 | 16 | 55 | 9 | 3 | 0.7741 |
| Four reviewed recovery examples, update 8 | 17 | 55 | 9 | 3 | 0.7725 |
| Eight reviewed recovery examples, update 4 | 17 | 55 | 9 | 3 | 0.7743 |
| Eight reviewed recovery examples, update 8 | 17 | 54 | 10 | 5 | 0.7727 |

Sampled training cap stops fell from 4/32 with paired supervision to 1/32
with recovery examples. The four-example pilot still missed the validation
format and new-cap gates, so Notebook 03 remained the accepted checkpoint.

A frozen check used each of the four exact training mistake prefixes. With
the correct continuation supplied one token at a time, mean correction NLL
fell from 1.378 to 1.293 across the four examples, with a reduction on each.
With greedy continuation from the same prefixes, both checkpoints produced
zero correct strict answers and three token-limit stops. Higher scores on
a guided solution did not translate into finishing that solution unaided.
These are training-context checks. Held-out evaluation stays reserved.

The wider recovery comparison kept the original four examples and added four
reviewed prefixes from other sampled training responses that ended with wrong
answers. The loss weights, starting checkpoint, and evaluation protocol matched
the first recovery run. A checksummed export reproduced all 64 training records,
the opening four sampled responses, and all saved validation scores.
The pilot finished all eight updates with finite losses and 2/32 sampled
training caps. It missed the same two validation gates. Validation responses
included repeated weight doubling, repeated fare arithmetic, and a cycle between
one and seven chapters. The accepted checkpoint stayed at the supervised start.

A read-only A100 probe replayed the five newly capped questions on both
checkpoints. BF16 reproduced every archived token ID. Keeping the same prompts,
weights, greedy decoder, and cap, FP32 changed which answers stopped.

| Five selected validation questions | BF16 caps | FP32 caps |
| :--- | ---: | ---: |
| Notebook 03 starting student | 0 | 2 |
| Eight-example recovery pilot, update 8 | 5 | 3 |

The fixed BF16 comparison shows deterioration after the update. The probe
also shows that two of the same questions could loop before training when
decoded in FP32. This post-hoc subset measures precision sensitivity and does
not estimate performance across the validation set. The raw outputs are in
`precision_probe.json` alongside the wider run report.

| Local report run | SHA-256 of the report ZIP |
| :--- | :--- |
| `gkd_stable_opd_20261201T184123826824Z` | `150385c39af5474a482493cd77ac46b30e487f23475a8a907ae4f0b47005b753` |
| `gkd_stable_opd_20261201T191751873733Z` | `886d11c42b779fc5e71288d9a29c30fca3ba0d48d7ac5325871d151b0b4f1c22` |

## Same-question supervision and repetition · December 1, 2026

On two Amarel A100 40 GB GPUs, the first Stable-OPD pilot and three follow-up
pilots each completed eight updates and validation. The archived reports matched
the starting checkpoint, baseline responses, sampled question order, first four
sampled trajectories, and evaluation settings. The audit replayed the saved
answer checks and verified all 64 training records per pilot.

| Same 64 questions | Strict matches | Correct format | Token-limit stops | Newly capped |
| :--- | ---: | ---: | ---: | ---: |
| Notebook 03 starting student | 17 | 56 | 8 | 0 |
| Different-question supervision, reference weight 1 | 17 | 54 | 10 | 4 |
| Same-question supervision, reference weight 1 | 18 | 56 | 8 | 3 |
| Same-question supervision, reference weight 16 | 17 | 55 | 9 | 3 |
| Same-question supervision, smaller step size | 17 | 55 | 9 | 2 |

The frozen probe scored 80 positions from four saved failure trajectories
against each of three checkpoints. At three of four first divergence positions,
the starting student tied the competing tokens under BF16 prefix scoring.
On the weightlifting question, favoring “per hand” over “in total” led into
repeated doubling. Every follow-up still capped this answer. Three newly
capped responses repeated before printing a final answer after the paired
pilot. The model-selection gate kept the starting checkpoint for all four
pilots. Notebook 04 reproduces the paired trial with weight 1 and learning
rate `1e-6`, which had the best aggregate validation counts. The comparisons
used one training seed.

The checksummed diagnostic and run archives are saved under the local `results/`
directory. The follow-up runs used Amarel's compute-node scratch after the
home quota blocked a new file. All three disposable GPU checks passed. One
follow-up changed the reference weight from 1 to 16. The smaller-step run used
reference weight 1 and changed the learning rate from `1e-6` to `1e-7`. Each
report captures that trial's source and signed recipe.

## Stable-OPD follow-up · November 29, 2026

Notebook 04 now opens in CPU inspection mode and has one training recipe.
Historical runs, recorded outputs, and checkpoint inventories are preserved.

- The CPU tests checked the combined loss and parameter gradients against a
  dense calculation. They checked detached teacher and reference weights and
  genuine EOS supervision on worked solutions.
- A tiny randomly initialized hybrid model resumed after a simulated walltime
  pause during a rollout group. Its weights, optimizer, scheduler, RNG, and
  trajectory records exactly matched an uninterrupted run.
- The stricter guard requested a pause at update 8 when replaying the recorded
  mixed-pilot metrics. The original guard requested a pause at 12. Promotion
  also catches a newly capped question when the total cap count stays the same.
- Pinned data inspection reproduced all 1,024 ordered practice questions,
  the same 64 validation questions, and the reserved 256-question test split.
  All 32 worked solutions scheduled for the pilot retain their real end token.
- The frozen-probe preparation verified the report and aligned 261 positions
  in 16 saved responses. The model-scoring stage requires the archived
  checkpoints on Amarel and a GPU allocation.
- The Python 3.11 QA runs reported 193 tests passing with Transformers 5.3.0
  and 191 tests with two new-architecture skips under Transformers 4.57.6.
  Both passed lint, formatting, schema, HTML, link, equation, and asset checks.
  Clean kernels replayed 02, inspected both 03 profiles, and inspected the
  active 04 and 05 in the new-model environment.

The local checks established loss, recovery, and checkpoint protection before
the Amarel tests on December 1.
[Run guide](FINAL_RUN.md)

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

## Original staged workflow

The original profile-aware SFT and KD paths support notebook execution and CPU tests.
That workflow included a reference-prefix KD control, two fixed learning-rate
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

At the time of the mixed-prefix run, Notebook 04 defaulted to CPU inspection. The saved notebook archive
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
for the comparison and the [run guide](FINAL_RUN.md) for the current follow-up.

### Frozen-checkpoint decoding comparison · December 2, 2026

Amarel job `64659832` generated 144 answers on one A100 40 GB GPU using
the saved starting and update-12 checkpoints. All 36 greedy answers
matched the November 28 response IDs exactly. The prompts, two end
tokens, and 512-token limit were fixed. Nucleus sampling used
`top_p=0.95`, temperature `1.0`, and seeds 42, 123, and 2026. Both
checkpoints remained frozen and the held-out test stayed reserved.

| 14 validation questions newly capped at update 12 | Responses | Same sentence or line at least 3 times | Ended with EOS | Hit limit | Strict numeric matches |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Starting, greedy | 14 | 0 | 14 | 0 | 0 |
| Starting, top-p | 42 | 0 | 42 | 0 | 4 |
| Update 12, greedy | 14 | 10 | 0 | 14 | 0 |
| Update 12, top-p | 42 | 0 | 33 | 9 | 2 |

Every one of the 10 update-12 greedy repetition cases had at least one
sampled answer that finished without triple repetition. The case with
30 copies of one sentence finished on all three seeds. None of its
sampled update-12 answers scored correct. Mean duplicate token four-gram
fraction fell from 84.4% to 18.2% at update 12, versus 14.1% for the
starting checkpoint under top-p. All three update-12 seeds finished
11/14 answers. Only seed 123 produced strict matches, with 2/14.

On the six questions from the earlier Colab teacher probe, update-12
completion rose from 3/6 with greedy decoding to 13/18 with top-p.
Strict matches were 3/6 and 1/18, respectively. The two question sets
overlap on two prompts. This diagnostic starts from each question and
measures decoder sensitivity on selected cases. The question of whether
teacher feedback caused the loops remains open.

The local run folder `results/nov28_decoding_amarel_64659832/run` stores
the policies, per-seed summaries, response text and tokens, and 21 verified
checksums. See [the decoding script](scripts/compare_decoding.py).

### Repeat probabilities at identical prefixes · December 3, 2026

Amarel job `64686440` scored the two frozen students on the original
November 28 tokens. Six of the ten greedy repetition cases contained four
consecutive copies of one identical token block. The probe scored the next
complete block after one, two, and three copies. Four cases lacked that
exact pattern and are recorded as exclusions. Both models saw identical
prompts, prefixes, and target tokens.

| Copies in the prefix | Starting median repeat log probability per token | Update-12 median | Median paired change |
| :--- | ---: | ---: | ---: |
| One | -0.1681 | -0.1421 | +0.0149 |
| Two | -0.0868 | -0.0733 | +0.0063 |
| Three | -0.0510 | -0.0464 | +0.0004 |

From one to three copies, repeat probability rose on all six questions
for both checkpoints. The rise was larger at update 12 on one of six, and
the median paired change in that rise was -0.0073 nats per token. Both end
tokens together had less than 1% probability at every scored boundary.
After three copies, update 12 gave stopping more probability on all six
questions. These selected trajectories show self-reinforcement in both
models. The reason the updated student enters more loops during greedy
generation remains open.

The local run folder `results/repeat_growth_amarel_64686440/run` holds the
36 paired measurements, verified inputs, and five checksums. See [the
prefix-scoring script](scripts/probe_repeat_growth.py).
