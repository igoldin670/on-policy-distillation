# Recorded Qwen3.8 pilot safety replay

These reduced records come from the author-run Colab A100 experiment
`gkd_qwen38_20261117T165605246021Z`. The full report remains in local artifacts.
Its checksum-inventory fingerprint is recorded in `safety_replay.json`.

The starting student answered 17/64 questions correctly, followed the final-answer
format on 56/64, and reached the validation token limit on 8/64.
The lower-rate pilot paused at update 14. The higher-rate pilot paused at update 9.

These files preserve the measurements used by the original version 2 policy.
The version 3 regression replay checks its additional validation completion and
format limits. It requests a pause at update 8 for the higher-rate pilot and at
update 14 for the lower-rate pilot. The replay is a local calculation on saved
metrics. GPU execution of the revised policy remains pending.

## Frozen repetition diagnostic

The shared diagnostic helper was executed on the existing Colab A100 80GB runtime
through the official Colab CLI in a dedicated kernel. All model weights were frozen.
The source bundle fingerprint and report archive checksum are preserved in
`repetition_summary.json`. The complete source-capturing report remains in local
artifacts under `repetition_diagnostic_20261117T223612044599Z`.

Six validation questions contributed 18 recorded response trajectories. Three saved
students scored 116 boundaries at teacher temperatures 0.1 and 1.0, producing
696 rows. `repetition_selection.json` preserves the original response IDs.
`repetition_measurements.json` contains the complete measured table.

Deduplicating repeated prefixes yields 48 positions covering the first eight tokens
of six repeated-line contexts. The teacher's top choice matched the observed token
at 37/48 positions at both temperatures. Relative to the original SFT student, the
local grouped-KL gradient favored increasing the observed logit at 37/48 positions
for temperature 0.1 and 29/48 for temperature 1.0. Mean teacher entropy was 0.023
and 0.525 nats, respectively.

At the three selected correct SFT answer endings, teacher stopping probability was
at least 99.89% at temperature 1.0 and rounded to 100% at temperature 0.1. The
student and teacher used their own ending spellings, handled by the grouped STOP
objective.

These are correlated positions selected from failing responses. The first eight
tokens can be shared by useful and repetitive continuations. The results
show local confidence and loss pressure. A controlled training comparison must
establish any change in free-generation quality. Temperature 1.0 is a candidate
for that follow-up while the existing student, teacher, and low-rate recipe stay
fixed. The original 256-question held-out evaluation remains reserved.

The final boundary mapper also handles a subword token crossing a line break.
A second A100 run reproduced all 696 measured rows exactly on these saved cases.
