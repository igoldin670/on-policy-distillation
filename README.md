<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cover-dark.svg">
  <img src="assets/cover-light.svg" alt="On-policy distillation. A 0.8B student writes an answer. A frozen 27B teacher scores possible next tokens. Only the student learns. At about 10 million parameters per dot, the student is 75 dots and the teacher is 2,690." width="100%">
</picture>

# On-Policy Distillation

**Can a small language model get better at math by learning from a stronger model’s feedback on its own attempts?** I tested this on 64 grade-school word problems from GSM8K. In the November 28 pilot, the student went from 17 right answers to 18, while the number of answers that ran out of room rose from 8 to 21. I tried 15 training recipes from the same starting point. **Each one cut off at least one answer that used to finish**, so none passed my checks.

In distillation, a small model (the student) learns to predict what a larger model (the teacher) would write next. It’s *on-policy* when the student writes its own answers and the teacher scores those.

[Research report (PDF)](docs/on_policy_distillation_research_findings.pdf) · [Word](docs/on_policy_distillation_research_findings.docx) · [Distillation notebook](notebooks/04_on_policy_distillation.ipynb) · [Experiment evidence](VALIDATION.md)

## What I found

I first trained the student on worked solutions. That supervised training took it from 9 to 17 right answers. In the November 28 pilot, I then mixed four student attempts and four worked solutions per update. The teacher scored both.

I used greedy decoding for validation, always taking the most likely next piece of text, or token. A strict match requires the correct number on the last line, marked with `####` exactly once. I cut off an answer if it used all 512 tokens without signaling the end.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/sixty-four-questions-dark.svg">
  <img src="assets/sixty-four-questions-light.svg" alt="Right answers and cutoffs on the same 64 questions. Original 9 and 0, supervised 17 and 8, update 4 18 and 8, update 8 14 and 11, update 12 18 and 21, teacher 55 and 6. All 14 new cutoffs had been wrong. The teacher solved 12 of those 14." width="100%">
</picture>

At update 12, the student kept 16 right answers, gained two and lost one. One answer that used to hit the limit now finished correctly. Fourteen that used to finish now hit the limit. **All 14 had previously ended with the wrong number.** The teacher solved 12 of those 14 questions on its own.

[Question by question](notebooks/assets/04_on_policy_distillation/recorded_readme.json) · [Mixed-pilot counts](notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json) · [Run provenance and quality gates](VALIDATION.md#mixed-prefix-pilot)

### A watermelon stand sold 46 melons

Seventeen customers bought one each. Three bought three each. That leaves 20 melons for customers who bought two each, so the answer is 10 customers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/never-ending-dark.svg">
  <img src="assets/never-ending-light.svg" alt="GSM8K train question 3370. The supervised answer ended with #### 6 after 104 tokens. The correct answer was 10. Update 12 wrote 17 copies of a sentence ending in 5/2*2=5 and hit token 512 during the next copy." width="100%">
</picture>

The supervised student finished with `#### 6`. At update 12, it wrote `The total number of watermelons sold by two customers is 5/2*2=5.` 17 times. The 512-token limit interrupted the next copy at `5/2*2`.

## How on-policy distillation works

A teacher score is a probability. After `flights of stairs, and she` in one saved answer, the supervised student gave `goes` a 25% chance. The teacher gave that same token **0.01%** and put 99.7% on `does`. When the answer continued with `goes`, the teacher gave `up` more than 99.9%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/one-real-step-dark.svg">
  <img src="assets/one-real-step-light.svg" alt="Eight consecutive tokens from GSM8K train question 139. After ‘and she’, the supervised student assigned 25% to ‘goes’. The teacher assigned 0.01% to ‘goes’ and 99.7% to ‘does’. After ‘goes’ the teacher assigned more than 99.9% to ‘up’." width="100%">
</picture>

These are [scores from a separate probe](notebooks/assets/04_on_policy_distillation/recorded_readme.json). A student eight updates into a December pilot wrote the answer. The supervised student and teacher then scored the saved text with their weights fixed.

<details>
<summary>All eight tokens as a table</summary>

| Token written | Supervised student | Teacher | Teacher’s top choice |
| :--- | ---: | ---: | :--- |
| `flights` | 23% | 80% | same |
| `of` | 25% | 39% | same |
| `stairs` | 97% | 99% | same |
| `,` | 19% | 30% | `each` (34%) |
| `and` | 31% | 4% | a space (96%) |
| `she` | 28% | 98% | same |
| `goes` | 25% | 0.01% | `does` (99.7%) |
| `up` | 64% | >99.9% | same |

</details>

Even when the models disagree, the next score uses the token the student actually wrote. A high score for the next word doesn’t establish that the math is right.

1. The current student, `Qwen/Qwen3.5-0.8B-Base`, writes an answer.
2. At each position the frozen `Qwen/Qwen3.8-27B` teacher sees its version of the question and the exact answer so far. It assigns probabilities to all possible next tokens.
3. I update the student to reduce forward KL, a measure of the gap between the two sets of probabilities. It gives more weight to choices the teacher considers likely. I average over tokens within each answer, then over answers. Only the student’s weights change before it tries again.

I used Agarwal et al.’s [GKD method](https://arxiv.org/abs/2306.13649). In the current Notebook 04, I adapted two safeguards from Luo et al.’s [Stable-OPD](https://arxiv.org/html/2604.08527v1#S4). The student also practices worked solutions and pays a penalty for drifting away from a frozen copy of its supervised starting point. Eight training questions include [reviewed corrections](configs/stable_opd_recovery.yaml) after a mistake.

[Workflow diagram and implementation](notebooks/04_on_policy_distillation.ipynb) · [Method-to-code review](PAPER_ALIGNMENT.md)

## What sampling changed

I froze the November 28 update-12 student and tried the 14 newly cut-off questions again. With top-p sampling, I drew each token from the most likely choices that together covered at least 95% of the probability. I used three fixed seeds per question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/sampling-breaks-the-loop-dark.svg">
  <img src="assets/sampling-breaks-the-loop-light.svg" alt="On 14 selected questions, 10 greedy answers repeated a sentence or line at least three times. All 14 were cut off and none were right. Of 42 top-p answers, none repeated that often, 33 finished, 9 were cut off and 2 were right." width="100%">
</picture>

With greedy decoding, 10 of 14 answers repeated the same sentence or line of four or more words at least three times. None finished. With sampling, none of 42 answers repeated that often. **33 finished and only two were right.** Seeds 42, 123 and 2026 each finished 11 of 14, and both right answers came from seed 123. I chose these questions because greedy decoding failed on them, so this comparison can’t estimate the benefit of sampling across GSM8K.

I also tested six saved loops by giving both students identical text with one, two or three copies of a line. In all six cases, both students gave the next copy a higher probability when more copies came before it. The increase from one to three copies was larger at update 12 in just one case. I still don’t know why the updated student entered more loops.

[Decoding evidence](VALIDATION.md#frozen-checkpoint-decoding-comparison--december-2-2026) · [Matched-prefix probe](VALIDATION.md#repeat-probabilities-at-identical-prefixes--december-3-2026) · [Recorded follow-up metrics (JSON)](notebooks/assets/04_on_policy_distillation/recorded_december_follow_up.json)

## Fifteen recipes from the same start

I kept the supervised student from Notebook 03. A new student could replace it only by passing all my [promotion checks](src/training_safety.py) on the same number of questions. Every answer that finished before has to keep finishing. Strict accuracy and formatting must hold up, and the loss on worked validation answers can rise by at most 10%. All 15 recipes failed the check on finishing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/every-recipe-dark.svg">
  <img src="assets/every-recipe-light.svg" alt="Strict matches versus cutoffs on 64 questions. The supervised start had 17 matches and 8 cutoffs, the teacher 55 and 6. Among 15 recipes, GSM8K only reached 19 and 7, the 75/25 blend 19 and 8. Each recipe cut off at least one answer that used to finish, so none passed." width="100%">
</picture>

The best totals came from continuing to train on GSM8K worked answers alone. The student got 19 right with seven cutoffs, yet **one question that used to finish now hit the limit**. Giving teacher feedback 25% of the training loss also got 19 right, with eight cutoffs, four of them new.

These are small pilots with one training seed and the same 64 validation questions. Some runs stopped early for safety, so the points compare different numbers of updates. The held-out distillation test stays reserved. An [earlier comparison](notebooks/assets/04_on_policy_distillation/recorded_eos_comparison/README.md) of two ways to train the stop signal began from a different checkpoint and also failed its checks.

<details>
<summary>Exact validation counts for the starting models, teacher and all 15 recipes</summary>

| Same 64 validation questions | Strict numeric matches | Correct format | Hit the token limit | Newly cut off |
| :--- | ---: | ---: | ---: | ---: |
| Original Qwen3.5 student | 9 | 50 | 0 | n/a |
| Notebook 03 supervised student | 17 | 56 | 8 | n/a |
| Frozen Qwen3.8 teacher | 55 | 58 | 6 | n/a |
| Colab learning rate `1e-6`, update 14 | 18 | 43 | 21 | 14 |
| Colab learning rate `5e-6`, update 9 | 10 | 22 | 42 | 34 |
| Teacher temperature 1, update 8 | 15 | 52 | 12 | 6 |
| November 28 mixed-prefix pilot, update 12 | 18 | 43 | 21 | 14 |
| Unpaired worked solutions, update 8 | 17 | 54 | 10 | 4 |
| Paired worked solutions, update 8 | 18 | 56 | 8 | 3 |
| Stronger reference penalty, update 8 | 17 | 55 | 9 | 3 |
| Smaller learning rate, update 8 | 17 | 55 | 9 | 2 |
| Four reviewed corrections, update 8 | 17 | 55 | 9 | 3 |
| Eight reviewed corrections, update 8 | 17 | 54 | 10 | 5 |
| Teacher scores fixed worked answers, update 8 | 15 | 48 | 16 | 11 |
| Teacher scores student answers, update 7 | 17 | 45 | 19 | 12 |
| GSM8K-only control, update 8 | 19 | 57 | 7 | 1 |
| 75% worked-answer cross-entropy + 25% teacher KL, update 8 | 19 | 56 | 8 | 4 |
| Filtered teacher solutions + GSM8K fallbacks, update 8 | 15 | 55 | 8 | 5 |

The teacher benchmark reproduced all 64 Colab responses on Amarel. The last three comparisons used the same starting checkpoint and question order. Cross-entropy trains the student to predict the exact worked-answer tokens. The filtered run used 16 teacher solutions that passed the checker and 48 original GSM8K solutions.

[December checkpoint record](notebooks/assets/04_on_policy_distillation/recorded_december_checkpoint.json) · [Matched prefix comparison](VALIDATION.md#matched-prefix-comparison--december-1-to-2-2026) · [Matched supervised controls](VALIDATION.md#matched-supervised-controls--december-2-2026)

</details>

## Notebook roadmap

1. [Distillation mechanics](notebooks/01_reverse_kl_demo.ipynb) follows one
   response through token alignment, reverse KL, gradients, and an A100 update.
2. [Baseline evaluation](notebooks/02_baseline_evaluation.ipynb) separates
   numeric matching, answer format, and completion with recorded outputs and CPU replay.
3. [Supervised cold start](notebooks/03_sft_cold_start.ipynb) trains on worked
   solutions and saves the accepted checkpoint from a completed Colab A100 run.
4. [Guarded on-policy distillation](notebooks/04_on_policy_distillation.ipynb)
   shows the teacher feedback loop, recovery examples, and pilot results.
5. [Model qualification](notebooks/05_qwen38_restart.ipynb) checks tokenizer
   identity, GPU memory, causal scoring, and checkpoint reload on Colab and Amarel.

## Reproduce the checks

Redraw all six figures from the recorded data with Python 3.11 and fontTools. This needs no model weights. The figures use [IBM Plex](https://github.com/IBM/plex/tree/ba3013d72a8419a22c758cc51c44e04ac7ea565b) under the [SIL Open Font License](assets/fonts/OFL-IBM-Plex.txt).

```bash
uv run -q --with fonttools --no-project python scripts/render_project_assets.py --readme-only
```

To check the training code and notebooks as well, set up the QA environment.

```bash
uv venv --python 3.11 .venv-qa
uv pip install --python .venv-qa/bin/python torch==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-qa/bin/python \
  -r requirements-qwen38.txt -r requirements-qa.txt
.venv-qa/bin/python scripts/check_cpu.py
```

The CPU suite checks the notebooks in isolated kernels and uses a tiny synthetic
model to test training, checkpointing, and recovery. To regenerate the README
artwork, run `.venv-qa/bin/python scripts/render_project_assets.py --readme-only`.

For GPU runs, qualify the allocation in Notebook 05 and use the matching
Notebook 03 checkpoint. Notebook 04 opens in inspection mode. Full run reports
and model weights live in separate local storage.
[Amarel run guide](FINAL_RUN.md) · [Diagnostic commands](scripts/README.md) ·
[Earlier Qwen3 experiments](notebooks/assets/historical_notebooks/README.md)

## Next experiment

Next I’ll test whether a correct-answer reward makes teacher feedback
more useful. First I’ll sample several attempts per training question to check
whether the student produces enough correct, complete answers. Then I’ll compare
reward-only training with the same reward plus frozen-teacher feedback on the
fixed validation set. [GKD with sequence-level rewards](https://arxiv.org/html/2306.13649v3#S3.SS2)
