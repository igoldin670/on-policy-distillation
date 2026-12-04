# On-Policy Distillation

Can a small language model improve by learning from a frozen teacher's feedback
on **its own answers**? This project recreates generalized on-policy knowledge
distillation on GSM8K with PyTorch, Hugging Face, and Qwen.

[Research report (PDF)](docs/on_policy_distillation_research_findings.pdf) ·
[Distillation notebook](notebooks/04_on_policy_distillation.ipynb) ·
[Experiment evidence](VALIDATION.md)

## What we found

Supervised fine-tuning raised strict matches from **9/64 to 17/64**. The
November 28 distillation pilot reached **18/64** at update 12, while token-limit
stops rose from **8/64 to 21/64**.

![On the same 64 validation questions, strict matches were 9, 17, and 18 for the original student, supervised student, and update-12 student. Token-limit stops were 0, 8, and 21.](assets/validation_outcomes.png)

The distillation pilots verified the training loop and exposed a stopping
failure. **Notebook 03 remains the accepted checkpoint.** The held-out
distillation test stays reserved. [Run provenance and quality gates](VALIDATION.md)

<details>
<summary>Exact validation counts</summary>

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
question order.

</details>

## How on-policy distillation works

1. **Generate.** The current student, `Qwen/Qwen3.5-0.8B-Base`, writes a response.
2. **Score.** The frozen `Qwen/Qwen3.8-27B` teacher scores possible next tokens
   at the prefixes the student wrote.
3. **Update.** The student learns from those scores and uses its updated weights
   to generate the next batch of answers.

[GKD paper](https://arxiv.org/abs/2306.13649) ·
[Workflow diagram and implementation](notebooks/04_on_policy_distillation.ipynb) ·
[Method-to-code review](PAPER_ALIGNMENT.md)

## What sampling changed

On the 14 questions that newly hit the limit at update 12, greedy decoding
repeated a line three or more times on **10/14** answers. None of the **42**
top-p answers repeated a line that often. Sampling finished **33/42**
and got **2/42** right. Each question got one greedy answer and three sampled
answers, one for each fixed seed. [Decoding evidence](VALIDATION.md#frozen-checkpoint-decoding-comparison--december-2-2026)

![For the update-12 student, greedy and top-p had 10/14 and 0/42 repeated responses, 0/14 and 33/42 completed responses, and 0/14 and 2/42 strict matches.](assets/decoding_outcomes.png)

A separate probe used six saved loops. Both checkpoints found the next copy
more likely as copies accumulated. The increase was larger at update 12 in one
case. Why the updated student entered more greedy loops remains open.
[Matched-prefix probe](VALIDATION.md#repeat-probabilities-at-identical-prefixes--december-3-2026)

[Research report (Word)](docs/on_policy_distillation_research_findings.docx) ·
[Recorded follow-up metrics (JSON)](notebooks/assets/04_on_policy_distillation/recorded_december_follow_up.json)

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

The next study will test whether a correct-answer reward makes teacher feedback
more useful. First, sample several attempts per training question to check
whether the student produces enough correct, complete answers. Then compare
reward-only training with the same reward plus frozen-teacher feedback on the
fixed validation set. [GKD with sequence-level rewards](https://arxiv.org/html/2306.13649v3#S3.SS2)
