# Method-to-code review

## Generalized Knowledge Distillation

Agarwal et al. use the current student's policy to sample its responses. At
each position, the teacher scores all possible next tokens given the response
prefix already produced. The sampled IDs are fixed during differentiation.
The paper averages token divergences within each response and then across
responses. It also studies reference-prefix distillation, mixed data sources,
and several divergence choices. The published GSM8K setup uses greedy evaluation
and teacher temperature 0.1. [GKD Algorithm 1, Equations 2–4, and Appendix A.4](https://arxiv.org/html/2306.13649v3)

| Method | Where to find it |
| :--- | :--- |
| Supervised starting point | Notebook 03 trains with response-only cross-entropy on GSM8K worked solutions |
| Current-policy sampling | [`sample_trajectory`](src/generation.py) generates under no-grad before the optimizer step |
| Shared response tokens | [`trajectory_tensors`](src/opd.py) appends the original response IDs to each model's question prompt |
| Causal one-token shift | [`response_prediction_logits`](src/logprobs.py) begins at each model's prompt length minus one |
| Frozen teacher feedback | [`forward_kl_loss`](src/opd_loss.py) compares full output distributions in FP32 with frozen teacher scores |
| Equal weight per response | [`backward_stable_group`](src/opd.py) averages the scored positions in each response, then gives each response equal weight |

The recreation uses decoder-only Qwen models, AdamW, smaller datasets, and one
training seed. The teacher sees a non-thinking chat prompt. The student sees
the same question format it learned in 03. The models share response IDs.
Teacher KL groups two acceptable ending IDs into one stop event after
temperature scaling. Notebook 01 also illustrates reverse KL on the historical
model pair.

## Stable-OPD follow-up

Luo et al. report that repeated continuations can begin to dominate
student-generated rollouts. Their stabilization method combines complete
reference solutions with teacher feedback on sampled responses and a
divergence penalty from a frozen starting policy. [Stable-OPD, Sections 3–4](https://arxiv.org/html/2604.08527v1#S4)

The active Notebook 04 applies both safeguards in our full-head forward-KL
setup. Four sampled responses get teacher KL plus
KL(current student ∥ frozen starting student). The worked solutions for those
same four questions get cross-entropy against the exact reference tokens,
including the ending token. The training report records the question pairs.
The frozen reference has the same Notebook 03 weights that initialized the
student. The reference KL has weight 1.0 and uses the original output IDs.
Teacher temperature is 1.0, as in the immediately preceding mixed-prefix run.

The recovery experiment uses the supervised half for a focused change on
eight training questions. The input includes a real mistake and the supervised
target teaches the reviewed correction through the end token. This adapts the
idea of training on mistake-correction pairs. [Learning From Mistakes Makes LLM Better Reasoner](https://arxiv.org/abs/2310.20689)

The teacher term uses GKD's forward-KL feedback. The supervised half and
reference term adapt Stable-OPD's safeguards from a sampled reverse-KL
setting. The first eight-update pilot used worked solutions from different
questions. One follow-up changed only the question pairing. Two more trials
changed the reference weight and learning rate independently from the paired
recipe. The earlier
teacher-scored reference-prefix study stays available with its
[recorded source and run instructions](https://github.com/igoldin670/on-policy-distillation/blob/b38c112959e75f9bcfbf5b7e015a577680dff593/FINAL_RUN.md).

The active pilot can pause when stopping, formatting, or numerical health
degrades. Promotion checks new caps question by question and compares format,
strict accuracy, and loss with the same starting student. The held-out test
remains reserved until a recipe passes validation review.
