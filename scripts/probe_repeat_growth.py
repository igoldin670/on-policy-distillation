"""Measure repeated-line and ending probabilities at identical saved prefixes."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_decoding import CHECKPOINTS, prepare, repetition_metrics  # noqa: E402
from src.opd import release_cuda_memory  # noqa: E402
from src.opd_experiment import SlurmBudget  # noqa: E402
from src.pipeline import new_directory, record_runtime  # noqa: E402
from src.profiles import load_profile_student, load_profile_tokenizer  # noqa: E402
from src.repetition_diagnostics import default_repetition_paths  # noqa: E402
from src.sft import precision_context  # noqa: E402
from src.utils import artifact_directory, sha256_file, write_inventory, write_json  # noqa: E402


def find_repeated_block(response, phrase, tokenizer):
    """Find the first four consecutive copies of a line in its original token IDs."""
    for start in range(len(response)):
        for width in range(1, (len(response) - start) // 4 + 1):
            block = response[start : start + width]
            if response[start + width : start + 4 * width] != block * 3:
                continue
            if " ".join(tokenizer.decode(block, skip_special_tokens=True).split()) == phrase:
                return start, block
    return None


def prepare_cases(examples, archived, profile, tokenizer):
    cases, excluded = [], []
    for row in archived:
        if row["example_id"] not in examples:
            continue
        metrics = repetition_metrics(row, profile["eos_token_ids"])
        if not metrics["repeats_phrase_three_times"]:
            continue
        prompt, response = row["prompt_token_ids"], row["response_token_ids"]
        if (
            tokenizer.encode(row["prompt"], add_special_tokens=False) != prompt
            or tokenizer.decode(response, skip_special_tokens=True) != row["response_text"]
        ):
            raise ValueError("Saved prompt or response tokens changed.")
        phrase = metrics["repeated_phrase"]
        match = find_repeated_block(response, phrase, tokenizer)
        if match is None:
            excluded.append({"example_id": row["example_id"], "phrase": phrase})
            continue
        start, block = match
        before = tokenizer.decode(response[:start], skip_special_tokens=True)
        if phrase in before or set(block) & set(profile["eos_token_ids"]):
            raise ValueError("The token block must begin at the first copy and contain no EOS.")
        cases.append(
            {
                "example_id": row["example_id"],
                "phrase": phrase,
                "prompt_token_ids": prompt,
                "response_before_loop_ids": response[:start],
                "repeat_token_ids": block,
            }
        )
    if len(cases) + len(excluded) != 10:
        raise ValueError("Expected the ten archived update-12 repetition cases.")
    return cases, excluded


def score_case(model, case, eos_ids, device, dtype):
    import torch

    prefix = case["prompt_token_ids"] + case["response_before_loop_ids"]
    block = case["repeat_token_ids"]
    width = len(block)
    complete_ids = torch.tensor([prefix + block * 4], device=device)
    with torch.inference_mode(), precision_context(device, dtype):
        logits = model(input_ids=complete_ids, use_cache=False).logits
    # The logit at the last token of copy k predicts the first token of copy k+1.
    first = len(prefix) + width - 1
    shifted = logits[0, first : first + 3 * width].float()
    if shifted.shape[0] != 3 * width or not torch.isfinite(shifted).all():
        raise ValueError("Expected finite logits aligned to all three continuation blocks.")
    log_probs = torch.log_softmax(shifted, dim=-1)
    targets = complete_ids[0, first + 1 : first + 1 + 3 * width]
    if targets.tolist() != block * 3:
        raise ValueError("Causal targets must be the original repeated block.")
    observed = log_probs.gather(-1, targets[:, None]).reshape(3, width)
    stop = log_probs[::width, eos_ids].logsumexp(dim=-1)
    return [
        {
            "example_id": case["example_id"],
            "copies_in_prefix": copies,
            "prefix_token_count": len(prefix) + copies * width,
            "repeat_token_count": width,
            "first_repeat_token_probability": math.exp(float(tokens[0])),
            "line_log_probability": float(tokens.sum()),
            "mean_repeat_token_log_probability": float(tokens.mean()),
            "stop_probability": math.exp(float(stop[copies - 1])),
            "stop_log_probability": float(stop[copies - 1]),
        }
        for copies, tokens in enumerate(observed, start=1)
    ]


def summarize(rows):
    by_case = {(r["checkpoint"], r["example_id"], r["copies_in_prefix"]): r for r in rows}
    case_ids = sorted({r["example_id"] for r in rows})
    metrics = ("mean_repeat_token_log_probability", "stop_log_probability")
    return {
        metric: {
            str(copies): {
                name: statistics.median(by_case[name, key, copies][metric] for key in case_ids)
                for name in CHECKPOINTS
            }
            | {
                "median_paired_update12_minus_start": statistics.median(
                    by_case["mixed_step12", key, copies][metric]
                    - by_case["sft03", key, copies][metric]
                    for key in case_ids
                )
            }
            for copies in (1, 2, 3)
        }
        for metric in metrics
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sft-checkpoint", type=Path)
    parser.add_argument("--step12-checkpoint", type=Path)
    parser.add_argument(
        "--tokenizer", type=Path, help="Use pinned local tokenizer in CPU inspection."
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    report, paths = default_repetition_paths(ROOT, study="amarel-mixed")
    paths = {
        "sft03": args.sft_checkpoint or paths["sft03"],
        "mixed_step12": args.step12_checkpoint or paths["mixed_step12"],
    }
    prepared, groups, _, _, archived = prepare(args.report or report, paths)
    profile = prepared["profile"]
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    else:
        tokenizer = load_profile_tokenizer(profile)
    cases, excluded = prepare_cases(
        groups["nov28_newly_capped"], archived["mixed_step12"], profile, tokenizer
    )
    print(f"{len(cases)} exact token-loop cases; {len(excluded)} excluded.", flush=True)
    if not args.gpu:
        return

    import torch

    if args.tokenizer:
        raise ValueError("GPU scoring uses the pinned model-profile tokenizer.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use an allocated BF16 CUDA GPU.")
    if not all(path.exists() for path in paths.values()):
        raise FileNotFoundError("Both original student checkpoints are required.")
    directory = args.output or new_directory(ROOT, "repeat_growth")
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    record_runtime(directory, device)
    write_json(
        directory / "design.json",
        {
            "source_report_inventory_sha256": prepared["source_report_inventory_sha256"],
            "script_sha256": sha256_file(Path(__file__)),
            "checkpoint_inventories": {k: prepared["checkpoint_inventories"][k] for k in paths},
            "eos_token_ids": profile["eos_token_ids"],
            "cases": cases,
            "excluded_without_four_exact_copies": excluded,
        },
    )
    budget = SlurmBudget.from_environment()
    rows = []
    for name in CHECKPOINTS:
        budget.require_time()
        checkpoint = artifact_directory(paths[name], ROOT / ".cache/decoding_checkpoints")
        student = load_profile_student(profile, device, checkpoint).requires_grad_(False).eval()
        try:
            for case in cases:
                budget.require_time()
                rows.extend(
                    dict(row, checkpoint=name)
                    for row in score_case(
                        student, case, profile["eos_token_ids"], device, torch.bfloat16
                    )
                )
                write_json(directory / "measurements.json", rows)
        finally:
            del student
            release_cuda_memory()
    if len(rows) != len(cases) * len(CHECKPOINTS) * 3:
        raise ValueError("Missing checkpoint or copy-count measurements.")
    summary = summarize(rows)
    write_json(directory / "summary.json", summary)
    write_inventory(directory)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
