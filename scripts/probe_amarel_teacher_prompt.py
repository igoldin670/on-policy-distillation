"""Compare two frozen teacher prompts on the recorded Amarel validation prefixes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logprobs import teacher_prompt_token_ids  # noqa: E402
from src.opd_experiment import SlurmBudget  # noqa: E402
from src.pipeline import new_directory  # noqa: E402
from src.qwen38.model_upgrade import (  # noqa: E402
    inspect_upgrade,
    load_upgrade_models,
    load_upgrade_profile,
)
from src.utils import (  # noqa: E402
    artifact_directory,
    sha256_file,
    verified_zip,
    verify_inventory,
    write_inventory,
    write_json,
)

INSTRUCTION = "Give one solution. Finish immediately after the final answer line."


def paired_prefixes(report, tokenizer):
    """Reuse the six exact loop windows and six completed SFT answer endings."""
    cases = json.loads((report / "selection.json").read_text())
    measurements = json.loads((report / "measurements.json").read_text())["rows"]
    trajectories = []
    for case in cases:
        for source, response in case["responses"].items():
            positions = []
            for row in measurements:
                if (
                    row["example_id"] != case["example_id"]
                    or row["trajectory_source"] != source
                    or row["checkpoint"] != "temperature1_step8"
                ):
                    continue
                labels = row["boundaries"]
                if source == "sft03":
                    keep = "after_first_final_answer_line" in labels
                else:
                    keep = any(
                        label.startswith(
                            (
                                "before_first_repeated_line",
                                "before_reviewed_repetition",
                                "repeated_line_token_",
                                "reviewed_repetition_token_",
                            )
                        )
                        for label in labels
                    )
                if keep:
                    position = row["response_prefix_length"]
                    original = response["response_token_ids"]
                    if (
                        not 0 <= position < len(original)
                        or original[position] != row["observed_next_token_id"]
                    ):
                        raise ValueError("A probe position differs from the original response IDs.")
                    positions.append(position)
            expected = 1 if source == "sft03" else 8
            if len(set(positions)) != len(positions) or len(positions) != expected:
                raise ValueError(f"Expected {expected} paired positions for {case['example_id']}.")
            prompt = response["prompt"]
            prefixes = {
                "original": teacher_prompt_token_ids(tokenizer, prompt),
                "one_solution": teacher_prompt_token_ids(tokenizer, prompt + "\n\n" + INSTRUCTION),
            }
            original = response["response_token_ids"][: max(positions) + 1]
            if any(len(prefix) + len(original) > 1024 for prefix in prefixes.values()):
                raise ValueError("A teacher prompt exceeds the diagnostic sequence budget.")
            trajectories.append((case["example_id"], source, original, positions, prefixes))
    if len(trajectories) != 12:
        raise ValueError("Expected two saved responses from each of the six reviewed questions.")
    return trajectories


def score_teacher(teacher, prefix, response, positions, eos_ids):
    import torch

    # [1, sequence, vocab] -> one next-token distribution per saved prefix.
    ids = torch.tensor([prefix + response], device=teacher.get_input_embeddings().weight.device)
    indices = [len(prefix) + position - 1 for position in positions]
    with torch.inference_mode():
        logits = teacher(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        scores = logits[0, indices].float().log_softmax(-1)
        del logits
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Teacher prompt probe produced non-finite scores.")
    return [
        {
            "prefix_length": position,
            "predicting_position": index,
            "observed_token_id": response[position],
            "observed_probability": probabilities[response[position]].exp().item(),
            "stop_probability": probabilities[eos_ids].logsumexp(0).exp().item(),
            "top_token_id": probabilities.argmax().item(),
        }
        for position, index, probabilities in zip(positions, indices, scores, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="Verified frozen diagnostic report folder or ZIP."
    )
    parser.add_argument("--sources", type=Path, help="Pinned local tokenizer/config files.")
    parser.add_argument(
        "--gpu", action="store_true", help="Load and score with the frozen teacher."
    )
    args = parser.parse_args()
    report = artifact_directory(
        args.report, ROOT / ".cache/repetition_reports", max_bytes=64 * 2**20
    )
    verify_inventory(report)
    provenance = json.loads((report / "provenance.json").read_text())
    profile = load_upgrade_profile(ROOT)
    if provenance["study"] != "amarel-temperature" or provenance["model_profile"] != profile:
        raise ValueError(
            "Choose the Amarel temperature-1.0 frozen diagnostic for the pinned models."
        )
    tokenizers, configs, _ = inspect_upgrade(profile, sources=args.sources)
    trajectories = paired_prefixes(report, tokenizers["teacher"])
    count = sum(len(trajectory[3]) for trajectory in trajectories)
    print(f"Verified {count} positions across {len(trajectories)} saved responses.", flush=True)
    if not args.gpu:
        return

    import torch

    budget = SlurmBudget.from_environment()
    budget.require_time()
    directory = new_directory(ROOT, "amarel_teacher_prompt_probe")
    print(f"Probe directory: {directory}", flush=True)
    _, teacher = load_upgrade_models(profile, configs, load_student=False)
    responses = []
    for example_id, source, response, positions, prefixes in trajectories:
        budget.require_time()
        rows = {
            name: score_teacher(teacher, prefix, response, positions, profile["eos_token_ids"])
            for name, prefix in prefixes.items()
        }
        responses.append({"example_id": example_id, "trajectory_source": source, "scores": rows})
        write_json(directory / "measurements.partial.json", responses)
    final = directory / "report"
    final.mkdir()
    write_json(final / "measurements.json", responses)
    write_json(
        final / "provenance.json",
        {
            "instruction": INSTRUCTION,
            "model_profile": profile,
            "source_report_inventory_sha256": sha256_file(report / "SHA256SUMS.json"),
            "script_sha256": sha256_file(Path(__file__)),
            "positions_per_context": count,
            "teacher_temperature": 1.0,
            "gpu_names": [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ],
        },
    )
    write_inventory(final)
    print(f"Completed frozen prompt probe: {verified_zip(final, directory / 'report.zip')}")


if __name__ == "__main__":
    main()
