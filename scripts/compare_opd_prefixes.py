"""Compare forward-KL training on fixed solutions and fresh student responses."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_teacher import prepare_validation  # noqa: E402
from src.evaluation import rescore_response_rows  # noqa: E402
from src.opd_experiment import _validate_rows  # noqa: E402
from src.pipeline import (  # noqa: E402
    matched_prefix_recipe,
    new_directory,
    prepare_cold_start,
    prepare_distillation,
    run_matched_prefix_comparison,
)
from src.utils import artifact_directory, sha256_file, verify_inventory  # noqa: E402


def verify_benchmark(state, reference, report):
    """Match the frozen teacher's validation answers to this exact experiment."""
    tokenizer = state["tokenizers"]["teacher"]
    questions, student = prepare_validation(reference, tokenizer)
    expected_ids = [row["example_id"] for row in state["splits"]["validation"]]
    if [row["example_id"] for row in questions] != expected_ids:
        raise ValueError("The benchmark and the training study require the same validation set.")
    provenance = json.loads((report / "provenance.json").read_text())
    if (
        provenance["model_profile"] != state["profile"]
        or provenance["source_inventory_sha256"] != sha256_file(reference / "SHA256SUMS.json")
        or provenance["teacher_dtype"] != "bfloat16"
    ):
        raise ValueError(
            "The benchmark must use the pinned teacher and the exact reference report."
        )
    expected_policy = {
        **state["protocol"]["generation_config"],
        "pad_token_id": tokenizer.pad_token_id,
    }
    if provenance["generation_config"] != expected_policy:
        raise ValueError("The teacher benchmark generation policy differs.")
    if student != json.loads((report / "student_validation.json").read_text()):
        raise ValueError("The benchmark includes a different starting student evaluation.")
    teacher = json.loads((report / "teacher_validation.json").read_text())
    if len(teacher["rows"]) != len(questions):
        raise ValueError("The benchmark must finish all 64 answers before training.")
    _validate_rows(teacher["rows"], questions, tokenizer, expected_policy)
    annotations, scores = rescore_response_rows(teacher["rows"])
    if annotations != teacher["annotations"] or scores != teacher["scores"]:
        raise ValueError("Frozen teacher benchmark scores did not reproduce.")

    baseline = student["scores"]
    if not (
        scores["strict"]["number_correct"] > baseline["strict"]["number_correct"]
        and scores["prose"]["number_correct"] > baseline["prose"]["number_correct"]
        and scores["prose"]["number_token_limit_stops"]
        <= baseline["prose"]["number_token_limit_stops"]
    ):
        raise ValueError(
            "Review the teacher benchmark before training. It missed the quality gate."
        )
    experiment = json.loads((reference / "experiment.json").read_text())
    return {
        "teacher_scores": scores,
        "starting_student_scores": baseline,
        "starting_checkpoint_hashes": experiment["starting_checkpoint_hashes"],
        "inventory_sha256": sha256_file(report / "SHA256SUMS.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="Notebook 04 report used by benchmark_teacher."
    )
    parser.add_argument("benchmark", type=Path, help="Completed teacher benchmark ZIP or folder.")
    parser.add_argument(
        "--gpu", action="store_true", help="Train both arms in the CUDA allocation."
    )
    parser.add_argument(
        "--sft-run", type=Path, help="Verified Notebook 03 run that supplies the start."
    )
    parser.add_argument("--output", type=Path, help="Use the same directory when resuming.")
    args = parser.parse_args()
    cache = ROOT / ".cache/matched_prefix_inputs"
    reference = artifact_directory(args.reference, cache, max_bytes=64 * 2**20)
    report = artifact_directory(args.benchmark, cache, max_bytes=64 * 2**20)
    verify_inventory(reference)
    verify_inventory(report)
    state = prepare_distillation(prepare_cold_start(ROOT))
    benchmark = verify_benchmark(state, reference, report)
    recipe = matched_prefix_recipe(state["profile"])
    print(
        f"Teacher benchmark verified. Each arm uses {recipe.train_examples} questions "
        f"over {recipe.optimizer_steps} updates.",
        flush=True,
    )
    if args.gpu:
        directory = args.output or new_directory(ROOT, "matched_prefix_kd")
        print(f"Matched comparison directory: {directory.resolve()}", flush=True)
        summary = run_matched_prefix_comparison(
            state,
            benchmark,
            sft_run_directory=args.sft_run,
            run_directory=directory,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
