"""Evaluate the frozen Qwen3.8 teacher on Notebook 04's fixed validation questions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import rescore_response_rows  # noqa: E402
from src.logprobs import teacher_prompt_token_ids  # noqa: E402
from src.opd_experiment import SlurmBudget, evaluate_incrementally  # noqa: E402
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


def prepare_validation(report, tokenizer):
    splits = json.loads((report / "data_splits.json").read_text())
    baseline = json.loads((report / "starting_sft_validation.json").read_text())
    annotations, scores = rescore_response_rows(baseline["rows"])
    if annotations != baseline["annotations"] or scores != baseline["scores"]:
        raise ValueError("Recorded student scores did not reproduce.")
    example_keys = ("example_id", "source_index", "question", "prompt", "expected_answer")
    questions = [{key: row[key] for key in example_keys} for row in splits["validation"]]
    expected = [{key: row[key] for key in example_keys} for row in baseline["rows"]]
    if len(questions) != 64 or len({row["example_id"] for row in questions}) != 64:
        raise ValueError("The benchmark requires 64 distinct validation questions.")
    if questions != expected:
        raise ValueError("Expected the same 64 validation questions as the saved student run.")
    for question in questions:
        ids = teacher_prompt_token_ids(tokenizer, question["prompt"])
        rendered = tokenizer.decode(ids, skip_special_tokens=False)
        # The shared generator takes text, so verify it feeds the identical teacher IDs.
        if tokenizer.encode(rendered, add_special_tokens=False) != ids:
            raise ValueError(f"Teacher prompt did not round trip for {question['example_id']}.")
        question["prompt"] = rendered
    return questions, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Verified Notebook 04 report folder or ZIP.")
    parser.add_argument(
        "--sources", type=Path, help="Pinned local metadata/tokenizers for inspection."
    )
    parser.add_argument("--gpu", action="store_true", help="Run inference with the frozen teacher.")
    parser.add_argument(
        "--output", type=Path, help="Output directory, reused to resume a partial run."
    )
    args = parser.parse_args()

    report = artifact_directory(
        args.report, ROOT / ".cache/teacher_benchmark", max_bytes=64 * 2**20
    )
    verify_inventory(report)
    experiment = json.loads((report / "experiment.json").read_text())
    profile = load_upgrade_profile(ROOT)
    if (
        experiment["model_profile"] != profile
        or experiment["configuration"]["teacher_context"] != "qwen3_5_nonthinking_v1"
    ):
        raise ValueError(
            "Choose a Notebook 04 report using the pinned non-thinking Qwen3.8 teacher."
        )
    tokenizers, configs, _ = inspect_upgrade(profile, sources=args.sources)
    tokenizer = tokenizers["teacher"]
    questions, baseline = prepare_validation(report, tokenizer)
    policy = dict(experiment["protocol"]["generation_config"])
    if (
        policy["do_sample"]
        or policy["num_beams"] != 1
        or policy["eos_token_id"] != profile["eos_token_ids"]
    ):
        raise ValueError("Expected the saved greedy evaluation policy and pinned ending IDs.")
    # Each prompt is unpadded. Use the teacher's actual pad ID for generation bookkeeping.
    policy["pad_token_id"] = tokenizer.pad_token_id
    print(f"Verified {len(questions)} teacher prompts and the saved student scores.", flush=True)
    if not args.gpu:
        return

    import torch
    from transformers import GenerationConfig
    from transformers import __version__ as transformers_version

    budget = SlurmBudget.from_environment()
    budget.require_time()
    directory = args.output or new_directory(ROOT, "teacher_benchmark")
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "source_inventory_sha256": sha256_file(report / "SHA256SUMS.json"),
        "script_sha256": sha256_file(Path(__file__)),
        "model_profile": profile,
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
        "torch": torch.__version__,
        "transformers": transformers_version,
        "teacher_dtype": "bfloat16",
    }
    print(f"Benchmark directory: {directory.resolve()}", flush=True)
    _, teacher = load_upgrade_models(profile, configs, load_student=False)
    teacher.generation_config = GenerationConfig.from_dict(policy)
    evaluation = evaluate_incrementally(
        teacher,
        tokenizer,
        questions,
        policy,
        teacher.get_input_embeddings().weight.device,
        torch.bfloat16,
        path=directory / "teacher_validation.json",
        identity=identity,
        budget=budget,
    )
    paired = list(zip(baseline["annotations"], evaluation["annotations"], strict=True))
    summary = {
        "questions": len(paired),
        "starting_student": baseline["scores"],
        "teacher": evaluation["scores"],
        "only_teacher_strict_correct": sum(
            b["strict_correct"] and not a["strict_correct"] for a, b in paired
        ),
        "only_student_strict_correct": sum(
            a["strict_correct"] and not b["strict_correct"] for a, b in paired
        ),
    }
    final = directory / "report"
    final.mkdir(exist_ok=True)
    write_json(final / "teacher_validation.json", evaluation)
    write_json(final / "student_validation.json", baseline)
    write_json(final / "summary.json", summary)
    write_json(final / "provenance.json", {**identity, "generation_config": policy})
    write_inventory(final)
    print(json.dumps(summary, indent=2))
    print(f"Saved teacher benchmark: {verified_zip(final, directory / 'report.zip')}", flush=True)


if __name__ == "__main__":
    main()
