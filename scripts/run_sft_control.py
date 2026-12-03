"""Compare worked-answer CE, teacher-solution CE, and a teacher KL blend at update 8."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import opd, sft  # noqa: E402
from src.evaluation import rescore_response_rows  # noqa: E402
from src.logprobs import teacher_prompt_token_ids  # noqa: E402
from src.opd_experiment import SlurmBudget, evaluate_incrementally  # noqa: E402
from src.opd_runner import run_training_arm  # noqa: E402
from src.pipeline import (  # noqa: E402
    _load_teacher,
    _runtime,
    _specification,
    evaluate_model,
    make_context,
    new_directory,
    record_runtime,
    resolve_profile_cold_start,
)
from src.profiles import load_profile, load_profile_student, load_profile_tokenizer  # noqa: E402
from src.qwen38.model_upgrade import inspect_upgrade  # noqa: E402
from src.training_safety import (  # noqa: E402
    ValidationSafetyConfig,
    newly_capped_questions,
    starting_quality_gates,
)
from src.utils import artifact_directory, sha256_file, verify_inventory, write_json  # noqa: E402

WORKED_CE_WEIGHT = 0.75


def replay_validation(report, name):
    evaluation = json.loads((report / f"{name}.json").read_text())
    annotations, scores = rescore_response_rows(evaluation["rows"])
    if evaluation["scores"] != scores or evaluation["annotations"] != annotations:
        raise ValueError(f"Validation counts did not replay for {name}.")
    return evaluation


def read_comparison(report):
    verify_inventory(report)
    experiment = json.loads((report / "experiment.json").read_text())
    stage = json.loads((report / "manifest.json").read_text())
    if (
        experiment["kind"] != "matched_prefix_kd"
        or experiment["objective"]["prefix_source"] != "worked_solution"
        or stage["signature"] != experiment["signature"]
        or stage["status"] != "quality_paused"
        or stage["completed_steps"] != 8
    ):
        raise ValueError("Use the completed fixed-answer report from the matched comparison.")
    recipe = experiment["configuration"]
    config = opd.OPDConfig(**{**recipe, "eos_token_ids": tuple(recipe["eos_token_ids"])})
    splits = json.loads((report / "data_splits.json").read_text())
    if config.optimizer_steps != 16 or len(splits["train"]) != config.train_examples:
        raise ValueError("The control needs the original 16-update schedule and training split.")
    opd.validate_trajectory_log(
        report / "training_trajectories.jsonl",
        splits["train"],
        8,
        config.accumulation_steps,
        student_responses_per_update=0,
    )
    for example in splits["train"][: 8 * config.accumulation_steps]:
        ids, labels, start = example["input_ids"], example["labels"], example["prompt_length"]
        if (
            start < 1
            or labels != [-100] * start + ids[start:]
            or labels[-1] not in config.eos_token_ids
        ):
            raise ValueError("Expected a response-only label mask with a real end token.")
    baseline = replay_validation(report, "starting_sft_validation")
    validation_ids = [example["example_id"] for example in splits["validation"]]
    if len(set(validation_ids)) != 64 or validation_ids != [
        row["example_id"] for row in baseline["rows"]
    ]:
        raise ValueError("The archived comparison must use the fixed 64 validation questions.")
    replay_validation(report, "supervised_kd_boundary_0008_validation")
    return experiment, stage, config, splits, baseline


def read_ce_control(report, experiment, fixed_kd, splits, baseline):
    verify_inventory(report)
    control = json.loads((report / "experiment.json").read_text())
    manifest = json.loads((report / "manifest.json").read_text())
    keys = ("configuration", "starting_checkpoint_hashes", "protocol", "model_profile")
    if (
        control["kind"] != "matched_sft_control"
        or control["objective"]["name"] != "response_mean_cross_entropy"
        or control["objective"]["comparison_signature"] != experiment["signature"]
        or manifest["signature"] != control["signature"]
        or manifest["status"] != "pilot_complete"
        or manifest["completed_steps"] != 8
        or any(control[key] != experiment[key] for key in keys)
        or json.loads((report / "data_splits.json").read_text()) != splits
        or replay_validation(report, "starting_sft_validation")["rows"] != baseline["rows"]
        or [row["learning_rate"] for row in manifest["history"]]
        != [row["learning_rate"] for row in fixed_kd["history"]]
    ):
        raise ValueError("Use the finished CE control matched to this fixed-prefix KD report.")
    return replay_validation(report, "sft_control_boundary_0008_validation")


def prepare_teacher_questions(splits, config, tokenizer):
    """Render the original training questions with the verified teacher chat template."""
    training = splits["train"][: 8 * config.accumulation_steps]
    training_text = {sft.normalize_question(row["question"]) for row in training}
    reserved_text = {
        sft.normalize_question(row["question"])
        for split in ("validation", "primary_test", "historical_test")
        for row in splits[split]
    }
    if (
        len(training) != 64
        or len(training_text) != 64
        or len({row["example_id"] for row in training}) != 64
        or training_text & reserved_text
    ):
        raise ValueError("Expected 64 distinct training questions disjoint from evaluation.")
    questions = []
    for example in training:
        prefix = teacher_prompt_token_ids(tokenizer, example["prompt"])
        rendered = tokenizer.decode(prefix, skip_special_tokens=False)
        if (
            prefix != example["teacher_prompt_token_ids"]
            or tokenizer.encode(rendered, add_special_tokens=False) != prefix
        ):
            raise ValueError(f"Teacher prompt changed for {example['example_id']}.")
        question = {
            key: example[key]
            for key in ("example_id", "source_index", "question", "expected_answer")
        }
        questions.append({**question, "prompt": rendered})
    return questions


def select_teacher_solutions(training, evaluation, config, vocab_size, special_ids):
    """Use complete, strictly correct teacher answers as response-only CE targets."""
    selected = []
    decisions = []
    for example, row, annotation in zip(
        training, evaluation["rows"], evaluation["annotations"], strict=True
    ):
        if (
            row["example_id"] != example["example_id"]
            or annotation["example_id"] != row["example_id"]
        ):
            raise ValueError("Teacher answers must be in the original training-question order.")
        response = row["response_token_ids"]
        prompt_length = example["prompt_length"]
        reason = "accepted"
        if row["hit_token_limit"] or not row["ended_with_eos"] or not response:
            reason = "incomplete"
        elif not annotation["strict_correct"]:
            reason = "failed_strict_checker"
        elif (
            response[-1] not in config.eos_token_ids
            or any(not 0 <= token < vocab_size or token in special_ids for token in response[:-1])
            or len(response) > config.max_response_length
            or prompt_length + len(response) > config.max_sequence_length
        ):
            reason = "unsupported_tokens_or_length"

        if reason == "accepted":
            # Keep the original student prompt and its EOS convention for this CE comparison.
            target = response[:-1] + example["input_ids"][-1:]
            selected.append(
                {
                    **example,
                    "input_ids": example["input_ids"][:prompt_length] + target,
                    "labels": [-100] * prompt_length + target,
                    "target_text": row["response_text"],
                    "target_length": len(target),
                }
            )
        else:
            selected.append(example)
        decisions.append(
            {
                "example_id": example["example_id"],
                "target_source": "teacher" if reason == "accepted" else "gsm8k",
                "reason": reason,
                "target_length": selected[-1]["target_length"],
            }
        )
    return selected, decisions


def generate_teacher_solutions(
    state, questions, tokenizer, config, directory, objective, dtype, budget
):
    import torch
    from transformers import GenerationConfig
    from transformers import __version__ as transformers_version

    policy = dict(
        state["protocol"]["generation_config"],
        max_new_tokens=config.max_response_length,
        pad_token_id=tokenizer.pad_token_id,
    )
    if policy["eos_token_id"] != list(config.eos_token_ids):
        raise ValueError("Teacher generation must stop on the two pinned EOS aliases.")
    path = directory / "teacher_training_solutions.json"
    identity = {
        **objective,
        "model_profile": state["profile"],
        "torch": torch.__version__,
        "transformers": transformers_version,
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
        "dtype": str(dtype),
    }
    teacher = None
    device = None
    try:
        if not path.exists():
            budget.require_time()
            teacher = _load_teacher(state)
            teacher.generation_config = GenerationConfig.from_dict(policy)
            device = teacher.get_input_embeddings().weight.device
        evaluation = evaluate_incrementally(
            teacher,
            tokenizer,
            questions,
            policy,
            device,
            dtype,
            path=path,
            identity=identity,
            budget=budget,
        )
    finally:
        del teacher
        opd.release_cuda_memory()
    original = state["splits"]["train"]
    selected, decisions = select_teacher_solutions(
        original[: len(questions)],
        evaluation,
        config,
        state["profile"]["tokenizer_vocab_size"],
        set(tokenizer.all_special_ids) | set(config.eos_token_ids),
    )
    counts = dict(Counter(row["target_source"] for row in decisions))
    write_json(
        directory / "teacher_solution_selection.json",
        {"counts": counts, "generation_config": policy, "decisions": decisions},
    )
    if not counts.get("teacher"):
        raise RuntimeError("No teacher answer qualified. The saved generations can be reviewed.")
    return {**state["splits"], "train": selected + original[len(questions) :]}, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="Fixed worked-solution arm's report ZIP or folder."
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Run the control inside a CUDA allocation."
    )
    parser.add_argument(
        "--ce-report", type=Path, help="Finished CE control for a matched teacher comparison."
    )
    parser.add_argument(
        "--teacher-solutions",
        action="store_true",
        help="With --ce-report, train on complete, correct teacher solutions where available.",
    )
    parser.add_argument("--sft-run", type=Path, help="Verified Notebook 03 run.")
    parser.add_argument("--output", type=Path, help="Use the same directory to resume.")
    args = parser.parse_args()
    if args.teacher_solutions and not args.ce_report:
        parser.error("--teacher-solutions requires --ce-report")
    cache = ROOT / ".cache/sft_control"
    report = artifact_directory(args.report, cache, max_bytes=64 * 2**20)
    experiment, fixed_kd, config, splits, archived_baseline = read_comparison(report)
    ce_control = None
    objective = {
        "name": "response_mean_cross_entropy",
        "prefix_source": "worked_solution",
        "comparison_signature": experiment["signature"],
        "comparison_inventory_sha256": sha256_file(report / "SHA256SUMS.json"),
        "script_sha256": sha256_file(Path(__file__)),
    }
    if args.ce_report:
        ce_report = artifact_directory(args.ce_report, cache, max_bytes=64 * 2**20)
        ce_control = read_ce_control(ce_report, experiment, fixed_kd, splits, archived_baseline)
        objective["ce_control_inventory_sha256"] = sha256_file(ce_report / "SHA256SUMS.json")
    blend = ce_control is not None and not args.teacher_solutions
    if blend:
        objective.update(
            name="worked_solution_ce_teacher_kl",
            worked_ce_weight=WORKED_CE_WEIGHT,
            teacher_kl_weight=1 - WORKED_CE_WEIGHT,
        )
    if args.teacher_solutions:
        profile = load_profile(ROOT)
        if profile != experiment["model_profile"]:
            raise ValueError("The model profile differs from the archived comparison.")
        local_sources = os.environ.get("OPD_QWEN38_LOCAL_SOURCES")
        tokenizers, configs, _ = inspect_upgrade(
            profile, sources=Path(local_sources) if local_sources else None
        )
        teacher_tokenizer = tokenizers["teacher"]
        questions = prepare_teacher_questions(splits, config, teacher_tokenizer)
        objective["prefix_source"] = "verified_teacher_solution_with_gsm8k_fallback"
    print(
        "Verified 64 fixed training prefixes and 64 validation questions for the control.",
        flush=True,
    )
    if not args.gpu:
        return

    import torch

    device, dtype = _runtime()
    expected_gpus = 2 if ce_control else 1
    if (
        torch.cuda.device_count() != expected_gpus
        or any(
            torch.cuda.get_device_name(index) != "NVIDIA A100-PCIE-40GB"
            for index in range(expected_gpus)
        )
        or dtype != torch.bfloat16
    ):
        raise RuntimeError(f"The experiment needs {expected_gpus} A100 PCIe 40GB GPUs and BF16.")
    profile = load_profile(ROOT)
    if profile != experiment["model_profile"]:
        raise ValueError("The model profile differs from the archived comparison.")
    _, checkpoint, evidence = resolve_profile_cold_start(ROOT, profile, args.sft_run)
    if evidence["checkpoint_hashes"] != experiment["starting_checkpoint_hashes"]:
        raise ValueError("The Notebook 03 checkpoint differs from the fixed-prefix run.")
    state = {
        "root": ROOT,
        "profile": profile,
        "protocol": experiment["protocol"],
        "tokenizer": load_profile_tokenizer(profile),
        "splits": splits,
    }
    stage = "matched_ce_kl_blend" if blend else "matched_sft_control"
    if args.teacher_solutions:
        stage = "matched_teacher_solutions"
    directory = args.output or new_directory(ROOT, stage)
    directory.mkdir(parents=True, exist_ok=True)
    print(f"{stage} directory: {directory.resolve()}", flush=True)
    safety = ValidationSafetyConfig(**experiment["safety_policy"]) if blend else None
    record_runtime(directory, device)
    budget = SlurmBudget.from_environment()
    budget.require_time()
    selection = None
    if args.teacher_solutions:
        state["model_configs"] = configs
        state["splits"], selection = generate_teacher_solutions(
            state, questions, teacher_tokenizer, config, directory, objective, dtype, budget
        )
        print(f"Training target sources: {selection}", flush=True)
    signature = _specification(
        state,
        directory,
        config,
        evidence["checkpoint_hashes"],
        kind=stage,
        objective=objective,
        safety=safety,
    )
    budget.require_time()
    student = load_profile_student(profile, device, checkpoint)
    try:
        baseline = evaluate_model(
            student,
            state,
            splits["validation"],
            directory,
            "starting_sft_validation",
            signature,
            device,
            dtype,
            budget,
        )
        if baseline["rows"] != archived_baseline["rows"]:
            raise RuntimeError(
                "The starting evaluation changed. Keep its saved responses for review."
            )
        baseline_nll = sft.validation_loss(
            student, splits["validation"], state["tokenizer"].pad_token_id, device, dtype
        )
    finally:
        del student
        opd.release_cuda_memory()
    context = make_context(
        state,
        directory,
        config,
        signature,
        checkpoint,
        baseline,
        baseline_nll,
        device,
        dtype,
        safety=safety,
    )
    arm = "supervised_kd" if blend else "sft_control"
    teacher = None
    try:
        if blend:
            budget.require_time()
            _, state["model_configs"], _ = inspect_upgrade(profile)
            teacher = _load_teacher(state)
            context["require_starting_quality"] = True
            context["backward_opd_group"] = partial(
                opd.backward_opd_group, worked_ce_weight=WORKED_CE_WEIGHT
            )
        result = run_training_arm(
            context, arm, teacher, stop_after_steps=8, recover_pause_validation=True
        )
    finally:
        del teacher
        opd.release_cuda_memory()
    history = result["history"]
    for i, row in enumerate(history):
        if row["learning_rate"] != fixed_kd["history"][i]["learning_rate"]:
            raise RuntimeError("The recorded learning rate differs from the fixed-prefix run.")
        expected_tokens = fixed_kd["history"][i]["response_tokens"]
        if args.teacher_solutions:
            size = config.accumulation_steps
            group = state["splits"]["train"][i * size : (i + 1) * size]
            expected_tokens = sum(example["target_length"] for example in group)
        if row["response_tokens"] != expected_tokens:
            raise RuntimeError("The recorded response-token count differs from the targets.")
    summary = {
        **result,
        "starting_validation": sft.evaluation_summary(baseline, "starting_sft", "validation"),
        "fixed_kd_validation_at_update_8": fixed_kd["final_validation"],
    }
    if selection is not None:
        summary["training_target_sources"] = selection
    if result.get("validation_status") == "completed" and result["completed_steps"] == 8:
        final = replay_validation(directory, f"{arm}_boundary_0008_validation")
        record = {
            **history[-1],
            "newly_capped_example_ids": newly_capped_questions(baseline, final),
        }
        summary["newly_capped_example_ids"] = record["newly_capped_example_ids"]
        summary["quality_gates"] = starting_quality_gates(
            summary["starting_validation"], record, baseline_nll
        )
        if ce_control:
            ce_scores, candidate = ce_control["scores"], final["scores"]
            summary["ce_only_validation_at_update_8"] = sft.evaluation_summary(
                ce_control, "sft_control", "validation"
            )
            summary["gates_against_ce_only"] = {
                "higher_strict_accuracy": candidate["strict"]["number_correct"]
                > ce_scores["strict"]["number_correct"],
                "retained_format": candidate["strict"]["number_parsed"]
                >= ce_scores["strict"]["number_parsed"],
                "no_more_caps": candidate["prose"]["number_token_limit_stops"]
                <= ce_scores["prose"]["number_token_limit_stops"],
            }
            if args.teacher_solutions:
                summary["paired_strict_difference_vs_ce"] = opd.paired_accuracy_difference(
                    ce_control, final
                )
    write_json(directory / "control_summary.json", summary)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_name = f"report_{result['status']}_{result['completed_steps']:04d}_{stamp}"
    print(
        f"Saved {stage}: {opd.export_report(ROOT, directory, summary, report_name=report_name)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
