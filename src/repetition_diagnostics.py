"""Prepare and run frozen-model probes of the recorded Qwen3.8 pilot failures."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from src.evaluation import rescore_response_rows
from src.logprobs import teacher_prompt_token_ids
from src.opd import OPDConfig, release_cuda_memory
from src.opd_diagnostics import probe_boundaries, probe_checkpoint_set
from src.opd_experiment import SlurmBudget, isolated_evaluation_rng
from src.profiles import load_profile, load_profile_student
from src.utils import (
    artifact_directory,
    copy_experiment_source,
    sha256_file,
    verified_zip,
    verify_inventory,
    write_inventory,
    write_json,
)

STUDIES = ("colab", "amarel-temperature", "amarel-mixed")
REVIEWED_REPETITIONS = {
    "gsm8k/train/3065": "He was able to double the number of handles, so he can lift 320*2",
    "gsm8k/train/1653": "so she will read 2 hours in 1 hour",
}


def default_repetition_paths(root, *, study="colab"):
    """Locate this recorded study on its original server or in the local backup folders."""
    root = Path(root)
    if study == "amarel-mixed":
        run = root / "results/gkd_mixed_prefix_qwen38_20261128T152740653031Z"
        report = run / "report_stage_20261128T160013083751Z"
        sft = root / "results/sft_cold_start_qwen38_20261117T162140352022Z/checkpoints/sft_control"
        if not sft.is_dir():
            sft = root / "artifacts/qwen38/colab_backups_20261117/qwen38_03_checkpoint.zip"
        return report if report.is_dir() else report.with_suffix(".zip"), {
            "sft03": sft,
            "mixed_step8": run / "pilot_lr_1e-06/resume/on_policy/step_0008/student",
            "mixed_step12": run / "pilot_lr_1e-06/resume/on_policy/step_0012/student",
        }
    if study == "amarel-temperature":
        run = root / "results/gkd_temperature1_qwen38_20261119T173921393781Z"
        backups = root / "artifacts/qwen38"
        report = run / "report_stage_20261119T183357373777Z"
        if not report.is_dir():
            report = (
                backups
                / "amarel_temperature_pilot_20261119/report_stage_20261119T183357373777Z.zip"
            )
        sft = root / "results/sft_cold_start_qwen38_20261117T162140352022Z/checkpoints/sft_control"
        if not sft.is_dir():
            sft = backups / "colab_backups_20261117/qwen38_03_checkpoint.zip"
        return report, {
            "sft03": sft,
            "temperature1_step8": run / "pilot_lr_1e-06/resume/on_policy/step_0008/student",
        }
    run_name = "gkd_qwen38_20261117T165605246021Z"
    server_run = root / "results" / run_name
    backups = root / "artifacts/qwen38/colab_backups_20261117"
    candidates = {
        "sft03": (
            root / "results/sft_cold_start_qwen38_20261117T162140352022Z/checkpoints/sft_control",
            backups / "qwen38_03_checkpoint.zip",
        ),
        "pilot_1e-6_step14": (
            server_run / "pilot_lr_1e-06/resume/on_policy/step_0014/student",
            backups / "qwen38_04_lr1e-6_step14_student.zip",
        ),
        "pilot_5e-6_step9": (
            server_run / "pilot_lr_5e-06/resume/on_policy/step_0009/student",
            backups / "qwen38_04_lr5e-6_step9_student.zip",
        ),
    }
    return (
        server_run if server_run.is_dir() else root / "artifacts/qwen38" / run_name / "report",
        {
            name: original if original.is_dir() else backup
            for name, (original, backup) in candidates.items()
        },
    )


def _pair_validations(*evaluations):
    """Replay the checkers and share question identities across checkpoints."""
    indexed = []
    for evaluation in evaluations:
        annotations, scores = rescore_response_rows(evaluation["rows"])
        if annotations != evaluation["annotations"] or scores != evaluation["scores"]:
            raise ValueError("Saved diagnostic evaluation metrics do not replay.")
        rows = {row["example_id"]: row for row in evaluation["rows"]}
        if len(rows) != len(evaluation["rows"]):
            raise ValueError("Diagnostic validation contains duplicate question identities.")
        indexed.append(rows)
    starting, *others = indexed
    if any(set(starting) != set(other) for other in others):
        raise ValueError("Diagnostic checkpoints must share the same validation questions.")
    for example_id, row in starting.items():
        for other in (evaluation[example_id] for evaluation in others):
            if any(
                row[key] != other[key]
                for key in ("question", "prompt_token_ids", "expected_answer")
            ):
                raise ValueError(
                    "A diagnostic question, prompt, or reference changed across checkpoints."
                )
    return indexed


def select_repetition_cases(baseline, lower_rate, higher_rate):
    """Choose three correct-to-capped and three other jointly capped validation questions."""
    starting, lower, higher = _pair_validations(baseline, lower_rate, higher_rate)
    correct = {row["example_id"] for row in baseline["annotations"] if row["strict_correct"]}
    ordered = sorted(starting, key=lambda key: (starting[key]["source_index"], key))
    regressed = [key for key in ordered if key in correct and higher[key]["hit_token_limit"]][:3]
    jointly_capped = [
        key
        for key in ordered
        if key not in regressed and lower[key]["hit_token_limit"] and higher[key]["hit_token_limit"]
    ][:3]
    if len(regressed) != 3 or len(jointly_capped) != 3:
        raise ValueError("Need three correct-to-capped and three other jointly capped cases.")
    return [
        {
            "example_id": key,
            "probe_group": group,
            "responses": {
                name: dict(rows[key])
                for name, rows in zip(
                    ("sft03", "pilot_1e-6_step14", "pilot_5e-6_step9"),
                    (starting, lower, higher),
                    strict=True,
                )
            },
        }
        for group, keys in (
            ("correct_to_capped", regressed),
            ("both_pilots_capped", jointly_capped),
        )
        for key in keys
    ]


def select_newly_capped_cases(baseline, updated):
    """Pair all validation answers that reached the cap only after the Amarel updates."""
    starting, step8 = _pair_validations(baseline, updated)
    cases = []
    for key in sorted(starting, key=lambda key: (starting[key]["source_index"], key)):
        if starting[key]["hit_token_limit"] or not step8[key]["hit_token_limit"]:
            continue
        updated_response = dict(step8[key])
        if key in REVIEWED_REPETITIONS:
            updated_response["reviewed_repetition_anchor"] = REVIEWED_REPETITIONS[key]
        cases.append(
            {
                "example_id": key,
                "probe_group": "newly_capped",
                "responses": {
                    "sft03": dict(starting[key]),
                    "temperature1_step8": updated_response,
                },
            }
        )
    return cases


def repetition_boundaries(trajectory, tokenizer):
    """Find line boundaries by decoding cumulative original IDs, without retokenization."""
    points = {
        point["response_prefix_length"]: point for point in probe_boundaries(trajectory, tokenizer)
    }
    response = trajectory["response_token_ids"]
    divergence = trajectory.get("first_divergence_index")
    if divergence is not None:
        for position in range(divergence, min(divergence + 8, len(response))):
            point = points.setdefault(
                position,
                {
                    "response_prefix_length": position,
                    "boundaries": [],
                    "observed_next_token_id": response[position],
                },
            )
            distance = position - divergence
            point["boundaries"].append(
                f"first_divergence_token_{distance}" if distance else "before_first_divergence"
            )
    text = tokenizer.decode(response, skip_special_tokens=True)
    offset = 0
    seen = set()
    character_points = []
    for index, line in enumerate(text.splitlines(keepends=True)):
        normalized = " ".join(line.split())
        if index == 0:
            character_points.append((offset + len(line), "after_first_reasoning_line"))
        if len(normalized.split()) >= 4 and len(normalized) >= 20:
            if normalized in seen:
                character_points.append((offset, "before_first_repeated_line"))
                break
            seen.add(normalized)
        offset += len(line)
    anchor = trajectory.get("reviewed_repetition_anchor")
    if anchor:
        offset = text.find(anchor)
        if offset < 0:
            raise ValueError("The reviewed repetition anchor is missing from the original tokens.")
        character_points.append((offset, "before_reviewed_repetition"))
    for character_offset, label in character_points:
        count = next(
            (
                count
                for count in range(len(response) + 1)
                if tokenizer.decode(response[:count], skip_special_tokens=True).startswith(
                    text[:character_offset]
                )
            ),
            None,
        )
        if count is None:
            raise ValueError("A displayed repetition boundary cannot be aligned to original IDs.")
        # A BPE token can contain both the newline and the next word. Probe
        # before that original token when it overlaps the repeated line's start.
        if (
            label.startswith("before_")
            and tokenizer.decode(response[:count], skip_special_tokens=True)
            != text[:character_offset]
        ):
            count = max(0, count - 1)
        # Several positions reveal more than the common first word of a repeated line.
        counts = (
            range(count, min(count + 8, len(response))) if label.startswith("before_") else (count,)
        )
        continuation_label = (
            "reviewed_repetition_token"
            if label == "before_reviewed_repetition"
            else "repeated_line_token"
        )
        for relative, position in enumerate(counts):
            point = points.setdefault(
                position,
                {
                    "response_prefix_length": position,
                    "boundaries": [],
                    "observed_next_token_id": response[position]
                    if position < len(response)
                    else None,
                },
            )
            point["boundaries"].append(
                label if relative == 0 else f"{continuation_label}_{relative}"
            )
    return [points[count] for count in sorted(points)]


def _checkpoint_inventory(path):
    path = Path(path)
    if path.is_dir():
        return json.loads((path / "SHA256SUMS.json").read_text())
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("SHA256SUMS.json"))


def _amarel_pilot_cases(report, experiment, baseline):
    if (
        experiment["kind"] != "temperature_pilot"
        or experiment["configuration"]["teacher_temperature"] != 1.0
    ):
        raise ValueError("Supply the completed temperature-1.0 Amarel report.")
    pilot = report / "pilot_lr_1e-06"
    pause = json.loads((pilot / "on_policy_pause.json").read_text())
    boundary = json.loads((pilot / "boundary_0008_metrics.json").read_text())
    inventory_path = pilot / "resume/on_policy/step_0008/SHA256SUMS.json"
    if (
        pause["completed_steps"] != 8
        or pause["status"] != "quality_paused"
        or pause["validation_status"] != "completed"
        or not boundary["validation_complete"]
        or boundary["step"] != 8
        or boundary["signature"] != pause["signature"]
        or boundary["snapshot_inventory_sha256"] != sha256_file(inventory_path)
    ):
        raise ValueError("The completed Amarel validation does not match its update-8 snapshot.")
    updated = json.loads((pilot / "on_policy_boundary_0008_validation.json").read_text())
    cases = select_newly_capped_cases(baseline, updated)
    if len(cases) != 6:
        raise ValueError(
            f"The recorded Amarel pilot needs six newly capped cases, found {len(cases)}."
        )
    return cases, {"temperature1_step8": _student_inventory(inventory_path)}


def _student_inventory(path):
    return {
        key.removeprefix("student/"): value
        for key, value in json.loads(path.read_text()).items()
        if key.startswith("student/") and key != "student/SHA256SUMS.json"
    }


def _mixed_pilot_cases(report, experiment, baseline):
    if (
        experiment["kind"] != "mixed_prefix_pilot"
        or experiment["configuration"]["teacher_temperature"] != 1.0
    ):
        raise ValueError("Supply the recorded mixed-prefix Amarel report.")
    pilot = report / "pilot_lr_1e-06"
    pause = json.loads((pilot / "on_policy_pause.json").read_text())
    if (pause["completed_steps"], pause["status"], pause["validation_status"]) != (
        12,
        "quality_paused",
        "completed",
    ):
        raise ValueError("The recorded mixed-prefix pilot stopped after update 12 and validated.")
    evaluations, inventories = [], {}
    steps = (4, 8, 12)
    for step in steps:
        boundary = json.loads((pilot / f"boundary_{step:04d}_metrics.json").read_text())
        if (
            not boundary["validation_complete"]
            or boundary["step"] != step
            or boundary["signature"] != pause["signature"]
        ):
            raise ValueError(f"Recorded mixed-prefix validation identity differs at update {step}.")
        if step in (8, 12):
            inventory = pilot / f"resume/on_policy/step_{step:04d}/SHA256SUMS.json"
            if boundary["snapshot_inventory_sha256"] != sha256_file(inventory):
                raise ValueError(
                    f"Mixed-prefix update {step} has a different checkpoint inventory."
                )
            inventories[f"mixed_step{step}"] = _student_inventory(inventory)
        evaluations.append(
            json.loads((pilot / f"on_policy_boundary_{step:04d}_validation.json").read_text())
        )
    starting, *updated = _pair_validations(baseline, *evaluations)
    ordered = sorted(starting, key=lambda key: (starting[key]["source_index"], key))
    cases = []
    for step, rows in zip(steps, updated, strict=True):
        if step == 8:  # The update-8 model also scores the update-4 and update-12 responses.
            continue
        count_before = len(cases)
        for key in ordered:
            if starting[key]["hit_token_limit"] or not rows[key]["hit_token_limit"]:
                continue
            early = starting[key]["response_token_ids"]
            failed = rows[key]["response_token_ids"]
            divergence = next(
                (i for i, (old, new) in enumerate(zip(early, failed)) if old != new),
                len(early),
            )
            if divergence >= len(failed):
                raise ValueError(f"Missing the first divergent token for {key} at update {step}.")
            cases.append(
                {
                    "example_id": key,
                    "probe_group": f"newly_capped_at_{step}",
                    "responses": {
                        f"mixed_step{step}": dict(rows[key], first_divergence_index=divergence)
                    },
                }
            )
        if len(cases) - count_before != {4: 2, 12: 14}[step]:
            raise ValueError(f"Recorded newly capped question count differs at update {step}.")
    return cases, inventories


def prepare_repetition_diagnostic(root, report_path, checkpoints, *, study="colab", gpu=False):
    """Verify report evidence and checkpoint identities before any model weights load."""
    root, report_path = Path(root), Path(report_path)
    if study not in STUDIES:
        raise ValueError(f"Choose a recorded repetition study from {STUDIES}.")
    if report_path.is_dir() and not (report_path / "SHA256SUMS.json").is_file():
        stages = sorted(path for path in report_path.glob("report_stage_*") if path.is_dir())
        if not stages:
            raise FileNotFoundError("Choose the complete pilot-stage report folder or ZIP.")
        report_path = stages[-1]
    report = artifact_directory(
        report_path, root / ".cache/repetition_reports", max_bytes=64 * 2**20
    )
    verify_inventory(report)
    experiment = json.loads((report / "experiment.json").read_text())
    profile = load_profile(root, "qwen38")
    if experiment["model_profile"] != profile:
        raise ValueError("The diagnostic model profile differs from the recorded study.")
    baseline = json.loads((report / "starting_sft_validation.json").read_text())
    inventories = {"sft03": experiment["starting_checkpoint_hashes"]}
    if study != "colab":
        select_cases = _mixed_pilot_cases if study == "amarel-mixed" else _amarel_pilot_cases
        cases, pilot_inventory = select_cases(report, experiment, baseline)
        inventories.update(pilot_inventory)
    else:
        results = []
        for name, pilot in (
            ("pilot_1e-6_step14", "pilot_lr_1e-06"),
            ("pilot_5e-6_step9", "pilot_lr_5e-06"),
        ):
            directory = report / pilot
            result = json.loads((directory / "on_policy_pause.json").read_text())
            step = result["completed_steps"]
            results.append(
                json.loads(
                    (directory / f"on_policy_boundary_{step:04d}_validation.json").read_text()
                )
            )
            inventories[name] = _student_inventory(
                directory / f"resume/on_policy/step_{step:04d}/SHA256SUMS.json"
            )
        cases = select_repetition_cases(baseline, *results)
    missing = inventories.keys() - checkpoints.keys()
    if checkpoints.keys() - inventories.keys() or (missing and (gpu or study == "colab")):
        raise ValueError("Supply the recorded student checkpoints: " + ", ".join(inventories))
    for name, path in checkpoints.items():
        if _checkpoint_inventory(path) != inventories[name]:
            raise ValueError(f"Checkpoint inventory differs from its recorded report: {name}")
    return {
        "report": report,
        "study": study,
        "profile": profile,
        "checkpoints": {name: Path(path) for name, path in checkpoints.items()},
        "checkpoint_inventories": inventories,
        "cases": cases,
        "missing_checkpoints": sorted(missing),
        "validation_token_limit": experiment["protocol"]["generation_config"]["max_new_tokens"],
        "source_report_inventory_sha256": sha256_file(report / "SHA256SUMS.json"),
    }


def prepare_scoring_trajectories(prepared, tokenizers):
    """Verify saved IDs and resolve probe positions before loading heavyweight models."""
    tokenizer = tokenizers["student"]
    eos_ids = set(prepared["profile"]["eos_token_ids"])
    limit = prepared["validation_token_limit"]
    trajectories = []
    for case in prepared["cases"]:
        for source, row in case["responses"].items():
            prompt, response = row["prompt_token_ids"], row["response_token_ids"]
            if tokenizer.encode(row["prompt"], add_special_tokens=False) != prompt:
                raise ValueError("The saved student prompt IDs changed during diagnosis.")
            if (
                not 0 < len(response) <= limit
                or row["prompt_length"] != len(prompt)
                or row["response_length"] != len(response)
                or row["response_text"] != tokenizer.decode(response, skip_special_tokens=True)
                or row["ended_with_eos"] != (response[-1] in eos_ids)
                or row["hit_token_limit"]
                != (len(response) == limit and response[-1] not in eos_ids)
            ):
                raise ValueError(
                    "The saved response IDs do not match its length or stopping flags."
                )
            teacher_prompt = teacher_prompt_token_ids(tokenizers["teacher"], row["prompt"])
            points = repetition_boundaries(row, tokenizer)
            if (
                prepared["study"] == "amarel-temperature"
                and source == "temperature1_step8"
                and not any(
                    label.startswith("before_first_repeated_line")
                    or label == "before_reviewed_repetition"
                    for point in points
                    for label in point["boundaries"]
                )
            ):
                raise ValueError(f"Missing a repetition onset for {row['example_id']}.")
            trajectories.append(
                dict(
                    row,
                    complete_sequence_ids=prompt + response,
                    teacher_prompt_token_ids=teacher_prompt,
                    teacher_prompt_length=len(teacher_prompt),
                    probe_group=case["probe_group"],
                    trajectory_source=source,
                    probe_points=points,
                )
            )
    return trajectories


def write_repetition_report(root, directory, prepared, measurements):
    """Publish a complete, checksummed JSON/CSV report after frozen scoring finishes."""
    root, directory = Path(root), Path(directory)
    with tempfile.TemporaryDirectory(prefix=".repetition-report-", dir=directory) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        write_json(staging / "selection.json", prepared["cases"])
        write_json(staging / "measurements.json", measurements)
        write_json(
            staging / "provenance.json",
            {
                "model_profile": prepared["profile"],
                "source_report_inventory_sha256": prepared["source_report_inventory_sha256"],
                "checkpoint_inventories": prepared["checkpoint_inventories"],
                "study": prepared.get("study", "colab"),
                "scope": "Frozen model forward passes. Logit gradients use detached CPU copies.",
            },
        )
        rows = measurements["rows"]
        if not rows:
            raise ValueError("A completed diagnostic report needs scored boundaries.")
        with (staging / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: json.dumps(value) if isinstance(value, (dict, list)) else value
                        for key, value in row.items()
                    }
                )
        copy_experiment_source(root, staging / "source")
        write_inventory(staging)
        destination = directory / "report"
        if destination.exists():
            raise FileExistsError("Choose a new diagnostic output directory.")
        staging.rename(destination)
    return verified_zip(destination, directory / "report.zip")


def run_repetition_diagnostic(
    root, report_path, checkpoints, *, study="colab", gpu=False, sources=None
):
    """Inspect saved cases on CPU, or score them with frozen models on an allocated GPU."""
    import torch

    from src.pipeline import _load_teacher, new_directory
    from src.qwen38.model_upgrade import inspect_upgrade

    root = Path(root)
    prepared = prepare_repetition_diagnostic(root, report_path, checkpoints, study=study, gpu=gpu)
    is_amarel = study != "colab"
    temperatures = (1.0,) if is_amarel else (0.1, 1.0)
    directory = new_directory(
        root,
        "amarel_mixed_repetition_diagnostic"
        if study == "amarel-mixed"
        else "amarel_repetition_diagnostic"
        if is_amarel
        else "repetition_diagnostic",
    )
    write_json(directory / "selection.json", prepared["cases"])
    summary = {
        "directory": str(directory),
        "status": "selection_verified"
        if prepared["missing_checkpoints"]
        else "ready_for_gpu_scoring",
        "questions": len({case["example_id"] for case in prepared["cases"]}),
        "recorded_trajectories": sum(len(case["responses"]) for case in prepared["cases"]),
        "temperatures": list(temperatures),
        "checkpoint_verification": "Inventory identities checked. Full file hashes checked before GPU loading.",
    }
    if is_amarel:
        summary["study"] = study
        summary["missing_checkpoints"] = prepared["missing_checkpoints"]
    write_json(directory / "manifest.json", summary)
    if not gpu and not is_amarel:
        return summary
    teacher = None
    try:
        if gpu and not torch.cuda.is_available():
            raise RuntimeError("Connect an allocated GPU kernel for frozen-model scoring.")
        budget = SlurmBudget.from_environment() if gpu else SlurmBudget()
        budget.require_time()
        tokenizers, configs, _ = inspect_upgrade(prepared["profile"], sources=sources)
        tokenizer = tokenizers["student"]
        trajectories = prepare_scoring_trajectories(prepared, tokenizers)
        if is_amarel:
            write_json(
                directory / "boundaries.json",
                [
                    {
                        "example_id": row["example_id"],
                        "trajectory_source": row["trajectory_source"],
                        "student_prompt_length": row["prompt_length"],
                        "teacher_prompt_length": row["teacher_prompt_length"],
                        "repeat_onset_identified": any(
                            label in {"before_first_repeated_line", "before_reviewed_repetition"}
                            for point in row["probe_points"]
                            for label in point["boundaries"]
                        ),
                        "points": row["probe_points"],
                    }
                    for row in trajectories
                ],
            )
            summary["aligned_boundaries"] = sum(len(row["probe_points"]) for row in trajectories)
        if not gpu:
            write_json(directory / "manifest.json", summary)
            return summary
        # CPU inspection reads inventory identities only. GPU mode verifies all
        # checkpoint bytes, with disk headroom before extracting large archives.
        checkpoint_cache = root / ".cache/repetition_checkpoints"
        required, resolved = 0, {}
        for name, path in prepared["checkpoints"].items():
            if path.is_dir():
                resolved[name] = path
            else:
                cached = checkpoint_cache / sha256_file(path)
                if cached.is_dir():
                    resolved[name] = cached
                else:
                    with zipfile.ZipFile(path) as archive:
                        required += sum(item.file_size for item in archive.infolist())
        if shutil.disk_usage(root).free < required + 2 * 2**30:
            raise RuntimeError("Free disk for verified checkpoint extraction before GPU scoring.")
        for name, path in prepared["checkpoints"].items():
            if name not in resolved:
                resolved[name] = artifact_directory(path, checkpoint_cache, max_bytes=8 * 2**30)
        for name, path in resolved.items():
            verify_inventory(path, prepared["checkpoint_inventories"][name])
        summary["checkpoint_verification"] = (
            "Full file hashes match recorded checkpoint inventories."
        )
        with isolated_evaluation_rng():
            budget.require_time()
            teacher = _load_teacher({"profile": prepared["profile"], "model_configs": configs})
            partial_rows = []

            def preserve_rows(rows):
                partial_rows.extend(rows)
                write_json(directory / "measurements.partial.json", {"rows": partial_rows})
                print(f"Saved {len(partial_rows)} diagnostic rows.", flush=True)

            measurements = probe_checkpoint_set(
                teacher,
                tokenizer,
                trajectories,
                resolved,
                torch.device("cuda:0"),
                torch.bfloat16,
                OPDConfig(
                    eos_loss_mode="semantic_stop",
                    eos_token_ids=tuple(prepared["profile"]["eos_token_ids"]),
                ),
                student_loader=lambda path, device: load_profile_student(
                    prepared["profile"], device, path
                ),
                boundary_selector=lambda row, _tokenizer: row["probe_points"],
                temperatures=temperatures,
                on_rows=preserve_rows,
                budget=budget,
            )
            import importlib.metadata

            measurements["runtime"] = {
                "compute_dtype": "bfloat16",
                "torch": torch.__version__,
                "transformers": importlib.metadata.version("transformers"),
                "gpu_names": [
                    torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
                ],
            }
        archive = write_repetition_report(root, directory, prepared, measurements)
        summary.update(
            status="frozen_scoring_completed", archive=str(archive), rows=len(measurements["rows"])
        )
        write_json(directory / "manifest.json", summary)
        return summary
    except BaseException as error:
        summary["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        write_json(directory / "manifest.json", summary)
        write_json(
            directory / "failure.json", {"error_type": type(error).__name__, "error": str(error)}
        )
        raise
    finally:
        del teacher
        release_cuda_memory()
