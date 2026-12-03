"""One reproducible SFT and GKD workflow for notebooks and command-line QA.

Inspection loads pinned tokenizers and data. Pretrained models load only when a
training/evaluation function is called explicitly inside an allocated GPU kernel.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from src import opd, sft
from src.data import prepare_opd_splits
from src.evaluation import extract_strict_final_answer
from src.generation import sample_trajectory
from src.logprobs import teacher_prompt_token_ids
from src.opd_experiment import (
    SlurmBudget,
    WalltimePause,
    evaluate_incrementally,
    isolated_evaluation_rng,
)
from src.opd_runner import run_training_arm
from src.profiles import (
    load_profile,
    load_profile_student,
    load_profile_tokenizer,
    profile_protocol,
)
from src.qwen38.model_upgrade import inspect_upgrade, load_upgrade_models
from src.training_safety import ValidationSafetyConfig, starting_quality_gates
from src.utils import (
    freeze_experiment_source,
    notebook_code_hash,
    sha256_file,
    verified_zip,
    verify_inventory,
    write_json,
)


def source_hashes(root):
    root = Path(root)
    paths = list((root / "src").rglob("*.py")) + list((root / "configs").glob("*.yaml"))
    paths += list(root.glob("requirements*.txt")) + list(root.glob("constraints*.txt"))
    hashes = {str(p.relative_to(root)): sha256_file(p) for p in sorted(paths)}
    for name in ("03_sft_cold_start", "04_on_policy_distillation"):
        path = root / "notebooks" / f"{name}.ipynb"
        # Profile, mode, and run paths are execution
        # settings. Their resolved scientific inputs are signed separately.
        hashes[str(path.relative_to(root))] = notebook_code_hash(path)
    return hashes


def new_directory(root, prefix):
    path = (
        Path(root)
        / "results"
        / (prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    path.mkdir(parents=True, exist_ok=False)
    return path


def record_runtime(directory, device):
    import importlib.metadata
    import platform

    import torch

    software = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "tokenizers", "accelerate", "datasets")
    }
    autocast_dtype = (
        ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
        if device.type == "cuda"
        else None
    )
    path = Path(directory) / "runtime.json"
    if path.exists() and json.loads(path.read_text())["software"] != software:
        raise ValueError(
            "Resume software differs. Activate the original environment or start a fresh experiment."
        )
    if path.exists() and json.loads(path.read_text()).get("autocast_dtype") != autocast_dtype:
        raise ValueError("Resume precision differs from the saved runtime.")
    record = {
        "software": software,
        "autocast_dtype": autocast_dtype,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "kind": "allocated_cuda_experiment"
        if device.type == "cuda"
        else "tiny_random_cpu_test_only",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if device.type == "cuda"
        else [],
    }
    write_json(path, record)
    with (Path(directory) / "runtime_sessions.jsonl").open("a") as stream:
        stream.write(
            json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}) + "\n"
        )


def prepare_cold_start(root, profile_name="qwen38", config=None):
    """Freeze real training/validation data without loading student weights."""
    from datasets import disable_progress_bars, load_dataset

    disable_progress_bars()
    root = Path(root)
    profile = load_profile(root, profile_name)
    protocol = profile_protocol(root, profile)
    if profile_name == "qwen38":
        local = os.environ.get("OPD_QWEN38_LOCAL_SOURCES")
        tokenizers, configs, compatibility = inspect_upgrade(
            profile, sources=Path(local) if local else None
        )
        tokenizer = tokenizers["student"]
    else:
        from transformers import AutoTokenizer

        from src.logprobs import verify_shared_tokenizer

        tokenizer = load_profile_tokenizer(profile)
        teacher_tokenizer = AutoTokenizer.from_pretrained(
            profile["teacher_model_id"], revision=profile["teacher_revision"], token=False
        )
        compatibility = verify_shared_tokenizer(
            tokenizer,
            teacher_tokenizer,
            ["  3 + 2 = 5.\n#### 5", "Café 中文 🙂"],
            profile["output_vocab_size"],
        )
        tokenizers, configs = {"student": tokenizer, "teacher": teacher_tokenizer}, {}
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    config = config or sft.SFTConfig()
    dataset = load_dataset(
        protocol["dataset_id"],
        protocol["dataset_config"],
        split="train",
        revision=protocol["dataset_revision"],
        token=False,
    )
    splits = sft.prepare_splits(dataset, tokenizer, protocol, config)
    return dict(
        root=root,
        profile=profile,
        protocol=protocol,
        tokenizer=tokenizer,
        tokenizers=tokenizers,
        model_configs=configs,
        compatibility=compatibility,
        sft_config=config,
        cold_splits=splits,
        source_train=dataset,
    )


def _runtime():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select the allocated CUDA Jupyter kernel. Inspect mode needs no GPU.")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return device, dtype


def evaluate_model(model, state, examples, directory, name, identity, device, dtype, budget=None):
    return evaluate_incrementally(
        model,
        state["tokenizer"],
        examples,
        state["protocol"]["generation_config"],
        device,
        dtype,
        path=Path(directory) / f"{name}.json",
        identity=identity,
        budget=budget,
    )


def profiled_sample(state, student, example, *, directory=None, **settings):
    trajectory = sample_trajectory(student, state["tokenizer"], example, **settings)
    if any(
        token < 0 or token >= state["profile"]["tokenizer_vocab_size"]
        for token in trajectory["response_token_ids"]
    ):
        if directory is not None:
            write_json(
                Path(directory)
                / (
                    "invalid_trajectory_"
                    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    + ".json"
                ),
                trajectory,
            )
        raise ValueError(
            "Student sampled an unmapped output-head row. Preserve the failure for review."
        )
    trajectory["sampling_source"] = "student"
    return trajectory


def make_context(
    state,
    directory,
    config,
    signature,
    starting_checkpoint,
    baseline,
    baseline_nll,
    device,
    dtype,
    diagnostics=(),
    safety=None,
):
    """Explicit dependencies for the shared training entry point."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def evaluate(model, examples, name, *, directory=directory, identity=signature, budget=None):
        return evaluate_model(
            model, state, examples, directory, name, identity, device, dtype, budget
        )

    names = (
        "append_trajectories",
        "backward_opd_group",
        "backward_sft_group",
        "export_report",
        "fixed_trajectory_diagnostics",
        "optimizer_update",
        "read_resume",
        "release_cuda_memory",
        "restore_training_state",
        "seed_everything",
        "training_health",
        "truncate_uncommitted_trajectories",
        "validate_trajectory_log",
    )
    context = {name: getattr(opd, name) for name in names}
    context.update(
        {
            name: getattr(sft, name)
            for name in (
                "evaluation_summary",
                "save_checkpoint",
                "validation_loss",
                "verify_checkpoint",
            )
        }
    )
    context.update(
        PROJECT_ROOT=state["root"],
        config=config,
        run_directory=directory,
        signature=signature,
        starting_checkpoint_directory=Path(starting_checkpoint),
        starting_validation_loss=baseline_nll,
        starting_validation=baseline,
        tokenizer=state["tokenizer"],
        device=device,
        compute_dtype=dtype,
        train_examples=state["splits"]["train"],
        validation_examples=state["splits"]["validation"],
        diagnostic_trajectories=list(diagnostics),
        stop_token_ids=state["profile"]["eos_token_ids"],
        evaluation_policy=state["protocol"]["generation_config"],
        sample_trajectory=lambda student, tokenizer, example, **settings: profiled_sample(
            state, student, example, directory=directory, **settings
        ),
        evaluate_and_save=evaluate,
        verify_inventory=verify_inventory,
        write_json=write_json,
        safety_policy=safety,
        load_student=lambda path, target: load_profile_student(state["profile"], target, path),
    )
    return context


def _specification(
    state, directory, config, checkpoint_hashes, *, kind, safety=None, objective=None
):
    code = source_hashes(state["root"])
    if safety is not None and objective is None:
        objective = {
            "name": "stable_opd",
            "reference_kl_weight": opd.STABLE_REFERENCE_KL_WEIGHT,
            "supervised_fraction": 0.5,
            "worked_solution_source": "same_question",
            "recovery_example_ids": sorted(state.get("recovery_examples", {})),
            "safety_policy": asdict(safety),
        }
    signature = opd.experiment_signature(
        config,
        state["protocol"],
        state["splits"],
        checkpoint_hashes,
        state["protocol"]["generation_config"],
        code,
        model_profile=state["profile"],
        objective=objective,
    )
    payload = dict(
        signature=signature,
        kind=kind,
        model_profile=state["profile"],
        configuration=asdict(config),
        protocol=state["protocol"],
        code_hashes=code,
        starting_checkpoint_hashes=checkpoint_hashes,
        safety_policy=asdict(safety) if safety is not None else None,
    )
    if objective is not None:
        payload["objective"] = objective
    if objective is not None and objective["name"] == "stable_opd":
        payload["student_responses_per_update"] = STABLE_STUDENT_RESPONSES
    path = Path(directory) / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(payload)):
        raise ValueError("Experiment inputs or code changed. Use a fresh run directory.")
    freeze_experiment_source(state["root"], directory, code)
    write_json(path, payload)
    write_json(Path(directory) / "data_splits.json", state["splits"])
    return signature


def backward_cold_start_group(student, examples, pad_token_id, device, dtype, scaler):
    """03 weights each response target equally, including unequal-length examples."""
    # The shared runner supplies a flat group. SFT's microbatch-size-one helper
    # expects a list of microbatches and divides by the actual target-token count.
    metrics = sft.backward_group(
        student, [[example] for example in examples], pad_token_id, device, dtype, scaler
    )
    return {**metrics, "token_limit_stops": 0}


def run_cold_start(state, run_directory=None):
    """A resumable one-epoch SFT experiment with deferred held-out evaluation."""
    import torch

    device, dtype = _runtime()
    directory = (
        Path(run_directory)
        if run_directory
        else new_directory(state["root"], "sft_cold_start_" + state["profile"]["profile"])
    )
    directory.mkdir(parents=True, exist_ok=True)
    state = dict(state, splits=state["cold_splits"])
    record_runtime(directory, device)
    sft_config = state["sft_config"]
    if sft_config.epochs != 1 or sft_config.microbatch_size != 1:
        raise ValueError("This fixed study uses one epoch and microbatch size one.")
    config = opd.OPDConfig(
        seed=sft_config.seed,
        train_examples=len(state["splits"]["train"]),
        accumulation_steps=sft_config.accumulation_steps,
        learning_rate=sft_config.learning_rate,
        weight_decay=sft_config.weight_decay,
        warmup_fraction=sft_config.warmup_fraction,
        max_grad_norm=sft_config.max_grad_norm,
        checkpoint_interval=sft_config.validation_interval,
        validation_interval=sft_config.validation_interval,
        eos_token_ids=tuple(state["profile"]["eos_token_ids"]),
    )
    signature = _specification(state, directory, config, {}, kind="reference_solution_sft")
    budget = SlurmBudget.from_environment()
    budget.require_time()
    initial = directory / "initial"
    # Preserve initial weights once so a timeout can recover the same cold start.
    if not initial.exists():
        student = load_profile_student(state["profile"], device)
        sft.save_checkpoint(student, state["tokenizer"], initial)
        del student
        opd.release_cuda_memory()
    student = load_profile_student(state["profile"], device, initial)
    with isolated_evaluation_rng():
        before = evaluate_model(
            student,
            state,
            state["splits"]["validation"],
            directory,
            "before_validation",
            signature,
            device,
            dtype,
            budget,
        )
        before_nll = sft.validation_loss(
            student, state["splits"]["validation"], state["tokenizer"].pad_token_id, device, dtype
        )
    del student
    opd.release_cuda_memory()
    context = make_context(
        state, directory, config, signature, initial, before, before_nll, device, dtype
    )
    context["backward_sft_group"] = backward_cold_start_group
    result = run_training_arm(context, "sft_control", recover_pause_validation=True)
    if result["status"] != "completed":
        return dict(directory=str(directory), result=result, report=None)
    checkpoint = directory / "checkpoints/sft_control"
    after = json.loads(
        (
            directory / f"sft_control_boundary_{config.optimizer_steps:04d}_validation.json"
        ).read_text()
    )
    if not (directory / "report").exists():
        runtime = dict(
            kind="real_student_cuda_training"
            if device.type == "cuda"
            else "tiny_random_cpu_test_only",
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            optimizer_steps=result["completed_steps"],
            before_validation_loss=before_nll,
            after_validation_loss=result["final_validation_reference_nll"],
        )
        sft.save_report(
            state["root"],
            directory,
            sft_config,
            state["protocol"],
            state["splits"],
            result["history"],
            {"before_validation": before, "after_validation": after},
            runtime,
            result["checkpoint_reload_verified"],
            checkpoint_directory=checkpoint,
        )
    sft.verify_report(directory / "report")
    report_archive = verified_zip(directory / "report", directory / "report.zip")
    return dict(
        directory=str(directory),
        checkpoint=str(checkpoint),
        result=result,
        report=str(directory / "report"),
        report_archive=str(report_archive),
    )


def resolve_profile_cold_start(root, profile, run_directory=None):
    candidates = (
        [Path(run_directory)]
        if run_directory
        else sorted((Path(root) / "results").glob("sft_cold_start_*"), reverse=True)
    )
    for directory in candidates:
        path = directory / "report/manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if (
            manifest.get("student_model_id") != profile["student_model_id"]
            or manifest.get("student_revision") != profile["student_revision"]
        ):
            if run_directory:
                raise ValueError("Selected SFT run belongs to a different model profile.")
            continue
        report, evidence = opd.load_sft_report(
            directory / "report", Path(root) / ".cache/opd-inputs"
        )
        checkpoint = (report / evidence["manifest"]["checkpoint_directory"]).resolve()
        verify_inventory(checkpoint, evidence["checkpoint_hashes"])
        config = json.loads((checkpoint / "config.json").read_text())
        if (
            config.get("model_type") != profile["model_type"]
            or config.get("vocab_size") != profile["output_vocab_size"]
        ):
            raise ValueError("SFT checkpoint does not match the selected model profile.")
        return report, checkpoint, evidence
    raise FileNotFoundError(
        "Run Notebook 03 for this profile first, then set SFT_RUN_DIRECTORY to its completed run folder."
    )


def prepare_recovery_examples(state, splits):
    """Keep the sampled mistake as context and supervise the reviewed correction."""
    import yaml

    profile = state["profile"]
    config = stable_pilot_recipe(profile)
    tokenizer = state["tokenizer"]
    if tokenizer.eos_token_id not in config.eos_token_ids:
        raise ValueError("Recovery targets require the pinned student end token.")
    data = yaml.safe_load((state["root"] / "configs/stable_opd_recovery.yaml").read_text())
    if (
        any(data[key] != profile[key] for key in ("student_model_id", "student_revision"))
        or data["dataset_revision"] != state["protocol"]["dataset_revision"]
    ):
        raise ValueError("Recovery examples require their pinned student and dataset.")
    scheduled = {
        row["example_id"]: row
        for index, row in enumerate(
            splits["train"][: config.pilot_updates * config.accumulation_steps]
        )
        if index % config.accumulation_steps < STABLE_STUDENT_RESPONSES
    }
    recovery = {}
    for item in data["examples"]:
        key = item["example_id"]
        if key not in scheduled or key in recovery:
            raise ValueError(
                f"Recovery question {key} must be unique and on the training schedule."
            )
        example = scheduled[key]
        failed_ids = item["failed_prefix_ids"]
        if (
            not failed_ids
            or any(
                type(token) is not int
                or not 0 <= token < profile["tokenizer_vocab_size"]
                or token in config.eos_token_ids
                for token in failed_ids
            )
            or tokenizer.decode(failed_ids, skip_special_tokens=False) != item["failed_prefix"]
            or "####" in item["failed_prefix"]
        ):
            raise ValueError(f"Recovery question {key} has an invalid saved response prefix.")
        correction = "\n" + item["correction"]
        if extract_strict_final_answer(correction) != Decimal(example["expected_answer"]):
            raise ValueError(f"Recovery question {key} needs its checked final answer.")
        correction_ids = tokenizer.encode(correction, add_special_tokens=False)
        if tokenizer.decode(failed_ids + correction_ids, skip_special_tokens=False) != (
            item["failed_prefix"] + correction
        ):
            raise ValueError(f"Recovery question {key} has an unstable correction boundary.")
        target_ids = correction_ids + [tokenizer.eos_token_id]
        context_ids = example["input_ids"][: example["prompt_length"]] + failed_ids
        if (
            len(context_ids) > config.max_prompt_length
            or len(target_ids) > config.max_response_length
            or len(context_ids) + len(target_ids) > config.max_sequence_length
        ):
            raise ValueError(f"Recovery question {key} exceeds the qualified tensor budget.")
        recovery[key] = {
            **example,
            "prompt": example["prompt"] + item["failed_prefix"],
            "prompt_length": len(context_ids),
            "input_ids": context_ids + target_ids,
            "labels": [-100] * len(context_ids) + target_ids,
            "target_text": correction,
            "target_length": len(target_ids),
            "recovery_prefix_tokens": len(failed_ids),
            "recovery_source_update": item["source_update"],
        }
    if not recovery:
        raise ValueError("The recovery pilot needs at least one reviewed training example.")
    return recovery


def prepare_distillation(state):
    from datasets import load_dataset

    protocol = state["protocol"]
    test = load_dataset(
        protocol["dataset_id"],
        protocol["dataset_config"],
        split="test",
        revision=protocol["dataset_revision"],
        token=False,
    )
    splits = prepare_opd_splits(
        state["source_train"],
        test,
        state["tokenizer"],
        protocol,
        copy.deepcopy(state["cold_splits"]),
        max_response_length=256,
    )
    for example in splits["train"]:
        example["teacher_prompt_token_ids"] = teacher_prompt_token_ids(
            state["tokenizers"]["teacher"], example["prompt"]
        )
        if len(example["teacher_prompt_token_ids"]) + 256 > 1024:
            raise ValueError("Teacher prompt leaves insufficient room for a sampled response.")
    return dict(state, splits=splits, recovery_examples=prepare_recovery_examples(state, splits))


def _load_teacher(state):
    if state["profile"]["profile"] == "legacy":
        return opd.load_teacher("cuda:0")
    _, teacher = load_upgrade_models(state["profile"], state["model_configs"], load_student=False)
    return teacher


STABLE_STAGE = "stable_opd_pilot"
STABLE_STUDENT_RESPONSES = 4


def stable_pilot_recipe(profile):
    """Preserve the mixed run's schedule and cap the follow-up at eight updates."""
    if profile["profile"] != "qwen38":
        raise ValueError("Notebook 04 uses the pinned Qwen3.8 model pair.")
    return opd.OPDConfig(
        teacher_temperature=1.0,
        learning_rate=1e-6,
        eos_loss_mode="semantic_stop",
        eos_token_ids=tuple(profile["eos_token_ids"]),
        teacher_context="qwen3_5_nonthinking_v1",
        pilot_updates=8,
        checkpoint_interval=4,
        validation_interval=4,
        pilot_check_interval=4,
    )


def stable_safety_policy():
    """Allow one question of movement in cap/format counts on the 64-question set."""
    return ValidationSafetyConfig(max_validation_cap_increase=1 / 64, max_format_drop=1 / 64)


def qualify_stable_update(state, checkpoint, teacher, reference, config, device, dtype, budget):
    """Exercise the combined loss and optimizer at long shapes, then discard the update."""
    import torch

    budget.require_time()
    tokenizer = state["tokenizer"]
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    with isolated_evaluation_rng():
        student = load_profile_student(state["profile"], device, checkpoint)
        token = tokenizer.encode(" pencil", add_special_tokens=False)[-1]
        prompt = [token] * config.max_prompt_length
        response = [token] * (config.max_response_length - 1) + [tokenizer.eos_token_id]
        teacher_prompt = [token] * (config.max_sequence_length - len(response))
        trajectory = {
            "policy_step": 0,
            "prompt_token_ids": prompt,
            "response_token_ids": response,
            "complete_sequence_ids": prompt + response,
            "prompt_length": len(prompt),
            "response_length": len(response),
            "teacher_prompt_token_ids": teacher_prompt,
            "teacher_prompt_length": len(teacher_prompt),
            "ended_with_eos": True,
            "hit_token_limit": False,
        }
        worked = {"input_ids": prompt + response, "labels": [-100] * len(prompt) + response}
        optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        losses = opd.backward_stable_group(
            student,
            teacher,
            reference,
            [trajectory],
            [worked],
            device,
            dtype,
            config,
            scaler,
            policy_step=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            before_trajectory=budget.require_time,
        )
        if abs(losses["reference_kl"]) > 1e-5:
            raise RuntimeError("Reference KL should be near zero for identical starting weights.")
        budget.require_time()
        update = opd.optimizer_update(student, optimizer, scheduler, scaler, config.max_grad_norm)
        memory = []
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)
            free, total = torch.cuda.mem_get_info(index)
            reserved = torch.cuda.max_memory_reserved(index)
            memory.append(
                {
                    "index": index,
                    "peak_reserved_gib": reserved / 2**30,
                    "headroom_gib": min(free, total - reserved) / 2**30,
                }
            )
        if any(gpu["headroom_gib"] < 2 for gpu in memory):
            raise RuntimeError(
                f"Disposable Stable-OPD update left less than 2 GiB headroom: {memory}"
            )
        del optimizer, scheduler, scaler, student
    opd.release_cuda_memory()
    return {
        "status": "disposable_update_passed",
        "scope": "Synthetic update at configured long shapes. Updated weights discarded.",
        "losses": losses,
        "optimizer_update": update,
        "gpu_memory": memory,
    }


def _run_stable_pilot(state, directory, sft_run_directory, config, safety):
    device, dtype = _runtime()
    _, checkpoint, evidence = resolve_profile_cold_start(
        state["root"], state["profile"], sft_run_directory
    )
    if evidence["splits"] != state["cold_splits"]:
        raise ValueError("Prepared cold-start splits differ from the verified SFT report.")
    practice = state["splits"]["train"]
    responses_per_update = config.accumulation_steps
    if (
        responses_per_update != 2 * STABLE_STUDENT_RESPONSES
        or len(practice) != config.train_examples
        or len(practice) % responses_per_update
    ):
        raise ValueError("Paired supervision requires complete groups of eight responses.")
    paired_order = []
    recovery = state.get("recovery_examples", {})
    for offset in range(0, len(practice), responses_per_update):
        questions = practice[offset : offset + STABLE_STUDENT_RESPONSES]
        # Replace only the worked half so the rollout questions and prompts stay comparable.
        worked = [recovery.get(row["example_id"], row) for row in questions]
        paired_order.extend(questions + worked)
    state = {**state, "splits": {**state["splits"], "train": paired_order}}
    # Recovery must reproduce the same objective, question order, and starting weights.
    signature = _specification(
        state, directory, config, evidence["checkpoint_hashes"], kind=STABLE_STAGE, safety=safety
    )
    record_runtime(directory, device)
    if device.type == "cuda":
        from src.qwen38.qualification import require_qualification

        print("GPU model qualification", require_qualification(state["root"], state["profile"]))
    parameter_bytes = sum(path.stat().st_size for path in checkpoint.glob("*.safetensors"))
    storage_required = 12 * parameter_bytes + 4 * 2**30
    if shutil.disk_usage(directory).free < storage_required:
        raise RuntimeError(
            f"Checkpoint recovery needs about {storage_required / 2**30:.1f} GiB free."
        )
    budget = SlurmBudget.from_environment()
    budget.require_time()
    starter = load_profile_student(state["profile"], device, checkpoint)
    with isolated_evaluation_rng():
        baseline = evaluate_model(
            starter,
            state,
            state["splits"]["validation"],
            directory,
            "starting_sft_validation",
            signature,
            device,
            dtype,
            budget,
        )
        baseline_nll = sft.validation_loss(
            starter, state["splits"]["validation"], state["tokenizer"].pad_token_id, device, dtype
        )
    # The teacher's placement planner starts with free GPUs. Reload the small
    # starting copy after loading the teacher, at the same precision as the student.
    del starter
    opd.release_cuda_memory()
    starting = sft.evaluation_summary(baseline, "starting_sft", "validation")
    write_json(
        directory / "starting_sft_metrics.json",
        {
            "validation": starting,
            "reference_nll": baseline_nll,
        },
    )
    budget.require_time()
    teacher = _load_teacher(state)
    reference = None
    try:
        budget.require_time()
        reference = (
            load_profile_student(state["profile"], device, checkpoint).requires_grad_(False).eval()
        )
        if device.type == "cuda":
            qualification = qualify_stable_update(
                state, checkpoint, teacher, reference, config, device, dtype, budget
            )
            write_json(directory / "stable_gpu_check.json", qualification)
            print("Stable-OPD disposable GPU update passed.", flush=True)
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
        context["student_responses_per_update"] = STABLE_STUDENT_RESPONSES
        result = run_training_arm(
            context,
            "on_policy",
            teacher,
            reference=reference,
            stop_after_steps=config.pilot_updates,
            recover_pause_validation=True,
        )
    finally:
        del reference, teacher
        opd.release_cuda_memory()

    history = result["history"]
    gates = starting_quality_gates(starting, history[-1] if history else {}, baseline_nll)
    verified = (
        result["status"] == "pilot_complete"
        and result["completed_steps"] == config.pilot_updates
        and result["validation_status"] == "completed"
        and not result["health"]["pause"]
        and all(gates.values())
    )
    return {
        **result,
        "directory": str(directory),
        "stage": STABLE_STAGE,
        "pilot_status": result["status"],
        "status": (
            "walltime_paused"
            if result["status"] == "walltime_paused"
            else "pilot_passed_review"
            if verified
            else "review_required"
        ),
        "matches_starting_validation": gates,
    }


def run_stable_opd_pilot(state, *, sft_run_directory=None, run_directory=None):
    """Run the single guarded follow-up and publish evidence even on a walltime pause."""
    config = stable_pilot_recipe(state["profile"])
    safety = stable_safety_policy()
    directory = (
        Path(run_directory) if run_directory else new_directory(state["root"], "gkd_stable_opd")
    )
    specification_path = directory / "experiment.json"
    if (
        specification_path.is_file()
        and json.loads(specification_path.read_text())["kind"] != STABLE_STAGE
    ):
        raise ValueError("Use a separate run directory for the Stable-OPD objective.")
    if directory.is_dir() and not specification_path.is_file() and any(directory.iterdir()):
        raise ValueError("A new Stable-OPD run needs an empty run directory.")
    failure_path = directory / "stage_failure.json"
    if failure_path.is_file() and json.loads(failure_path.read_text())["status"] != "interrupted":
        raise ValueError("Review the recorded failure before starting a fresh pilot.")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_stable_pilot(state, directory, sft_run_directory, config, safety)
    except WalltimePause:
        result = {"directory": str(directory), "stage": STABLE_STAGE, "status": "walltime_paused"}
    except (KeyboardInterrupt, RuntimeError, ValueError, OSError, FloatingPointError) as error:
        write_json(
            failure_path,
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    if failure_path.exists():  # An interrupted attempt recovered successfully.
        failure_path.unlink()
    write_json(directory / "stage_status.json", result)
    specification = (
        json.loads(specification_path.read_text()) if specification_path.exists() else {}
    )
    try:
        opd.export_report(
            state["root"],
            directory,
            {"signature": specification.get("signature"), **result},
            report_name="report_stage_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        )
    except OSError as error:
        print(
            "Report packaging failed. Saved run files remain at", directory, str(error), flush=True
        )
    return result


def matched_prefix_recipe(profile):
    """Use the same 16-update schedule for both pure forward-KL arms."""
    from dataclasses import replace

    return replace(
        stable_pilot_recipe(profile),
        train_examples=128,
        pilot_updates=16,
        checkpoint_interval=8,
        validation_interval=8,
        pilot_check_interval=8,
    )


def run_matched_prefix_comparison(state, benchmark, *, sft_run_directory, run_directory):
    """Change only the source of the response prefixes used for teacher KL."""
    config = matched_prefix_recipe(state["profile"])
    safety = stable_safety_policy()
    _, checkpoint, evidence = resolve_profile_cold_start(
        state["root"], state["profile"], sft_run_directory
    )
    if evidence["splits"] != state["cold_splits"]:
        raise ValueError("The prepared data differ from the verified Notebook 03 data.")
    if evidence["checkpoint_hashes"] != benchmark["starting_checkpoint_hashes"]:
        raise ValueError("The teacher benchmark belongs to a different starting student.")

    # The training population and question order are identical in both arms.
    train = state["splits"]["train"][: config.train_examples]
    if len(train) != config.train_examples or len({row["example_id"] for row in train}) != len(
        train
    ):
        raise ValueError("The comparison requires 128 distinct scheduled training questions.")
    state = {**state, "splits": {**state["splits"], "train": train}}
    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)
    device, dtype = _runtime()
    record_runtime(directory, device)
    if device.type == "cuda":
        from src.qwen38.qualification import require_qualification

        print("GPU model qualification", require_qualification(state["root"], state["profile"]))
    budget = SlurmBudget.from_environment()
    budget.require_time()
    parameter_bytes = sum(path.stat().st_size for path in checkpoint.glob("*.safetensors"))
    if shutil.disk_usage(directory).free < 18 * parameter_bytes + 4 * 2**30:
        raise RuntimeError("The comparison needs space for two arms' recovery snapshots.")

    arms = {"supervised_kd": "worked_solution", "on_policy": "student_sample"}
    signatures = {}
    for arm, source in arms.items():
        arm_directory = directory / arm
        arm_directory.mkdir(exist_ok=True)
        signatures[arm] = _specification(
            state,
            arm_directory,
            config,
            evidence["checkpoint_hashes"],
            kind="matched_prefix_kd",
            safety=safety,
            objective={
                "name": "matched_prefix_kd",
                "prefix_source": source,
                "teacher_benchmark_inventory_sha256": benchmark["inventory_sha256"],
                "safety_policy": asdict(safety),
            },
        )
    write_json(directory / "teacher_benchmark.json", benchmark)
    starter = load_profile_student(state["profile"], device, checkpoint)
    try:
        with isolated_evaluation_rng():
            baseline = evaluate_model(
                starter,
                state,
                state["splits"]["validation"],
                directory,
                "starting_sft_validation",
                signatures,
                device,
                dtype,
                budget,
            )
            baseline_nll = sft.validation_loss(
                starter,
                state["splits"]["validation"],
                state["tokenizer"].pad_token_id,
                device,
                dtype,
            )
    finally:
        del starter
        opd.release_cuda_memory()
    starting = sft.evaluation_summary(baseline, "starting_sft", "validation")
    summary = {
        "starting_student": starting,
        "starting_reference_nll": baseline_nll,
        "arms": {},
        "status": "in_progress",
    }
    budget.require_time()
    teacher = _load_teacher(state)
    try:
        for arm, source in arms.items():
            budget.require_time()
            arm_directory = directory / arm
            write_json(arm_directory / "starting_sft_validation.json", baseline)
            write_json(arm_directory / "teacher_benchmark.json", benchmark)
            context = make_context(
                state,
                arm_directory,
                config,
                signatures[arm],
                checkpoint,
                baseline,
                baseline_nll,
                device,
                dtype,
                safety=safety,
            )
            context["require_starting_quality"] = True
            result = run_training_arm(context, arm, teacher, recover_pause_validation=True)
            history = result["history"]
            outcome = {
                "prefix_source": source,
                "status": result["status"],
                "updates": result["completed_steps"],
                "validation": result.get("final_validation"),
                "quality_gates": starting_quality_gates(
                    starting, history[-1] if history else {}, baseline_nll
                ),
                "scored_tokens": sum(row["response_tokens"] for row in history),
            }
            outcome["report"] = str(
                opd.export_report(
                    state["root"],
                    arm_directory,
                    {**result, "prefix_source": source},
                    report_name="report_matched_"
                    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                )
            )
            summary["arms"][arm] = outcome
            write_json(directory / "comparison.json", summary)
            if result["status"] == "walltime_paused":
                raise WalltimePause("Matched prefix comparison saved its last optimizer boundary.")
    except WalltimePause:
        summary["status"] = "walltime_paused"
    else:
        summary["status"] = (
            "completed"
            if all(row["status"] == "completed" for row in summary["arms"].values())
            else "review_required"
        )
        if summary["status"] == "completed":
            evaluations = [
                json.loads(
                    (
                        directory
                        / arm
                        / f"{arm}_boundary_{config.optimizer_steps:04d}_validation.json"
                    ).read_text()
                )
                for arm in arms
            ]
            summary["paired_strict_accuracy"] = opd.paired_accuracy_difference(*evaluations)
    finally:
        del teacher
        opd.release_cuda_memory()
    write_json(directory / "comparison.json", summary)
    return summary
