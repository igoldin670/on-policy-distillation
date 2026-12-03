"""Distillation losses, checkpoint verification, and report packaging."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.logprobs import response_prediction_logits
from src.opd_loss import forward_kl_loss
from src.sft import collate_examples, precision_context, response_loss_sum
from src.utils import (
    artifact_directory,
    copy_experiment_source,
    export_source_root,
    verified_zip,
    verify_inventory,
    write_inventory,
    write_json,
)

TEACHER_ID = "Qwen/Qwen3-32B"
TEACHER_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
TEACHER_WEIGHT_BYTES = 65_535_751_214
STABLE_REFERENCE_KL_WEIGHT = 1.0


@dataclass(frozen=True)
class OPDConfig:
    seed: int = 42
    train_examples: int = 1024
    test_examples: int = 256
    accumulation_steps: int = 8
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.1
    validation_interval: int = 32
    checkpoint_interval: int = 32
    max_prompt_length: int = 512
    max_response_length: int = 256
    max_sequence_length: int = 1024
    teacher_temperature: float = 0.1
    kl_chunk_size: int = 16
    diagnostic_examples: int = 8
    teacher_context: str = "qwen3_nonthinking_v1"
    eos_loss_mode: str = "raw_token"
    eos_token_ids: tuple[int, ...] = (151643, 151645)
    pilot_updates: int = 32
    pilot_check_interval: int = 8
    cap_window_responses: int = 32
    cap_pause_fraction: float = 0.75
    nll_warning_ratio: float = 1.25

    def __post_init__(self):
        for name in (
            "train_examples",
            "test_examples",
            "accumulation_steps",
            "validation_interval",
            "checkpoint_interval",
            "max_prompt_length",
            "max_response_length",
            "max_sequence_length",
            "kl_chunk_size",
            "diagnostic_examples",
            "pilot_updates",
            "pilot_check_interval",
            "cap_window_responses",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.max_prompt_length + self.max_response_length > self.max_sequence_length:
            raise ValueError("Prompt + rollout limits exceed the complete-sequence budget.")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("Warmup fraction must be in [0, 1).")
        for name in ("learning_rate", "max_grad_norm", "teacher_temperature"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative.")
        if self.teacher_context not in {"qwen3_nonthinking_v1", "qwen3_5_nonthinking_v1"}:
            raise ValueError("The corrected experiment requires the non-thinking teacher context.")
        if self.eos_loss_mode not in {"raw_token", "semantic_stop"}:
            raise ValueError("Choose raw_token or semantic_stop EOS loss.")
        if (
            len(self.eos_token_ids) < 2
            or len(set(self.eos_token_ids)) != len(self.eos_token_ids)
            or any(type(token_id) is not int or token_id < 0 for token_id in self.eos_token_ids)
        ):
            raise ValueError("The EOS interpretation requires distinct nonnegative token IDs.")
        if not 0 < self.cap_pause_fraction <= 1:
            raise ValueError("Cap pause fraction must be in (0, 1].")
        if not math.isfinite(self.nll_warning_ratio) or self.nll_warning_ratio <= 1:
            raise ValueError("The NLL warning ratio must exceed one.")

    @property
    def optimizer_steps(self):
        return math.ceil(self.train_examples / self.accumulation_steps)


def seed_everything(seed: int):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # This reduces a source of numerical variation; cross-hardware bitwise
    # reproducibility is still not promised by PyTorch/CUDA.
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False


def load_sft_report(path: Path, cache: Path) -> tuple[Path, dict]:
    from src.evaluation import rescore_response_rows

    directory = artifact_directory(path, cache, max_bytes=64 * 2**20)
    verify_inventory(directory)

    def read(name):
        return json.loads((directory / name).read_text())

    manifest, protocol, splits = (
        read("manifest.json"),
        read("protocol.json"),
        read("data_splits.json"),
    )
    if manifest.get("status") != "completed" or manifest.get("method") != "reference_solution_sft":
        raise ValueError("04 requires a completed Notebook 03 SFT report.")
    if (
        manifest["student_model_id"] != protocol["student_model_id"]
        or manifest["student_revision"] != protocol["student_revision"]
    ):
        raise ValueError("SFT model identity differs between manifest and protocol.")
    if not manifest.get("checkpoint_reload_verified"):
        raise ValueError("The SFT report does not record a verified saved checkpoint.")
    names = ["before_validation", "after_validation"]
    if manifest.get("schema_version", 1) == 1 or manifest.get("final_test_status") == "completed":
        names.append("final_test")
    elif manifest.get("final_test_status") != "deferred":
        raise ValueError("The SFT report must explicitly record deferred test evaluation.")
    for name in names:
        evaluation = read(name + ".json")
        _, scores = rescore_response_rows(evaluation["rows"])
        if scores != evaluation["scores"]:
            raise ValueError(f"SFT saved metrics do not reproduce: {name}")
    return directory, {
        "manifest": manifest,
        "protocol": protocol,
        "splits": splits,
        "checkpoint_hashes": read("checkpoint_SHA256SUMS.json"),
    }


def resolve_cold_start(root: Path, *, report_path=None, checkpoint_path=None):
    """Use explicit folder/ZIP paths, or the newest complete 03 runtime directory."""
    root = Path(root)
    if report_path is None and checkpoint_path is None:
        candidates = sorted((root / "results").glob("sft_cold_start_*"), reverse=True)
        match = next(
            (
                p
                for p in candidates
                if (p / "report/manifest.json").is_file()
                and (p / "checkpoint/model.safetensors").is_file()
            ),
            None,
        )
        if match is not None:
            report_path, checkpoint_path = match / "report", match / "checkpoint"
    if report_path is None or checkpoint_path is None:
        raise FileNotFoundError(
            "Set SFT_REPORT_PATH and SFT_CHECKPOINT_PATH to server-side folders or ZIPs. "
            "report.zip contains evidence, not weights. Upload checkpoint.zip if the old Colab runtime is gone."
        )
    report_directory, evidence = load_sft_report(Path(report_path), root / ".cache/opd-inputs")
    checkpoint_directory = artifact_directory(Path(checkpoint_path), root / ".cache/opd-inputs")
    verify_inventory(checkpoint_directory, evidence["checkpoint_hashes"])
    model_config = json.loads((checkpoint_directory / "config.json").read_text())
    if model_config.get("model_type") != "qwen3":
        raise ValueError("Expected the saved Qwen3 student, not a substituted checkpoint.")
    return report_directory, checkpoint_directory, evidence


def teacher_memory_limits(device="cuda:0"):
    """Reserve student/working memory before planning frozen BF16 teacher layers.

    GPU IDs are SLURM/CUDA-visible logical IDs. Never change CUDA_VISIBLE_DEVICES.
    Budgets estimate weight placement only; the smoke test must measure execution.
    """
    import torch

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires an allocated CUDA GPU. Use inspect mode on CPU.")
    primary = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(primary)
    if total >= 75 * 2**30 and free >= 73 * 2**30:
        return {primary: free - 12 * 2**30}
    if primary != 0 or torch.cuda.device_count() != 2:
        raise RuntimeError("Use one almost-empty 80GB GPU or two almost-empty 40GB GPUs.")
    memory = [torch.cuda.mem_get_info(index) for index in range(2)]
    if any(total < 38 * 2**30 or free < 37.5 * 2**30 for free, total in memory):
        raise RuntimeError(
            "Two-GPU mode needs two almost-empty 40GB GPUs. "
            "Restart kernels holding models and inspect nvidia-smi inside the allocation."
        )
    # GPU 0 also holds the FP32 student, gradients, Adam states, and KL workspace.
    # GPU 1 holds more teacher layers. The cards' memory remains separate.
    return {0: memory[0][0] - 12 * 2**30, 1: memory[1][0] - 3 * 2**30}


def plan_teacher_device_map(model_config, memory_limits):
    """Plan with empty tensors, before downloading or allocating teacher weights."""
    import torch
    from accelerate import infer_auto_device_map, init_empty_weights
    from transformers import AutoModelForCausalLM

    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(model_config)
        skeleton.tie_weights()
    device_map = infer_auto_device_map(
        skeleton,
        max_memory=memory_limits,
        no_split_module_classes=skeleton._no_split_modules,
        dtype=torch.bfloat16,
    )
    if not set(device_map.values()).issubset(memory_limits):
        raise RuntimeError(
            "BF16 teacher layers do not fit the reserved GPU weight budgets. "
            "CPU/disk offload was rejected. No teacher weights were loaded."
        )
    return device_map


def cuda_preflight(root: Path) -> dict:
    """Check the one-80GB/two-40GB layouts, BF16 support, and artifact storage."""
    import torch

    memory_limits = teacher_memory_limits()
    gpus = []
    for index in memory_limits:
        free, total = torch.cuda.mem_get_info(index)
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("The fixed teacher recipe requires BF16 on every used GPU.")
        gpus.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_gib": total / 2**30,
                "free_gib": free / 2**30,
                "teacher_weight_budget_gib": memory_limits[index] / 2**30,
            }
        )
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    blobs = cache / "hub/models--Qwen--Qwen3-32B/blobs"
    cached_bytes = sum(p.stat().st_size for p in blobs.glob("*") if p.is_file())
    required_disk = max(0, TEACHER_WEIGHT_BYTES - cached_bytes) + 40 * 2**30
    disk_free = shutil.disk_usage(root).free
    if disk_free < required_disk:
        raise RuntimeError(
            f"Need about {required_disk / 2**30:.0f} GiB free disk for teacher/cache/exports; have {disk_free / 2**30:.0f}."
        )
    return {
        "kernel_pid": os.getpid(),
        "gpu": gpus[0]["name"],
        "gpu_total_gib": gpus[0]["total_gib"],
        "gpu_free_gib_at_start": gpus[0]["free_gib"],
        "gpus": gpus,
        "teacher_layout": "single_gpu" if len(gpus) == 1 else "two_gpu_bf16",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "bf16_supported": True,
        "disk_free_gib_at_start": disk_free / 2**30,
        "memory_estimate_is_not_an_execution_guarantee": True,
    }


def load_student(checkpoint_directory: Path, device):
    import torch
    from transformers import AutoModelForCausalLM

    student = AutoModelForCausalLM.from_pretrained(
        checkpoint_directory,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    student.config.use_cache = False
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if getattr(student.config, "attention_dropout", 0.0) != 0.0:
        raise ValueError("This recipe assumes dropout-free sampling/scoring consistency.")
    assert all(p.dtype == torch.float32 and p.requires_grad for p in student.parameters())
    return student.train()


def load_teacher(device):
    """Frozen inference can span GPUs; the trainable student stays on GPU 0."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    memory_limits = teacher_memory_limits(device)
    model_config = AutoConfig.from_pretrained(TEACHER_ID, revision=TEACHER_REVISION, token=False)
    device_map = plan_teacher_device_map(model_config, memory_limits)
    print(f"Kernel PID {os.getpid()}: frozen BF16 teacher device map {device_map}", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        revision=TEACHER_REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    teacher.requires_grad_(False).eval()
    teacher.config.use_cache = False
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    return teacher


def trajectory_tensors(trajectory, device, *, context="student"):
    import torch

    prompt, response = trajectory["prompt_token_ids"], trajectory["response_token_ids"]
    if not prompt or not response or trajectory["complete_sequence_ids"] != prompt + response:
        raise ValueError("Trajectory must preserve its exact prompt and sampled response IDs.")
    if trajectory["prompt_length"] != len(prompt) or trajectory["response_length"] != len(response):
        raise ValueError("Trajectory length metadata differs from its token IDs.")
    if context == "teacher":
        prompt = trajectory.get("teacher_prompt_token_ids")
        if not prompt or trajectory.get("teacher_prompt_length") != len(prompt):
            raise ValueError(
                "Missing verified teacher context. Legacy raw-prompt rollouts need a new run."
            )
    elif context != "student":
        raise ValueError("Context must be student or teacher.")
    ids = torch.tensor([prompt + response], dtype=torch.long, device=device)
    return ids, torch.ones_like(ids)


def frozen_response_logits(model, sequence_ids, attention_mask, prompt_length, device, dtype):
    """Return detached response scores and release the full sequence tensor."""
    import torch

    with torch.no_grad(), precision_context(device, dtype):
        logits = model(
            input_ids=sequence_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        return (
            response_prediction_logits(logits, sequence_ids, prompt_length)
            .to(device, copy=True)
            .contiguous()
        )


def trajectory_response_logits(student, teacher, trajectory, device, dtype, config):
    """Model-specific prompts, followed by identical sampled response IDs/prefixes."""
    import torch

    complete_sequence_ids, attention_mask = trajectory_tensors(trajectory, device)
    prompt_length = trajectory["prompt_length"]
    teacher_sequence_ids, teacher_attention_mask = trajectory_tensors(
        trajectory, device, context="teacher"
    )
    teacher_prompt_length = trajectory["teacher_prompt_length"]
    if (
        max(complete_sequence_ids.shape[1], teacher_sequence_ids.shape[1])
        > config.max_sequence_length
    ):
        raise ValueError("A student or teacher sequence exceeds the configured budget.")
    if not torch.equal(
        complete_sequence_ids[:, prompt_length:], teacher_sequence_ids[:, teacher_prompt_length:]
    ):
        raise ValueError("Teacher and student response tokens differ.")
    teacher.eval()
    teacher_response_logits = frozen_response_logits(
        teacher, teacher_sequence_ids, teacher_attention_mask, teacher_prompt_length, device, dtype
    )
    with precision_context(device, dtype):
        student_logits = student(
            input_ids=complete_sequence_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        student_response_logits = response_prediction_logits(
            student_logits, complete_sequence_ids, prompt_length
        )
    return student_response_logits, teacher_response_logits


def trajectory_kl(student, teacher, trajectory, device, dtype, config):
    student_logits, teacher_logits = trajectory_response_logits(
        student, teacher, trajectory, device, dtype, config
    )
    return _response_teacher_kl(student_logits, teacher_logits, config)


def _response_teacher_kl(student_logits, teacher_logits, config):
    return forward_kl_loss(
        student_logits,
        teacher_logits,
        teacher_temperature=config.teacher_temperature,
        chunk_size=config.kl_chunk_size,
        eos_token_ids=config.eos_token_ids if config.eos_loss_mode == "semantic_stop" else None,
    )


def backward_opd_group(
    student,
    teacher,
    trajectories,
    device,
    dtype,
    config,
    scaler,
    policy_step,
    *,
    before_trajectory=None,
    worked_ce_weight=0.0,
):
    """Mean of response means: long responses do not outweigh short responses."""
    import torch

    if not trajectories or any(t["policy_step"] != policy_step for t in trajectories):
        raise ValueError("Rollouts must come from the current, unchanged student policy.")
    if not 0 <= worked_ce_weight < 1:
        raise ValueError("Worked-solution cross-entropy weight must be in [0, 1).")
    if worked_ce_weight and any(
        row.get("sampling_source") != "reference"
        or not row["response_token_ids"]
        or row["response_token_ids"][-1] not in config.eos_token_ids
        for row in trajectories
    ):
        raise ValueError("The blended loss needs fixed worked solutions with a real end token.")
    total_loss = total_kl = total_ce = 0.0
    for trajectory in trajectories:
        if before_trajectory is not None:
            before_trajectory()
        if worked_ce_weight:
            student_logits, teacher_logits = trajectory_response_logits(
                student, teacher, trajectory, device, dtype, config
            )
            kl = _response_teacher_kl(student_logits, teacher_logits, config)
            # These logits already predict the following response token. Include
            # the saved ending ID in CE and keep EOS grouping in the teacher KL.
            targets = torch.tensor(trajectory["response_token_ids"], device=device)
            ce = torch.nn.functional.cross_entropy(student_logits[0].float(), targets)
            if not torch.isfinite(ce):
                raise FloatingPointError("Worked-solution cross-entropy is not finite.")
            loss = worked_ce_weight * ce + (1 - worked_ce_weight) * kl
            total_ce += float(ce.detach())
            total_kl += float(kl.detach())
            del student_logits, teacher_logits, ce, kl
        else:
            loss = trajectory_kl(student, teacher, trajectory, device, dtype, config)
        scaler.scale(loss / len(trajectories)).backward()
        total_loss += float(loss.detach())
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("The frozen teacher accumulated a gradient.")
    metrics = {
        "loss": total_loss / len(trajectories),
        "response_tokens": sum(t["response_length"] for t in trajectories),
        "response_lengths": [t["response_length"] for t in trajectories],
        "response_limit_flags": [t["hit_token_limit"] for t in trajectories],
        "eos_stops": sum(t["ended_with_eos"] for t in trajectories),
        "examples": len(trajectories),
        "token_limit_stops": sum(t["hit_token_limit"] for t in trajectories),
    }
    if worked_ce_weight:
        metrics.update(
            worked_cross_entropy=total_ce / len(trajectories),
            teacher_kl=total_kl / len(trajectories),
        )
    return metrics


def reference_kl_loss(student_logits, reference_logits, chunk_size):
    """Mean KL(current student || frozen start) over aligned response positions."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if (
        student_logits.ndim != 3
        or student_logits.shape[0] != 1
        or student_logits.shape != reference_logits.shape
        or student_logits.shape[1] == 0
    ):
        raise ValueError("Reference KL needs identical nonempty [1, response, vocabulary] logits.")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Reference KL chunk size must be a positive integer.")

    def chunk_sum(current, starting):
        log_p = current.float().log_softmax(-1)
        log_p0 = starting.float().log_softmax(-1)
        return (log_p.exp() * (log_p - log_p0)).sum()

    loss_sum = student_logits.new_zeros((), dtype=torch.float32)
    for current, starting in zip(
        student_logits.split(chunk_size, dim=1),
        reference_logits.detach().split(chunk_size, dim=1),
        strict=True,
    ):
        loss_sum = loss_sum + checkpoint(chunk_sum, current, starting, use_reentrant=False)
    loss = loss_sum / student_logits.shape[1]
    if not torch.isfinite(loss) or float(loss.detach()) < -1e-5:
        raise FloatingPointError("Invalid reference KL; the update must stop.")
    return loss


def backward_stable_group(
    student,
    teacher,
    reference,
    sampled,
    worked,
    device,
    dtype,
    config,
    scaler,
    *,
    policy_step,
    pad_token_id,
    eos_token_id,
    before_trajectory,
):
    """Accumulate one equally weighted sampled/complete-solution update."""
    if not sampled or len(sampled) != len(worked):
        raise ValueError("Stable-OPD needs equal nonempty sampled and worked halves.")
    if any(row["policy_step"] != policy_step for row in sampled):
        raise ValueError("Rollouts must come from the current, unchanged student policy.")
    if (
        student is teacher
        or student is reference
        or teacher is reference
        or any(model.training for model in (teacher, reference))
        or any(
            p.requires_grad or p.grad is not None
            for model in (teacher, reference)
            for p in model.parameters()
        )
    ):
        raise ValueError("Stable-OPD needs separate frozen teacher and starting student models.")
    if eos_token_id not in config.eos_token_ids or any(
        row["input_ids"][-1] != eos_token_id or row["labels"][-1] != eos_token_id for row in worked
    ):
        raise ValueError("Each worked solution must supervise the genuine end token.")

    denominator = len(sampled) + len(worked)
    teacher_total = reference_total = supervised_total = 0.0
    for trajectory in sampled:
        before_trajectory()
        ids, mask = trajectory_tensors(trajectory, device)
        if ids.shape[1] > config.max_sequence_length:
            raise ValueError("Frozen student sequence exceeds the configured budget.")
        starting_logits = frozen_response_logits(
            reference, ids, mask, trajectory["prompt_length"], device, dtype
        )
        current_logits, teacher_logits = trajectory_response_logits(
            student, teacher, trajectory, device, dtype, config
        )
        teacher_loss = forward_kl_loss(
            current_logits,
            teacher_logits,
            teacher_temperature=config.teacher_temperature,
            chunk_size=config.kl_chunk_size,
            eos_token_ids=config.eos_token_ids,
        )
        drift_loss = reference_kl_loss(current_logits, starting_logits, config.kl_chunk_size)
        scaler.scale(
            (teacher_loss + STABLE_REFERENCE_KL_WEIGHT * drift_loss) / denominator
        ).backward()
        teacher_total += float(teacher_loss.detach())
        reference_total += float(drift_loss.detach())
        del current_logits, teacher_logits, starting_logits, teacher_loss, drift_loss

    worked_tokens = []
    for example in worked:
        before_trajectory()
        batch = {
            key: value.to(device)
            for key, value in collate_examples([example], pad_token_id).items()
        }
        with precision_context(device, dtype):
            loss_sum, count = response_loss_sum(student, batch)
        scaler.scale(loss_sum / (count * denominator)).backward()
        supervised_total += float(loss_sum.detach()) / count
        worked_tokens.append(count)

    lengths = [row["response_length"] for row in sampled] + worked_tokens
    flags = [row["hit_token_limit"] for row in sampled]
    return {
        "loss": (teacher_total + STABLE_REFERENCE_KL_WEIGHT * reference_total + supervised_total)
        / denominator,
        "teacher_kl": teacher_total / len(sampled),
        "reference_kl": reference_total / len(sampled),
        "supervised_ce": supervised_total / len(worked),
        "response_tokens": sum(lengths),
        "response_lengths": lengths,
        "examples": denominator,
        "student_responses": len(sampled),
        "reference_responses": len(worked),
        "recovery_examples": sum("recovery_prefix_tokens" in example for example in worked),
        "response_limit_flags": flags,
        "token_limit_stops": sum(flags),
        "eos_stops": sum(row["ended_with_eos"] for row in sampled),
    }


def training_health(
    history,
    config,
    starting_validation_nll,
    *,
    safety_policy=None,
    baseline_accuracy=None,
    baseline_validation=None,
):
    """Engineering alarms on observed responses, independent of test answers.

    Repeated truncation pauses training. Reference NLL is a separate warning
    because it measures a different objective from the distillation KL.
    """
    if safety_policy is not None:
        from src.training_safety import assess_training_safety

        return assess_training_safety(
            history,
            starting_validation_nll,
            baseline_accuracy,
            safety_policy,
            baseline_validation=baseline_validation,
        )
    flags = [flag for row in history for flag in row.get("response_limit_flags", [])]
    recent = flags[-config.cap_window_responses :]
    pause = len(recent) == config.cap_window_responses and (
        sum(recent) / len(recent) >= config.cap_pause_fraction
    )
    validations = [row for row in history if "validation_reference_nll" in row]
    warnings = []
    if validations and validations[-1]["validation_reference_nll"] > (
        starting_validation_nll * config.nll_warning_ratio
    ):
        warnings.append("Validation reference NLL rose more than the engineering review threshold.")
    if pause:
        warnings.append("Repeated token-limit stops reached the engineering pause threshold.")
    return {"pause": pause, "warnings": warnings, "recent_responses": len(recent)}


def backward_sft_group(student, examples, pad_token_id, device, dtype, scaler):
    """04's control averages response means, unlike 03's pooled-token mean."""
    if not examples:
        raise ValueError("Cannot update on an empty group.")
    total_loss, total_tokens = 0.0, 0
    for example in examples:
        batch = {
            key: value.to(device)
            for key, value in collate_examples([example], pad_token_id).items()
        }
        with precision_context(device, dtype):
            loss_sum, count = response_loss_sum(student, batch)
            response_mean = loss_sum / count
        scaler.scale(response_mean / len(examples)).backward()
        total_loss += float(response_mean.detach())
        total_tokens += count
    return {
        "loss": total_loss / len(examples),
        "response_tokens": total_tokens,
        "examples": len(examples),
        "token_limit_stops": 0,
    }


def optimizer_update(student, optimizer, scheduler, scaler, max_grad_norm):
    import torch

    scaler.unscale_(optimizer)
    # Non-finite gradients stop the run before either optimizer or scheduler moves.
    grad_norm = torch.nn.utils.clip_grad_norm_(
        student.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    learning_rate = optimizer.param_groups[0]["lr"]
    scaler.step(optimizer)
    from src.training_safety import assert_finite_parameters

    assert_finite_parameters(student)
    scaler.update()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return {"grad_norm_before_clipping": float(grad_norm), "learning_rate": learning_rate}


def fixed_trajectory_diagnostics(student, teacher, trajectories, device, dtype, config):
    """Report both objectives on the same frozen prefixes for either training arm."""
    import torch

    if not trajectories:
        raise ValueError("Fixed-prefix diagnostics require at least one trajectory.")
    was_training = student.training
    student.eval()
    rows = []
    try:
        with torch.no_grad():
            for trajectory in trajectories:
                student_logits, teacher_logits = trajectory_response_logits(
                    student, teacher, trajectory, device, dtype, config
                )
                losses = {
                    mode: float(
                        forward_kl_loss(
                            student_logits,
                            teacher_logits,
                            teacher_temperature=config.teacher_temperature,
                            chunk_size=config.kl_chunk_size,
                            eos_token_ids=config.eos_token_ids if mode == "semantic_stop" else None,
                        )
                    )
                    for mode in ("raw_token", "semantic_stop")
                }
                rows.append(
                    {
                        "example_id": trajectory["example_id"],
                        "response_tokens": trajectory["response_length"],
                        "forward_kl_nats": losses[config.eos_loss_mode],
                        "raw_token_kl_nats": losses["raw_token"],
                        "semantic_stop_kl_nats": losses["semantic_stop"],
                    }
                )
    finally:
        student.train(was_training)
    return {
        "mean_forward_kl_nats": sum(r["forward_kl_nats"] for r in rows) / len(rows),
        "mean_raw_token_kl_nats": sum(r["raw_token_kl_nats"] for r in rows) / len(rows),
        "mean_semantic_stop_kl_nats": sum(r["semantic_stop_kl_nats"] for r in rows) / len(rows),
        "rows": rows,
    }


def experiment_signature(
    config,
    protocol,
    splits,
    checkpoint_hashes,
    evaluation_policy,
    code_hashes=None,
    *,
    model_profile=None,
    student_responses_per_update=None,
    objective=None,
):
    import hashlib

    specification = {
        "configuration": asdict(config),
        "protocol": protocol,
        "splits": splits,
        "starting_checkpoint_hashes": checkpoint_hashes,
        "evaluation_policy": evaluation_policy,
        "code_hashes": code_hashes or {},
        "teacher_id": model_profile["teacher_model_id"] if model_profile else TEACHER_ID,
        "teacher_revision": model_profile["teacher_revision"]
        if model_profile
        else TEACHER_REVISION,
    }
    if model_profile is not None:
        specification["model_profile"] = model_profile
    if student_responses_per_update is not None:
        specification["student_responses_per_update"] = student_responses_per_update
    if objective is not None:
        specification["objective"] = objective
    return hashlib.sha256(
        json.dumps(specification, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _cpu_tree(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def save_resume(
    directory,
    student,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    *,
    arm,
    step,
    signature,
    history,
    config=None,
    training_safety_policy=None,
):
    """Save only at an optimizer boundary. Keep the two most recent OWNED snapshots."""
    import torch

    from src.sft import save_checkpoint

    parent = Path(directory) / "resume" / arm
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"step_{step:04d}"
    if destination.exists():
        raise FileExistsError(f"Resume snapshot already exists: {destination}")
    # An interrupted write never becomes an eligible resume boundary. Unique
    # staging names also avoid blocking recovery after a hard kernel disconnect.
    with tempfile.TemporaryDirectory(
        prefix=f".step_{step:04d}-", suffix=".incomplete", dir=parent
    ) as temporary:
        staging = Path(temporary)
        save_checkpoint(student, tokenizer, staging / "student")
        state = {
            "optimizer": _cpu_tree(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        torch.save(state, staging / "training_state.pt")
        write_json(
            staging / "resume.json",
            {
                "arm": arm,
                "completed_steps": step,
                "signature": signature,
                "history": history,
                "optimizer_boundary": True,
                "configuration": asdict(config) if config is not None else None,
                "training_safety_policy": asdict(training_safety_policy)
                if training_safety_policy is not None
                else None,
            },
        )
        write_inventory(staging)
        staging.rename(destination)
    # Only directories with this run's signature and arm are eligible for pruning.
    owned = []
    for candidate in sorted(parent.glob("step_*")):
        record = candidate / "resume.json"
        if record.is_file():
            metadata = json.loads(record.read_text())
            if metadata.get("signature") == signature and metadata.get("arm") == arm:
                owned.append(candidate)
    from src.training_safety import protected_checkpoint

    protected = protected_checkpoint(directory, signature)
    for candidate in owned[:-2]:
        if candidate.resolve() != protected:
            shutil.rmtree(candidate)
    return destination


def read_resume(path, *, arm, signature):
    path = Path(path)
    verify_inventory(path)
    metadata = json.loads((path / "resume.json").read_text())
    if (
        metadata.get("arm") != arm
        or metadata.get("signature") != signature
        or not metadata.get("optimizer_boundary")
    ):
        raise ValueError("Resume arm/protocol/starting checkpoint differs from this experiment.")
    step = metadata.get("completed_steps")
    history = metadata.get("history", [])
    if (
        type(step) is not int
        or step < 1
        or [row.get("step") for row in history] != list(range(1, step + 1))
    ):
        raise ValueError("Resume history is inconsistent with its completed optimizer steps.")
    return metadata


def restore_training_state(path, optimizer, scheduler, scaler):
    import torch

    # These are our own checksummed state dictionaries. weights_only avoids
    # loading executable objects from a pickle checkpoint.
    state = torch.load(Path(path) / "training_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        if len(state["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("Resume CUDA device count differs from the saved runtime.")
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def append_trajectories(path, trajectories):
    with Path(path).open("a", encoding="utf-8") as stream:
        for trajectory in trajectories:
            stream.write(json.dumps(trajectory, ensure_ascii=False, allow_nan=False) + "\n")


def truncate_uncommitted_trajectories(path, completed_steps):
    """On resume, discard rollouts from updates newer than the saved boundary."""
    path = Path(path)
    if not path.exists():
        return
    temporary = path.with_suffix(".recovering")
    with path.open() as source, temporary.open("w") as target:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # An interrupted final write is not a completed trajectory.
            if row["policy_step"] < completed_steps:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def validate_trajectory_log(
    path, examples, completed_steps, accumulation_steps, *, student_responses_per_update=None
):
    """Match each logged trajectory to its question, update, and recorded source."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    expected_examples = examples[: completed_steps * accumulation_steps]
    if len(rows) != len(expected_examples):
        raise ValueError("Rollout audit log is incomplete at the saved optimizer boundary.")
    for index, (row, example) in enumerate(zip(rows, expected_examples)):
        prompt = example["input_ids"][: example["prompt_length"]]
        if (
            row["example_id"] != example["example_id"]
            or row["policy_step"] != index // accumulation_steps
        ):
            raise ValueError("Rollout audit log has a stale policy or wrong question order.")
        if (
            row["prompt_token_ids"] != prompt
            or row["complete_sequence_ids"] != prompt + row["response_token_ids"]
        ):
            raise ValueError("Rollout audit log changed a prompt or sampled response.")
        if (
            row.get("teacher_prompt_token_ids") != example.get("teacher_prompt_token_ids")
            or not row.get("teacher_prompt_token_ids")
            or row.get("teacher_prompt_length") != len(row["teacher_prompt_token_ids"])
        ):
            raise ValueError("Rollout audit log changed or omitted the teacher context.")
        if student_responses_per_update is not None:
            reference = index % accumulation_steps >= student_responses_per_update
            source = "reference" if reference else "student"
            if row.get("sampling_source") != source:
                raise ValueError("Rollout audit log changed the assigned response source.")
            if reference and (
                row["response_token_ids"] != example["input_ids"][example["prompt_length"] :]
                or row["hit_token_limit"]
            ):
                raise ValueError("Rollout audit log changed a worked solution.")
    return len(rows)


def paired_accuracy_difference(first, second, *, seed=2026, repetitions=10000):
    """Paired bootstrap over QUESTIONS, not a multi-training-seed confidence claim."""
    import numpy as np

    left = {r["example_id"]: r["strict_correct"] for r in first["annotations"]}
    right = {r["example_id"]: r["strict_correct"] for r in second["annotations"]}
    if len(left) != len(first["annotations"]) or len(right) != len(second["annotations"]):
        raise ValueError("Paired comparisons cannot contain duplicate question IDs.")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Bootstrap repetitions must be a positive integer.")
    if set(left) != set(right) or not left:
        raise ValueError("Paired comparisons require exactly the same question IDs.")
    differences = np.array([int(right[key]) - int(left[key]) for key in sorted(left)], dtype=float)
    generator = np.random.default_rng(seed)
    draws = differences[
        generator.integers(0, len(differences), size=(repetitions, len(differences)))
    ].mean(1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "difference_second_minus_first": float(differences.mean()),
        "paired_bootstrap_95_interval": [float(low), float(high)],
        "questions": len(differences),
        "bootstrap_seed": seed,
        "bootstrap_repetitions": repetitions,
        "scope": "Question-sampling uncertainty conditional on one fixed training seed.",
    }


def release_cuda_memory():
    """Call after deleting model/optimizer references in the notebook's namespace."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def new_run_directory(root):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path(root) / "results" / f"on_policy_distillation_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def export_report(root, directory, manifest, *, report_name="report"):
    """Atomically archive evidence; safely reuse a completed report on re-export."""
    directory, root = Path(directory), Path(root)
    root = export_source_root(root, directory)
    if not report_name or Path(report_name).name != report_name or report_name in {".", ".."}:
        raise ValueError("Report name must be one directory name.")
    report = directory / report_name
    if report.exists():
        verify_inventory(report)
        saved = json.loads((report / "manifest.json").read_text())
        if (
            saved.get("signature") != manifest.get("signature")
            or saved["status"] != manifest["status"]
        ):
            raise FileExistsError("A different experiment's report already exists here.")
        # Rerunning the export cell to request weight ZIPs must not overwrite the
        # completed evidence or fail simply because report.zip already exists.
        return verified_zip(report, directory / f"{report_name}.zip")
    with tempfile.TemporaryDirectory(
        prefix=".report-", suffix=".incomplete", dir=directory
    ) as temporary:
        staging = Path(temporary)
        for pattern in ("*.json", "*.jsonl", "*.png", "*.svg"):
            for source in sorted(directory.glob(pattern)):
                shutil.copyfile(source, staging / source.name)
        # Comparison arms have independent evidence directories. Their model and
        # optimizer tensors remain outside the small report archive.
        comparison = directory / "eos_comparison"
        arm_files = list(comparison.glob("*/*"))
        for name in ("resume.json", "SHA256SUMS.json"):
            arm_files.extend(directory.glob(f"resume/*/step_*/{name}"))
        for child in list(directory.glob("pilot_lr_*")) + [directory / "supervised_kd"]:
            arm_files.extend(child.glob("*"))
            arm_files.extend(child.glob("resume/*/step_*/resume.json"))
            arm_files.extend(child.glob("resume/*/step_*/SHA256SUMS.json"))
        for source in sorted(arm_files):
            if source.is_file() and source.suffix in {".json", ".jsonl"}:
                target = staging / source.relative_to(directory)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        sources = staging / "source"
        sources.mkdir()
        copy_experiment_source(root, sources / "project")
        for source in sorted((root / "src").glob("*.py")):
            shutil.copyfile(source, sources / source.name)
        for name in (
            "requirements-generation.txt",
            "requirements-sft.txt",
            "requirements-opd.txt",
            "requirements-notebook.txt",
        ):
            shutil.copyfile(root / name, sources / name)
        notebook = json.loads((root / "notebooks/04_on_policy_distillation.ipynb").read_text())
        write_json(
            sources / "notebook04_source.json",
            [
                {"cell_type": cell["cell_type"], "source": cell["source"]}
                for cell in notebook["cells"]
            ],
        )
        write_json(
            staging / "manifest.json",
            {
                **manifest,
                "checkpoint_weights_in_report": False,
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        write_inventory(staging)
        verify_inventory(staging)
        staging.rename(report)
    return verified_zip(report, directory / f"{report_name}.zip")
