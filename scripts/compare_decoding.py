"""Compare greedy and nucleus decoding on the November 28 pilot's frozen checkpoints."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.opd import release_cuda_memory  # noqa: E402
from src.opd_experiment import SlurmBudget, evaluate_incrementally  # noqa: E402
from src.pipeline import new_directory, record_runtime  # noqa: E402
from src.profiles import load_profile_student, load_profile_tokenizer  # noqa: E402
from src.repetition_diagnostics import (  # noqa: E402
    default_repetition_paths,
    prepare_repetition_diagnostic,
)
from src.sft import generate_evaluation  # noqa: E402
from src.utils import artifact_directory, sha256_file, write_inventory, write_json  # noqa: E402

SEEDS = (42, 123, 2026)
CHECKPOINTS = ("sft03", "mixed_step12")


def repetition_metrics(row, eos_ids):
    chunks = [
        " ".join(part.split()) for part in re.split(r"(?<=[.!?])\s+|\n+", row["response_text"])
    ]
    counts = Counter(chunk for chunk in chunks if len(chunk.split()) >= 4 and len(chunk) >= 20)
    phrase, count = counts.most_common(1)[0] if counts else ("", 0)
    # Ignore the terminal EOS when measuring repeated text-token four-grams.
    tokens = row["response_token_ids"]
    if tokens[-1] in eos_ids:
        tokens = tokens[:-1]
    grams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return {
        "repeated_phrase": phrase if count > 1 else None,
        "max_phrase_occurrences": count,
        "repeats_phrase_three_times": count >= 3,
        "duplicate_fourgram_fraction": 1 - len(set(grams)) / len(grams) if grams else 0.0,
    }


def prepare(report_path, paths):
    available = {name: path for name, path in paths.items() if path.exists()}
    prepared = prepare_repetition_diagnostic(ROOT, report_path, available, study="amarel-mixed")
    report = prepared["report"]
    archived = {
        "sft03": json.loads((report / "starting_sft_validation.json").read_text())["rows"],
        "mixed_step12": json.loads(
            (report / "pilot_lr_1e-06/on_policy_boundary_0012_validation.json").read_text()
        )["rows"],
    }
    experiment = json.loads((report / "experiment.json").read_text())
    groups = {
        "nov28_newly_capped": sorted(
            case["example_id"] for case in prepared["cases"] if "mixed_step12" in case["responses"]
        ),
        "colab_teacher_probe": sorted(
            case["example_id"]
            for case in json.loads(
                (
                    ROOT
                    / "notebooks/assets/04_on_policy_distillation/recorded_qwen38_pilots"
                    / "repetition_selection.json"
                ).read_text()
            )
        ),
    }
    selected_ids = set().union(*groups.values())
    if len(groups["colab_teacher_probe"]) != 6 or len(groups["nov28_newly_capped"]) != 14:
        raise ValueError("The archived question selections changed.")
    selected = [row for row in archived["sft03"] if row["example_id"] in selected_ids]
    if {row["example_id"] for row in selected} != selected_ids:
        raise ValueError("Every selected question must be in the November 28 validation split.")
    policy = experiment["protocol"]["generation_config"]
    policies = {
        "greedy": policy,
        "top_p": {**policy, "do_sample": True, "top_p": 0.95, "top_k": 0, "temperature": 1.0},
    }
    if policy["do_sample"] or policy["eos_token_id"] != prepared["profile"]["eos_token_ids"]:
        raise ValueError("The saved greedy policy or stopping tokens changed.")
    return prepared, groups, selected, policies, archived


def summarize(rows):
    return {
        "generations": len(rows),
        **{
            key: sum(row[key] for row in rows)
            for key in (
                "repeats_phrase_three_times",
                "ended_with_eos",
                "hit_token_limit",
                "strict_correct",
                "prose_correct",
            )
        },
        "mean_duplicate_fourgram_fraction": sum(row["duplicate_fourgram_fraction"] for row in rows)
        / len(rows),
        "max_phrase_occurrences": max(row["max_phrase_occurrences"] for row in rows),
        "mean_response_tokens": sum(row["response_length"] for row in rows) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sft-checkpoint", type=Path)
    parser.add_argument("--step12-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="Reuse this directory to resume.")
    parser.add_argument("--gpu", action="store_true", help="Generate with both saved students.")
    args = parser.parse_args()
    default_report, paths = default_repetition_paths(ROOT, study="amarel-mixed")
    paths = {
        "sft03": args.sft_checkpoint or paths["sft03"],
        "mixed_step12": args.step12_checkpoint or paths["mixed_step12"],
    }
    prepared, groups, examples, policies, archived = prepare(args.report or default_report, paths)
    print({name: len(ids) for name, ids in groups.items()}, flush=True)
    print(
        f"{len(examples)} unique validation prompts, saved {policies['greedy']['max_new_tokens']}-token limit.",
        flush=True,
    )
    if not args.gpu:
        return

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use an allocated BF16 CUDA GPU for this comparison.")
    if not all(path.exists() for path in paths.values()):
        raise FileNotFoundError("Both recorded student checkpoints are required.")
    directory = args.output or new_directory(ROOT, "nov28_decoding")
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    record_runtime(directory, device)
    profile = prepared["profile"]
    tokenizer = load_profile_tokenizer(profile)
    for row in examples:
        if tokenizer.encode(row["prompt"], add_special_tokens=False) != row["prompt_token_ids"]:
            raise ValueError(f"Saved prompt IDs changed for {row['example_id']}.")
    design = {
        "validation_groups": groups,
        "policies": policies,
        "sampling_seeds": SEEDS,
        "source_report_inventory_sha256": prepared["source_report_inventory_sha256"],
        "checkpoint_inventories": {key: prepared["checkpoint_inventories"][key] for key in paths},
        "script_sha256": sha256_file(Path(__file__)),
        "runtime": json.loads((directory / "runtime.json").read_text()),
    }
    # The allocation ID can change on resume. Hardware, software, and data stay pinned.
    design["runtime"].pop("slurm_job_id", None)
    write_json(directory / "design.json", design)
    budget = SlurmBudget.from_environment()
    rows = []
    for name in CHECKPOINTS:
        budget.require_time()
        path = artifact_directory(paths[name], ROOT / ".cache/decoding_checkpoints")
        model = load_profile_student(profile, device, path).requires_grad_(False).eval()
        saved = {row["example_id"]: row["response_token_ids"] for row in archived[name]}
        try:
            for mode, seed in [("greedy", None), *(("top_p", seed) for seed in SEEDS)]:
                label = f"{name}_{mode}" if seed is None else f"{name}_{mode}_{seed}"

                def generate(*positional, **keywords):
                    if seed is not None:
                        # Reseed each answer so an interrupted run can resume exactly.
                        torch.manual_seed(seed)
                    return generate_evaluation(*positional, **keywords, allow_sampling=True)

                result = evaluate_incrementally(
                    model,
                    tokenizer,
                    examples,
                    policies[mode],
                    device,
                    torch.bfloat16,
                    path=directory / f"{label}.json",
                    identity={**design, "checkpoint": name, "mode": mode, "seed": seed},
                    budget=budget,
                    generator=generate,
                )
                for row, score in zip(result["rows"], result["annotations"], strict=True):
                    rows.append(
                        {
                            **row,
                            **repetition_metrics(row, profile["eos_token_ids"]),
                            "checkpoint": name,
                            "mode": mode,
                            "seed": seed,
                            "strict_correct": score["strict_correct"],
                            "prose_correct": score["prose_correct"],
                            "archived_greedy_exact_match": row["response_token_ids"]
                            == saved[row["example_id"]]
                            if mode == "greedy"
                            else None,
                        }
                    )
        finally:
            del model
            release_cuda_memory()
    write_json(directory / "responses.json", rows)
    summary = {}
    for group, ids in groups.items():
        summary[group] = {}
        for name in CHECKPOINTS:
            cells = {}
            for mode in policies:
                cell = [
                    r
                    for r in rows
                    if r["checkpoint"] == name and r["mode"] == mode and r["example_id"] in ids
                ]
                expected = len(ids) * (1 if mode == "greedy" else len(SEEDS))
                if len(cell) != expected:
                    raise ValueError("A decoding condition is missing answers.")
                cells[mode] = summarize(cell)
                if mode == "greedy":
                    cells[mode]["archived_exact_matches"] = sum(
                        r["archived_greedy_exact_match"] for r in cell
                    )
                else:
                    cells[mode]["by_seed"] = {
                        str(seed): summarize([r for r in cell if r["seed"] == seed])
                        for seed in SEEDS
                    }
            summary[group][name] = cells
    write_json(directory / "summary.json", summary)
    write_inventory(directory)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
