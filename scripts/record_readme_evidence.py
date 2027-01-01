"""Extract the README's small, response-free data set from the local run archives."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import rescore_response_rows  # noqa: E402

RECORDS = ROOT / "notebooks/assets/04_on_policy_distillation"


def main():
    hashes = {}

    def read(path, member):
        source = ROOT / path
        if source.is_dir():
            manifest = source / "SHA256SUMS.json"
            hashes[str(manifest.relative_to(ROOT))] = hashlib.sha256(
                manifest.read_bytes()
            ).hexdigest()
            data = (source / member).read_bytes()
            inventory = json.loads(manifest.read_bytes())
        else:
            hashes[path] = hashlib.sha256(source.read_bytes()).hexdigest()
            with ZipFile(source) as report:
                inventory = json.loads(report.read("SHA256SUMS.json"))
                data = report.read(member)
        if hashlib.sha256(data).hexdigest() != inventory[member]:
            raise ValueError(f"Checksum failed for {path}/{member}")
        return json.loads(data)

    mixed = json.loads((RECORDS / "recorded_mixed_prefix.json").read_text())
    pilot = f"results/{mixed['run']}/{mixed['source_report']['file']}"
    boundary = "pilot_lr_1e-06/on_policy_boundary_{:04d}_validation.json"
    colab = (
        "artifacts/qwen38/gkd_qwen38_20261117T165605246021Z/report_stage_20261117T190758314557Z.zip"
    )
    sources = {
        "original": (
            "artifacts/qwen38/colab_backups_20261117/qwen38_03_report.zip",
            "before_validation.json",
        ),
        "supervised": (pilot, "starting_sft_validation.json"),
        **{f"update_{n}": (pilot, boundary.format(n)) for n in (4, 8, 12)},
        "teacher": (
            "results/teacher_benchmark_amarel_64639884/report.zip",
            "teacher_validation.json",
        ),
        "temperature": (
            "artifacts/qwen38/amarel_temperature_pilot_20261119/report_stage_20261119T183357373777Z.zip",
            boundary.format(8),
        ),
        "colab_1e-06": (colab, boundary.format(14)),
        "colab_5e-06": (colab, boundary.replace("1e-06", "5e-06").format(9)),
        "fixed": (
            "results/matched_prefix_amarel_64641154/supervised_kd/report_matched_20261202T045502524935Z.zip",
            "supervised_kd_boundary_0008_validation.json",
        ),
        "sampled": (
            "results/matched_prefix_amarel_64641154/on_policy/report_matched_20261202T050948058725Z.zip",
            "on_policy_boundary_0007_validation.json",
        ),
    }
    outcomes = {}
    formatted = {}
    examples = {}
    example = "gsm8k/train/3370"
    questions = None
    for stage, (path, member) in sources.items():
        report = read(path, member)
        rows = report["rows"]
        identity = {r["example_id"]: (r["question"], r["expected_answer"]) for r in rows}
        if questions is None:
            questions = identity
        if len(identity) != 64 or questions != identity:
            raise ValueError(f"Different validation set at {stage}")
        scored, _ = rescore_response_rows(rows)
        formatted[stage] = sum(score["strict_answer"] is not None for score in scored)
        outcomes[stage] = {}
        for row, score in zip(rows, scored, strict=True):
            key = row["example_id"]
            if score["strict_correct"] and row["hit_token_limit"]:
                raise ValueError(f"Overlapping outcomes for {key}")
            outcomes[stage][key] = (
                "right"
                if score["strict_correct"]
                else "limit"
                if row["hit_token_limit"]
                else "wrong"
            )
            if key == example:
                examples[stage] = row

    start, end = examples["supervised"], examples["update_12"]
    lines = end["response_text"].splitlines()
    repeated = max(lines, key=lines.count)
    watermelon = dict(
        example_id=example,
        expected=start["expected_answer"],
        ending=start["response_text"].splitlines()[-2:],
        repeated=repeated,
        occurrences=lines.count(repeated),
        last_fragment=lines[-1],
        lengths=[start["response_length"], end["response_length"]],
    )

    decoding = {}
    new = {
        k
        for k, s in outcomes["supervised"].items()
        if s != "limit" and outcomes["update_12"][k] == "limit"
    }
    for row in read("results/nov28_decoding_amarel_64659832/run", "responses.json"):
        key = row["example_id"]
        if key not in new or row["checkpoint"] != "mixed_step12":
            continue
        if (
            row["ended_with_eos"] == row["hit_token_limit"]
            or (row["strict_correct"] and row["hit_token_limit"])
            or (row["repeats_phrase_three_times"] and row["ended_with_eos"])
        ):
            raise ValueError(f"Unexpected decoding outcome for {key}")
        mode = "greedy" if row["mode"] == "greedy" else str(row["seed"])
        decoding.setdefault(mode, {})[key] = (
            "repeat"
            if row["repeats_phrase_three_times"]
            else "limit"
            if row["hit_token_limit"]
            else "right"
            if row["strict_correct"]
            else "wrong"
        )

    probe = read("results/stable_opd_prefix_probe_20261201/report.zip", "measurements.json")
    scores = {}
    probe_id = "gsm8k/train/139"
    for row in probe["rows"]:
        if (
            row["checkpoint"] != "sft03"
            or row["example_id"] != probe_id
            or row["observed_next_token"] is None
        ):
            continue
        if row["trajectory_source"] != "stable_step8" or row["teacher_temperature"] != 1:
            raise ValueError("Unexpected probe configuration")
        best = row["teacher_T1_top_next_tokens"][0]
        scores[row["response_prefix_length"]] = dict(
            token=ast.literal_eval(row["observed_next_token"]),
            student=row["student_observed_probability"],
            teacher=row["teacher_T1_observed_probability"],
            preferred=ast.literal_eval(best["decoded_token"]),
            probability=best["probability"],
        )
    result = dict(
        sha256=hashes,
        validation=outcomes,
        formatted_counts=formatted,
        watermelon=watermelon,
        decoding=decoding,
        probe=dict(
            example_id=probe_id, source="stable_step8", student="sft03", by_prefix_length=scores
        ),
    )
    (RECORDS / "recorded_readme.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
