"""Synthetic CPU probe checks and replay of the actual November 17 safety records."""

import copy
import csv
import io
import json
import math
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_opd as fixtures
import torch

from scripts.probe_repeat_growth import score_case
from src.evaluation import rescore_response_rows
from src.opd_diagnostics import probe_checkpoint_set, stopping_statistics
from src.pipeline import stable_safety_policy
from src.repetition_diagnostics import (
    prepare_repetition_diagnostic,
    repetition_boundaries,
    select_repetition_cases,
    write_repetition_report,
)
from src.training_safety import (
    TrainingSafetyConfig,
    ValidationSafetyConfig,
    accept_checkpoint,
    assess_training_safety,
    newly_capped_questions,
    starting_quality_gates,
)
from src.utils import sha256_file, verify_inventory, write_inventory, write_json

BASELINE = {"questions": 64, "format_compliance": 56 / 64, "token_limit_stops": 8}


class RepeatGrowthTests(unittest.TestCase):
    def test_scores_the_next_copy_and_both_end_tokens_at_each_boundary(self):
        case = {
            "example_id": "unit/0",
            "prompt_token_ids": [0],
            "response_before_loop_ids": [1],
            "repeat_token_ids": [2, 3],
        }

        def forward(input_ids, *, use_cache):
            self.assertFalse(use_cache)
            self.assertEqual(input_ids.tolist(), [[0, 1, 2, 3, 2, 3, 2, 3, 2, 3]])
            logits = torch.zeros(1, 10, 6)
            for copies in (1, 2, 3):
                logits[0, 1 + copies * 2, 2] = copies
            return SimpleNamespace(logits=logits)

        for copies, row in enumerate(score_case(forward, case, [4, 5], "cpu", None), 1):
            normalizer = math.exp(copies) + 5
            self.assertEqual(row["prefix_token_count"], 2 + 2 * copies)
            self.assertAlmostEqual(
                row["line_log_probability"], copies - math.log(normalizer) - math.log(6), places=6
            )
            self.assertAlmostEqual(row["stop_probability"], 2 / normalizer, places=6)


class ValidationGuardTests(unittest.TestCase):
    def assess(self, validation, **changes):
        record = {"validation_reference_nll": 1.0, "generated_validation": validation}
        return assess_training_safety(
            [record],
            1.0,
            17 / 64,
            ValidationSafetyConfig(**changes),
            baseline_validation=BASELINE,
        )

    def test_discrete_validation_thresholds_and_existing_checks(self):
        passing = BASELINE | {
            "strict_accuracy": 17 / 64,
            "token_limit_stops": 11,
            "format_compliance": 53 / 64,
        }
        self.assertFalse(self.assess(passing)["pause"])
        for field, value, metric in (
            ("token_limit_stops", 12, "validation_cap_fraction"),
            ("format_compliance", 52 / 64, "format_compliance"),
            ("strict_accuracy", 13 / 64, "strict_accuracy"),
        ):
            with self.subTest(metric=metric):
                health = self.assess(passing | {field: value})
                self.assertIn(metric, [reason["metric"] for reason in health["reasons"]])

    def test_tighter_guard_pauses_recorded_mixed_run_at_update_eight(self):
        path = (
            fixtures.ROOT / "notebooks/assets/04_on_policy_distillation/recorded_mixed_prefix.json"
        )
        rows = json.loads(path.read_text())["validation"]["checkpoints"]
        starting = BASELINE | {"strict_accuracy": 17 / 64}
        for policy, first_pause in ((ValidationSafetyConfig(), 12), (stable_safety_policy(), 8)):
            for row in rows[1:]:
                record = {
                    "validation_reference_nll": 1.0,
                    "generated_validation": {
                        "questions": 64,
                        "strict_accuracy": row["strict_matches"] / 64,
                        "format_compliance": row["formatted_answers"] / 64,
                        "token_limit_stops": row["token_limit_stops"],
                    },
                }
                assessed = assess_training_safety(
                    [record], 1.0, 17 / 64, policy, baseline_validation=starting
                )
                self.assertEqual(assessed["pause"], row["update"] >= first_pause)

    def test_promotion_rejects_new_caps_even_when_total_count_is_unchanged(self):
        start = BASELINE | {"strict_accuracy": 17 / 64}
        before = {
            "rows": [
                dict(
                    example_id=f"q{index}",
                    prompt_token_ids=[index],
                    expected_answer="5",
                    hit_token_limit=stopped_by_cap,
                )
                for index, stopped_by_cap in enumerate((True, False))
            ]
        }
        after = copy.deepcopy(before)
        after["rows"][0]["hit_token_limit"] = False
        after["rows"][1]["hit_token_limit"] = True
        regressions = newly_capped_questions(before, after)
        self.assertEqual(regressions, ["q1"])
        record = {
            "generated_validation": start,
            "newly_capped_example_ids": regressions,
            "validation_reference_nll": 1.0,
        }
        gates = starting_quality_gates(start, record, 1.0)
        self.assertEqual([name for name, passes in gates.items() if not passes], ["no_new_caps"])
        record["newly_capped_example_ids"] = newly_capped_questions(before, before)
        self.assertTrue(all(starting_quality_gates(start, record, 1.0).values()))
        record["validation_reference_nll"] = -math.inf
        self.assertFalse(starting_quality_gates(start, record, 1.0)["reference_nll"])
        after["rows"][1]["prompt_token_ids"] = [0]
        with self.assertRaisesRegex(ValueError, "identity changed"):
            newly_capped_questions(before, after)

    def test_exact_five_percentage_point_boundaries_pass(self):
        baseline = {"questions": 100, "token_limit_stops": 10, "format_compliance": 0.90}
        health = assess_training_safety(
            [
                {
                    "validation_reference_nll": 1.0,
                    "generated_validation": {
                        "questions": 100,
                        "token_limit_stops": 15,
                        "format_compliance": 0.85,
                        "strict_accuracy": 0.5,
                    },
                }
            ],
            1.0,
            0.5,
            ValidationSafetyConfig(),
            baseline_validation=baseline,
        )
        self.assertFalse(health["pause"])

    def test_v2_serialization_and_original_decisions_survive(self):
        self.assertEqual(
            set(asdict(TrainingSafetyConfig())),
            {
                "version",
                "max_nll_ratio",
                "max_accuracy_drop",
                "max_cap_fraction",
                "response_window",
            },
        )
        directory = (
            fixtures.ROOT / "notebooks/assets/04_on_policy_distillation/recorded_qwen38_pilots"
        )
        verify_inventory(directory)
        evidence = json.loads((directory / "safety_replay.json").read_text())
        for name, history in evidence["pilots"].items():
            for policy, expected in (
                (TrainingSafetyConfig(), 14 if "1e-06" in name else 9),
                (ValidationSafetyConfig(), 14 if "1e-06" in name else 8),
            ):
                first_pause = next(
                    row["step"]
                    for index, row in enumerate(history)
                    if assess_training_safety(
                        history[: index + 1],
                        evidence["baseline"]["reference_nll"],
                        17 / 64,
                        policy,
                        baseline_validation=BASELINE,
                    )["pause"]
                )
                self.assertEqual(first_pause, expected)

    def test_v3_requires_complete_valid_baseline_and_matching_counts(self):
        with self.assertRaisesRegex(ValueError, "starting"):
            assess_training_safety([], 1.0, 0.5, ValidationSafetyConfig())
        for field, value in (
            ("questions", 0),
            ("token_limit_stops", -1),
            ("format_compliance", float("nan")),
            ("questions", 63),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.assess(BASELINE | {"strict_accuracy": 0.5, field: value})
        for changes in (
            {"version": 2},
            {"max_format_drop": -1},
            {"max_validation_cap_increase": float("inf")},
        ):
            with self.assertRaises(ValueError):
                ValidationSafetyConfig(**changes)

    def test_paused_v3_checkpoint_cannot_replace_accepted_pointer(self):
        policy = ValidationSafetyConfig()
        health = self.assess(BASELINE | {"strict_accuracy": 17 / 64, "token_limit_stops": 30})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pointer = root / "last_acceptable.json"
            pointer.write_text('{"step": 0}')
            record = {"generated_validation": BASELINE, "step": 8}
            with self.assertRaisesRegex(ValueError, "safety-paused"):
                accept_checkpoint(
                    root, root / "snapshot", record, "signature", policy, assessment=health
                )
            self.assertEqual(pointer.read_text(), '{"step": 0}')

    def test_generated_validation_pauses_shared_runner_and_preserves_baseline(self):
        from test_training_safety import GuardedLoopTests

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            context = GuardedLoopTests().fixture(root)
            context["safety_policy"] = ValidationSafetyConfig(response_window=100)
            context["starting_validation"] = {
                "rows": [{"hit_token_limit": index < 8} for index in range(64)],
                "scores": {
                    "strict": {"accuracy": 17 / 64, "parse_rate": 56 / 64},
                    "prose": {"accuracy": 17 / 64, "parse_rate": 56 / 64},
                },
            }
            context["validation_loss"] = lambda *args, **kwargs: context["starting_validation_loss"]
            measured = {
                "rows": [{"hit_token_limit": index < 30} for index in range(64)],
                "scores": {
                    "strict": {"accuracy": 17 / 64, "parse_rate": 34 / 64},
                    "prose": {"accuracy": 17 / 64, "parse_rate": 34 / 64},
                },
            }
            context["evaluate_and_save"] = lambda *args, **kwargs: measured
            teacher = fixtures.tiny_model(77).requires_grad_(False).eval()
            result = context["train_arm"]("on_policy", teacher, stop_after_steps=4)
            self.assertEqual(result["status"], "quality_paused")
            self.assertEqual(result["completed_steps"], 1)
            self.assertEqual(result["final_validation"]["stage"], "quality_paused")
            pointer = json.loads((root / "last_acceptable.json").read_text())
            self.assertEqual(pointer["step"], 0)
            original_log = (root / "training_trajectories.jsonl").read_bytes()
            resumed = context["train_arm"](
                "on_policy", teacher, stop_after_steps=4, recover_pause_validation=True
            )
            self.assertEqual(resumed["completed_steps"], 1)
            self.assertEqual((root / "training_trajectories.jsonl").read_bytes(), original_log)


def evaluation(rows):
    rows = copy.deepcopy(rows)
    annotations, scores = rescore_response_rows(rows)
    return {"rows": rows, "annotations": annotations, "scores": scores}


def selection_fixture():
    baseline = []
    for index in range(6):
        baseline.append(
            {
                "example_id": f"question-{index}",
                "source_index": index,
                "question": f"Question {index}",
                "prompt_token_ids": [2],
                "expected_answer": "1",
                "response_text": "#### 1" if index < 3 else "#### 2",
                "hit_token_limit": False,
            }
        )
    capped = [
        row | {"response_text": "Repeat the same reasoning again.\n" * 3, "hit_token_limit": True}
        for row in baseline
    ]
    return evaluation(baseline), evaluation(capped), evaluation(capped)


class RepetitionProbeTests(unittest.TestCase):
    def test_amarel_report_supports_cpu_selection_and_requires_both_gpu_checkpoints(self):
        baseline, updated, _ = selection_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "report"
            pilot = report / "pilot_lr_1e-06"
            snapshot = pilot / "resume/on_policy/step_0008"
            snapshot.mkdir(parents=True)
            profile = {"profile": "qwen38"}
            checkpoint_inventory = {"config.json": "student-checksum"}
            write_json(
                report / "experiment.json",
                {
                    "kind": "temperature_pilot",
                    "configuration": {"teacher_temperature": 1.0},
                    "model_profile": profile,
                    "starting_checkpoint_hashes": checkpoint_inventory,
                    "protocol": {"generation_config": {"max_new_tokens": 512}},
                },
            )
            write_json(report / "starting_sft_validation.json", baseline)
            write_json(pilot / "on_policy_boundary_0008_validation.json", updated)
            write_json(
                pilot / "on_policy_pause.json",
                {
                    "completed_steps": 8,
                    "status": "quality_paused",
                    "validation_status": "completed",
                    "signature": "recorded",
                },
            )
            inventory_path = snapshot / "SHA256SUMS.json"
            write_json(inventory_path, {"student/config.json": "paused-checksum"})
            write_json(
                pilot / "boundary_0008_metrics.json",
                {
                    "step": 8,
                    "signature": "recorded",
                    "validation_complete": True,
                    "snapshot_inventory_sha256": sha256_file(inventory_path),
                },
            )
            write_inventory(report)
            with patch("src.repetition_diagnostics.load_profile", return_value=profile):
                prepared = prepare_repetition_diagnostic(
                    root, report, {}, study="amarel-temperature"
                )
                self.assertEqual(len(prepared["cases"]), 6)
                self.assertEqual(
                    prepared["checkpoint_inventories"],
                    {
                        "sft03": checkpoint_inventory,
                        "temperature1_step8": {"config.json": "paused-checksum"},
                    },
                )
                self.assertEqual(prepared["missing_checkpoints"], ["sft03", "temperature1_step8"])
                with self.assertRaisesRegex(ValueError, "Supply the recorded student checkpoints"):
                    prepare_repetition_diagnostic(
                        root, report, {}, study="amarel-temperature", gpu=True
                    )
                # Repackaging a changed inventory cannot break its binding to the boundary.
                write_json(inventory_path, {"student/config.json": "wrong"})
                write_inventory(report)
                with self.assertRaisesRegex(ValueError, "update-8 snapshot"):
                    prepare_repetition_diagnostic(root, report, {}, study="amarel-temperature")

    def test_reviewed_inline_repetition_starts_at_the_original_overlapping_token(self):
        class MergedTokenizer:
            def decode(self, ids, **kwargs):
                pieces = {2: "One calculation, ", 3: "then repeat", 4: " repeat"}
                return "".join(pieces[token] for token in ids)

        trajectory = {
            "response_token_ids": [2, 3, 4],
            "ended_with_eos": False,
            "hit_token_limit": True,
            "reviewed_repetition_anchor": "repeat repeat",
        }
        points = repetition_boundaries(trajectory, MergedTokenizer())
        onset = next(
            point for point in points if "before_reviewed_repetition" in point["boundaries"]
        )
        self.assertEqual(onset["response_prefix_length"], 1)
        self.assertEqual(onset["observed_next_token_id"], 3)

    def test_recorded_gpu_rows_have_finite_aligned_measurements(self):
        directory = (
            fixtures.ROOT / "notebooks/assets/04_on_policy_distillation/recorded_qwen38_pilots"
        )
        verify_inventory(directory)
        measured = json.loads((directory / "repetition_measurements.json").read_text())
        cases = json.loads((directory / "repetition_selection.json").read_text())
        selected = {
            (case["example_id"], name): row
            for case in cases
            for name, row in case["responses"].items()
        }
        self.assertEqual(len(measured["rows"]), 696)
        teacher_views = {}
        for row in measured["rows"]:
            original = selected[row["example_id"], row["trajectory_source"]]
            count = row["response_prefix_length"]
            self.assertEqual(
                row["student_predicting_position"], original["prompt_length"] + count - 1
            )
            expected = (
                original["response_token_ids"][count]
                if count < original["response_length"]
                else None
            )
            self.assertEqual(row["observed_next_token_id"], expected)
            for value in row.values():
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value))
            self.assertLessEqual(row["semantic_stop_kl_nats"], row["raw_token_kl_nats"] + 1e-5)
            self.assertGreaterEqual(row["semantic_stop_kl_nats"], -1e-5)
            identity = (
                row["example_id"],
                row["trajectory_source"],
                count,
                row["teacher_temperature"],
            )
            probabilities = {key: value for key, value in row.items() if key.startswith("teacher_")}
            self.assertEqual(teacher_views.setdefault(identity, probabilities), probabilities)

    def test_six_cases_are_deterministic_and_disjoint(self):
        baseline, low, high = selection_fixture()
        selected = select_repetition_cases(baseline, low, high)
        self.assertEqual(
            [row["example_id"] for row in selected], [f"question-{i}" for i in range(6)]
        )
        self.assertEqual(len({row["example_id"] for row in selected}), 6)
        for record in (baseline, low, high):
            record["rows"].reverse()
            record["annotations"].reverse()
        self.assertEqual(select_repetition_cases(baseline, low, high), selected)

    def test_different_questions_or_modified_scores_are_rejected(self):
        baseline, low, high = selection_fixture()
        high["scores"]["strict"]["accuracy"] = 1.0
        with self.assertRaisesRegex(ValueError, "replay"):
            select_repetition_cases(baseline, low, high)
        baseline, low, high = selection_fixture()
        high["rows"][0]["prompt_token_ids"] = [7]
        with self.assertRaisesRegex(ValueError, "prompt"):
            select_repetition_cases(baseline, low, high)

    def test_repetition_boundaries_preserve_original_unicode_ids(self):
        class CharacterTokenizer:
            def decode(self, ids, **kwargs):
                return "".join(chr(token) for token in ids)

        line = "The café has twenty boxes.\n"
        text = line * 3
        row = {
            "response_token_ids": [ord(character) for character in text],
            "ended_with_eos": False,
            "hit_token_limit": True,
        }
        original = copy.deepcopy(row)
        points = repetition_boundaries(row, CharacterTokenizer())
        repeated = next(
            point for point in points if "before_first_repeated_line" in point["boundaries"]
        )
        self.assertEqual(repeated["response_prefix_length"], len(line))
        self.assertEqual(repeated["observed_next_token_id"], ord("T"))
        final = next(point for point in points if "after_truncation" in point["boundaries"])
        self.assertIsNone(final["observed_next_token_id"])
        self.assertEqual(row, original)

    def test_detached_gradient_and_both_temperature_views(self):
        student = torch.tensor([[0.1, 0.2, 0.3, 0.4]]).log()
        teacher = torch.tensor([[0.2, 0.1, 0.6, 0.1]]).log()
        ordinary = stopping_statistics(
            student, teacher, eos_token_ids=(0, 1), temperature=1.0, observed_token_ids=[2]
        )[0]
        sharp = stopping_statistics(
            student, teacher, eos_token_ids=(0, 1), temperature=0.1, observed_token_ids=[2]
        )[0]
        self.assertAlmostEqual(ordinary["grouped_observed_logit_gradient"], -0.3, places=6)
        self.assertGreater(
            sharp["teacher_target_observed_probability"],
            ordinary["teacher_target_observed_probability"],
        )
        self.assertLess(sharp["teacher_target_entropy_nats"], sharp["teacher_T1_entropy_nats"])
        self.assertIsNone(student.grad)
        with self.assertRaises(FloatingPointError):
            stopping_statistics(
                student * float("nan"), teacher, eos_token_ids=(0, 1), temperature=1
            )

    def test_token_crossing_a_line_break_is_scored_before_its_original_id(self):
        class MergedTokenizer:
            def decode(self, ids, **kwargs):
                pieces = {
                    2: "The café has twenty boxes.",
                    3: "\nThe",
                    4: " café has twenty boxes.",
                    5: "\n",
                }
                return "".join(pieces[token] for token in ids)

        row = {"response_token_ids": [2, 3, 4, 5], "ended_with_eos": False, "hit_token_limit": True}
        points = repetition_boundaries(row, MergedTokenizer())
        repeated = next(
            point for point in points if "before_first_repeated_line" in point["boundaries"]
        )
        self.assertEqual(repeated["response_prefix_length"], 1)
        self.assertEqual(repeated["observed_next_token_id"], 3)

    def test_shared_frozen_forward_path_and_report_round_trip(self):
        teacher = fixtures.tiny_model(77).requires_grad_(False).eval()
        student = fixtures.tiny_model().eval()
        initial_student = {name: value.clone() for name, value in student.state_dict().items()}
        initial_teacher = {name: value.clone() for name, value in teacher.state_dict().items()}
        trajectory = fixtures.trajectory() | {
            "probe_group": "synthetic",
            "trajectory_source": "fixture",
        }
        delivered = []
        with (
            patch.object(teacher, "forward", wraps=teacher.forward) as forwards,
            redirect_stdout(io.StringIO()),
        ):
            measurements = probe_checkpoint_set(
                teacher,
                fixtures.tiny_tokenizer(),
                [trajectory],
                {"fixture": Path("unused")},
                "cpu",
                None,
                fixtures.tiny_config(),
                student_loader=lambda *args: student,
                boundary_selector=repetition_boundaries,
                temperatures=(0.1, 1.0),
                on_rows=delivered.extend,
            )
        self.assertEqual(forwards.call_count, 1)
        self.assertEqual(delivered, measurements["rows"])
        self.assertEqual({row["teacher_temperature"] for row in delivered}, {0.1, 1.0})
        self.assertTrue(
            all(torch.equal(initial_student[k], v) for k, v in student.state_dict().items())
        )
        self.assertTrue(
            all(torch.equal(initial_teacher[k], v) for k, v in teacher.state_dict().items())
        )
        self.assertTrue(
            all(
                parameter.grad is None and not parameter.requires_grad
                for parameter in student.parameters()
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src/fixture.py").write_text("# Synthetic CPU fixture.\n")
            output = root / "output"
            output.mkdir()
            prepared = {
                "cases": [],
                "profile": {"profile": "synthetic"},
                "source_report_inventory_sha256": "fixture",
                "checkpoint_inventories": {},
            }
            archive = write_repetition_report(root, output, prepared, measurements)
            verify_inventory(output / "report")
            with zipfile.ZipFile(archive) as bundle:
                restored = json.loads(bundle.read("measurements.json"))
                self.assertEqual(restored, measurements)
                csv_rows = list(
                    csv.DictReader(io.StringIO(bundle.read("measurements.csv").decode()))
                )
                self.assertEqual(len(csv_rows), len(delivered))
                self.assertEqual(json.loads(csv_rows[0]["boundaries"]), delivered[0]["boundaries"])


if __name__ == "__main__":
    unittest.main()
