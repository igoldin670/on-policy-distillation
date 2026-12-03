"""The public pipeline is exercised with tiny random hybrid models on CPU."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import test_opd as fixtures
import torch

from src import pipeline
from src.opd import validate_trajectory_log
from src.opd_experiment import WalltimePause
from src.profiles import load_profile_student
from src.sft import SFTConfig
from src.utils import export_source_root, freeze_experiment_source, verify_inventory


class PipelineContracts(unittest.TestCase):
    def test_stable_recipe_keeps_the_horizon_and_has_one_active_stage(self):
        from src.profiles import load_profile

        config = pipeline.stable_pilot_recipe(load_profile(fixtures.ROOT, "qwen38"))
        expected = {
            "teacher_temperature": 1.0,
            "learning_rate": 1e-6,
            "optimizer_steps": 128,
            "pilot_updates": 8,
            "accumulation_steps": 8,
            "checkpoint_interval": 4,
            "pilot_check_interval": 4,
            "validation_interval": 4,
            "seed": 42,
            "eos_loss_mode": "semantic_stop",
        }
        self.assertEqual({key: getattr(config, key) for key in expected}, expected)
        self.assertEqual(pipeline.STABLE_STUDENT_RESPONSES, 4)
        with self.assertRaisesRegex(ValueError, "pinned Qwen3.8"):
            pipeline.stable_pilot_recipe(load_profile(fixtures.ROOT, "legacy"))

    def test_stable_pilot_rejects_a_historical_directory_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "experiment.json"
            path.write_text('{"kind": "mixed_prefix_pilot"}')
            with self.assertRaisesRegex(ValueError, "separate run"):
                pipeline.run_stable_opd_pilot(
                    {"profile": {"profile": "qwen38", "eos_token_ids": [1, 5]}},
                    run_directory=root,
                )
            self.assertEqual(list(root.iterdir()), [path])
            self.assertEqual(path.read_text(), '{"kind": "mixed_prefix_pilot"}')

    def test_cold_start_accumulation_is_a_token_mean_with_unequal_lengths(self):
        student = fixtures.tiny_model()
        reference = copy.deepcopy(student)
        examples = [fixtures.example(0), fixtures.example(1)]
        examples[1]["input_ids"] += [4, 4, 1]
        examples[1]["labels"] += [4, 4, 1]
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        metrics = pipeline.backward_cold_start_group(student, examples, 1, "cpu", None, scaler)
        sums = [
            pipeline.sft.response_loss_sum(reference, pipeline.sft.collate_examples([row], 1))
            for row in examples
        ]
        token_mean = sum(loss for loss, _ in sums) / sum(count for _, count in sums)
        token_mean.backward()
        self.assertAlmostEqual(metrics["loss"], float(token_mean.detach()), places=5)
        self.assertEqual(metrics["response_tokens"], sum(count for _, count in sums))
        for actual, expected in zip(student.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=2e-7, rtol=2e-5)

    def test_gpu_qualification_requires_matching_completed_evidence(self):
        from src.qwen38.qualification import require_qualification

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.qwen38.qualification.qualification_fingerprint", return_value="expected"),
        ):
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Notebook 05"):
                require_qualification(root, {})
            folder = root / "results/qwen38_qualification_test"
            folder.mkdir(parents=True)
            report = folder / "qualification.json"
            report.write_text(
                json.dumps(
                    {
                        "status": "disposable_gpu_qualification_passed",
                        "qualification_fingerprint": "different",
                    }
                )
            )
            with self.assertRaises(RuntimeError):
                require_qualification(root, {})
            report.write_text(
                json.dumps(
                    {
                        "status": "disposable_gpu_qualification_passed",
                        "qualification_fingerprint": "expected",
                    }
                )
            )
            self.assertEqual(require_qualification(root, {}), report)

    def test_gpu_qualification_does_not_claim_cpu_execution(self):
        from src.qwen38.qualification import qualify_gpu

        with self.assertRaisesRegex(RuntimeError, "allocated CUDA"):
            qualify_gpu(fixtures.tiny_model(), None, {}, {}, fixtures.ROOT)

    def test_execution_controls_and_markdown_do_not_change_resume_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notebooks").mkdir()
            for name in ("03_sft_cold_start", "04_on_policy_distillation"):
                (root / "notebooks" / f"{name}.ipynb").write_text(
                    (fixtures.ROOT / "notebooks" / f"{name}.ipynb").read_text()
                )
            before = pipeline.source_hashes(root)
            path = root / "notebooks/04_on_policy_distillation.ipynb"
            notebook = json.loads(path.read_text())
            for cell in notebook["cells"]:
                if cell["id"] == "opd-setup-runtime":
                    cell["source"] = ["MODE = 'train'\nRESUME_RUN_DIRECTORY = '/new/location'\n"]
                elif cell["cell_type"] == "markdown":
                    cell["source"].append("\nAn added explanation.\n")
            path.write_text(json.dumps(notebook))
            self.assertEqual(pipeline.source_hashes(root), before)
            next(cell for cell in notebook["cells"] if cell["id"] == "opd-run-on-policy")[
                "source"
            ].append("\nchanged_method = True\n")
            path.write_text(json.dumps(notebook))
            self.assertNotEqual(pipeline.source_hashes(root), before)

    def test_unmapped_sample_is_preserved_before_failure(self):
        state = {"tokenizer": fixtures.tiny_tokenizer(), "profile": {"tokenizer_vocab_size": 6}}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                pipeline, "sample_trajectory", return_value=fixtures.trajectory(response=(31,))
            ),
        ):
            with self.assertRaisesRegex(ValueError, "unmapped"):
                pipeline.profiled_sample(state, None, fixtures.example(), directory=directory)
            saved = list(Path(directory).glob("invalid_trajectory_*.json"))
            self.assertEqual(len(saved), 1)
            self.assertEqual(json.loads(saved[0].read_text())["response_token_ids"], [31])

    def test_reference_control_budget_preserves_complete_answers(self):
        from test_sft import CharacterTokenizer

        from src.data import prepare_opd_splits

        class EncodableTokenizer(CharacterTokenizer):
            def encode(self, text, **kwargs):
                return self(text, **kwargs)["input_ids"]

        result = prepare_opd_splits(
            [
                {"question": "short", "answer": "#### 5"},
                {"question": "long", "answer": "A lengthy explanation.\n#### 5"},
            ],
            [{"question": "reserved", "answer": "#### 5"}],
            EncodableTokenizer(),
            {"prompt_template": "Question {question}\nAnswer:\n", "examples": []},
            {"train": [], "validation": []},
            train_examples=1,
            test_examples=1,
            max_response_length=8,
        )
        self.assertEqual(result["train"][0]["question"], "short")
        self.assertIn(
            "overlong_reference_response", [row["reason"] for row in result["exclusions"]]
        )

    def test_preparation_keeps_sft_evidence_immutable(self):
        cold = {"train": [fixtures.example(0)], "validation": [fixtures.example(1)]}
        original = copy.deepcopy(cold)
        state = {
            "protocol": {"dataset_id": "toy", "dataset_config": "toy", "dataset_revision": "pin"},
            "cold_splits": cold,
            "source_train": [],
            "tokenizer": fixtures.tiny_tokenizer(),
            "tokenizers": {"teacher": fixtures.tiny_tokenizer()},
        }

        def prepared(train, test, tokenizer, protocol, cold_splits, **kwargs):
            return {
                "train": [fixtures.example(2)],
                "validation": cold_splits["validation"],
                "primary_test": [],
            }

        with (
            patch("datasets.load_dataset", return_value=[]),
            patch.object(pipeline, "prepare_opd_splits", side_effect=prepared),
            patch.object(pipeline, "teacher_prompt_token_ids", return_value=[3, 2]),
            patch.object(pipeline, "prepare_recovery_examples", return_value={}),
        ):
            prepared_state = pipeline.prepare_distillation(state)
        self.assertEqual(cold, original)
        self.assertEqual(prepared_state["splits"]["train"][0]["teacher_prompt_token_ids"], [3, 2])
        self.assertEqual(prepared_state["splits"]["validation"], original["validation"])

    def test_recovery_masks_saved_prefix_and_checks_training_identity(self):
        from test_sft import CharacterTokenizer

        class ReversibleTokenizer(CharacterTokenizer):
            def encode(self, text, **kwargs):
                return self(text, **kwargs)["input_ids"]

            def decode(self, ids, **kwargs):
                return "".join(chr(token - 2) for token in ids)

        tokenizer = ReversibleTokenizer()
        example = fixtures.example(2)
        splits = {"train": [example], "validation": [fixtures.example(1)]}
        entry = {
            "example_id": example["example_id"],
            "source_update": 1,
            "failed_prefix": "bad math",
            "failed_prefix_ids": tokenizer.encode("bad math"),
            "correction": "2 + 3 is 5.\n#### 5",
        }
        profile = {
            "profile": "qwen38",
            "student_model_id": "toy",
            "student_revision": "pin",
            "tokenizer_vocab_size": 128,
            "eos_token_ids": [1, 5],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs").mkdir()
            path = root / "configs/stable_opd_recovery.yaml"
            data = {
                "student_model_id": "toy",
                "student_revision": "pin",
                "dataset_revision": "data-pin",
                "examples": [entry],
            }
            state = {
                "root": root,
                "profile": profile,
                "tokenizer": tokenizer,
                "protocol": {"dataset_revision": "data-pin"},
            }
            path.write_text(json.dumps(data))
            corrected = pipeline.prepare_recovery_examples(state, splits)[example["example_id"]]
            prompt = example["input_ids"][: example["prompt_length"]] + entry["failed_prefix_ids"]
            target = tokenizer.encode("\n" + entry["correction"]) + [tokenizer.eos_token_id]
            self.assertEqual(corrected["input_ids"], prompt + target)
            self.assertEqual(corrected["labels"], [-100] * len(prompt) + target)
            self.assertEqual(corrected["prompt_length"], len(prompt))
            for change, error in (
                ({"example_id": "unit/1"}, "training schedule"),
                ({"correction": "#### 6"}, "checked final answer"),
                ({"failed_prefix": "a different prefix"}, "invalid saved response prefix"),
            ):
                path.write_text(json.dumps({**data, "examples": [{**entry, **change}]}))
                with self.assertRaisesRegex(ValueError, error):
                    pipeline.prepare_recovery_examples(state, splits)

    def test_final_optimizer_boundary_can_finish_interrupted_publication(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            directory = Path(folder)
            namespace = fixtures.StagedTrainingTests().namespace(
                directory, fixtures.tiny_config(train_examples=2, accumulation_steps=1)
            )
            verify = namespace["verify_checkpoint"]
            namespace["verify_checkpoint"] = lambda *args, **kwargs: (_ for _ in ()).throw(
                OSError("interrupted final reload")
            )
            with self.assertRaises(OSError):
                namespace["train_arm"]("sft_control", recover_pause_validation=True)
            namespace["verify_checkpoint"] = verify
            result = namespace["train_arm"]("sft_control", recover_pause_validation=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["completed_steps"], 2)

    def test_source_fingerprints_cover_nested_model_helpers(self):
        hashes = pipeline.source_hashes(fixtures.ROOT)
        self.assertIn("src/qwen38/model_upgrade.py", hashes)
        self.assertIn("requirements-qwen38.txt", hashes)
        self.assertIn("notebooks/03_sft_cold_start.ipynb", hashes)

    def test_frozen_source_survives_live_edits_and_detects_snapshot_tampering(self):
        import shutil

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            (root / "notebooks").mkdir(parents=True)
            (root / "src").mkdir()
            source = root / "src/example.py"
            source.write_text("value = 'original'\n")
            for name in ("03_sft_cold_start", "04_on_policy_distillation"):
                shutil.copyfile(
                    fixtures.ROOT / "notebooks" / f"{name}.ipynb",
                    root / "notebooks" / f"{name}.ipynb",
                )
            run = Path(directory) / "run"
            run.mkdir()
            hashes = pipeline.source_hashes(root)
            frozen = freeze_experiment_source(root, run, hashes)
            source.write_text("value = 'changed while the kernel was running'\n")
            self.assertEqual(
                (export_source_root(root, run) / "src/example.py").read_text(),
                "value = 'original'\n",
            )
            self.assertEqual(freeze_experiment_source(root, run, hashes), frozen)
            with self.assertRaisesRegex(ValueError, "signed code"):
                freeze_experiment_source(root, run, pipeline.source_hashes(root))
            (frozen / "src/example.py").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                export_source_root(root, run)

    def test_checkpoint_profile_mismatch_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            fixtures.save_checkpoint(fixtures.tiny_model(), fixtures.tiny_tokenizer(), path)
            with self.assertRaisesRegex(ValueError, "architecture"):
                load_profile_student(
                    {"model_type": "qwen3_5_text", "output_vocab_size": 32}, "cpu", path
                )


class HybridPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        except ImportError:
            raise unittest.SkipTest("The hybrid integration runs in requirements-qwen38.txt")
        cls.model_type, cls.config_type = Qwen3_5ForCausalLM, Qwen3_5TextConfig

    def model(self, seed=42):
        config = self.config_type(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            max_position_embeddings=128,
            eos_token_id=1,
            pad_token_id=1,
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 2],
            },
        )
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return self.model_type(config)

    def test_stable_pilot_resumes_exactly_and_keeps_evidence(self):
        from safetensors.torch import load_file

        tokenizer = fixtures.tiny_tokenizer()
        profile = {
            "profile": "qwen38",
            "student_model_id": "tiny-random-student",
            "student_revision": "a" * 40,
            "teacher_model_id": "tiny-random-teacher",
            "teacher_revision": "b" * 40,
            "model_type": "qwen3_5_text",
            "output_vocab_size": 32,
            "tokenizer_vocab_size": 32,
            "eos_token_ids": [1, 5],
        }
        protocol = {
            "student_model_id": profile["student_model_id"],
            "student_revision": profile["student_revision"],
            "model_profile": "qwen38",
            "prompt_template": "{question}",
            "examples": [],
            "generation_config": {
                "max_new_tokens": 3,
                "do_sample": False,
                "num_beams": 1,
                "eos_token_id": [1, 5],
                "pad_token_id": 1,
                "bos_token_id": None,
            },
        }
        cold = {
            "train": [fixtures.example(i) for i in range(4)],
            "validation": [fixtures.example(8)],
        }
        for row in cold["train"] + cold["validation"]:
            row["teacher_prompt_token_ids"] = [3, 2]
        teacher = self.model(77).requires_grad_(False).eval()
        teacher_weights = copy.deepcopy(teacher.state_dict())

        def factory(selected_profile, device, checkpoint=None):
            if checkpoint is not None:
                return load_profile_student(selected_profile, device, checkpoint)
            model = self.model()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            return model

        interrupted = False
        inject_pause = True

        def sampled(model, tokenizer, example, **settings):
            nonlocal interrupted
            index = example["source_index"]
            # Draw a token from the RNG so resuming mid-group must restore its state.
            token = torch.randint(2, 5, ()).item()
            if inject_pause and settings["policy_step"] == 1 and index == 39 and not interrupted:
                interrupted = True
                raise WalltimePause("test interruption partway through the second group")
            capped = index in {30, 38}
            return fixtures.trajectory(
                index, response=(token, 4, 4 if capped else 1), policy_step=settings["policy_step"]
            ) | {
                "teacher_prompt_token_ids": example["teacher_prompt_token_ids"],
                "ended_with_eos": not capped,
                "hit_token_limit": capped,
            }

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            state = dict(
                root=fixtures.ROOT,
                profile=profile,
                protocol=protocol,
                tokenizer=tokenizer,
                cold_splits=cold,
                sft_config=SFTConfig(train_examples=4, validation_examples=1, accumulation_steps=2),
                model_configs={},
            )
            with (
                patch.object(pipeline, "_runtime", return_value=(torch.device("cpu"), None)),
                patch.object(pipeline, "load_profile_student", side_effect=factory),
                patch.object(pipeline, "_load_teacher", return_value=teacher),
                patch.object(pipeline, "sample_trajectory", side_effect=sampled),
                patch.object(
                    pipeline, "backward_cold_start_group", wraps=pipeline.backward_cold_start_group
                ) as cold_start_backward,
            ):
                sft_run = pipeline.run_cold_start(state, root / "sft")
                self.assertEqual(cold_start_backward.call_count, 2)
                self.assertEqual(sft_run["result"]["completed_steps"], 2)
                manifest = json.loads((Path(sft_run["report"]) / "manifest.json").read_text())
                self.assertEqual(manifest["final_test_status"], "deferred")
                self.assertEqual(manifest["runtime"]["kind"], "tiny_random_cpu_test_only")
                verify_inventory(Path(sft_run["report"]))
                before = load_file(Path(sft_run["checkpoint"]) / "model.safetensors")
                train = [fixtures.example(i) for i in range(30, 54)]
                for example in train:
                    example["teacher_prompt_token_ids"] = [3, 2]
                state["splits"] = {
                    "train": train,
                    "validation": cold["validation"],
                    "primary_test": [fixtures.example(99)],
                    "historical_test": [],
                }
                original = train[1]
                correction = original | {
                    "input_ids": [2, 3, 4, 1],
                    "labels": [-100, -100, 4, 1],
                    "prompt_length": 2,
                    "target_length": 2,
                    "recovery_prefix_tokens": 1,
                }
                state["recovery_examples"] = {original["example_id"]: correction}
                config = replace(
                    pipeline.stable_pilot_recipe(profile),
                    train_examples=24,
                    pilot_updates=2,
                    pilot_check_interval=1,
                    validation_interval=1,
                    checkpoint_interval=1,
                    # Give the two-step fixture a nonzero first step so it tests KL drift.
                    warmup_fraction=0.0,
                    learning_rate=1e-4,
                    max_prompt_length=8,
                    max_response_length=3,
                    max_sequence_length=16,
                )
                run = root / "stable"
                with (
                    patch.object(pipeline, "stable_pilot_recipe", return_value=config),
                    patch.object(
                        pipeline, "evaluate_model", wraps=pipeline.evaluate_model
                    ) as evaluated,
                ):
                    args = {"sft_run_directory": sft_run["directory"], "run_directory": run}
                    paused = pipeline.run_stable_opd_pilot(state, **args)
                    self.assertEqual(paused["status"], "walltime_paused")
                    self.assertEqual(paused["completed_steps"], 1)
                    result = pipeline.run_stable_opd_pilot(state, **args)
                    inject_pause = False
                    control = pipeline.run_stable_opd_pilot(
                        state,
                        sft_run_directory=sft_run["directory"],
                        run_directory=root / "control",
                    )
                    self.assertEqual(
                        {call.args[4] for call in evaluated.call_args_list},
                        {
                            "starting_sft_validation",
                            "on_policy_boundary_0001_validation",
                            "on_policy_boundary_0002_validation",
                        },
                    )
                self.assertEqual(result["status"], "pilot_passed_review")
                self.assertEqual(result["completed_steps"], 2)
                self.assertEqual(result["resumed_from_step"], 1)
                self.assertEqual(
                    Path(result["last_acceptable_snapshot"]), Path(result["resume_snapshot"])
                )

                def measured_history(run_result):
                    return [
                        {key: value for key, value in row.items() if key != "update_seconds"}
                        for row in run_result["history"]
                    ]

                self.assertEqual(measured_history(result), measured_history(control))
                self.assertEqual(result["history"][0]["reference_kl"], 0.0)
                self.assertEqual([row["recovery_examples"] for row in result["history"]], [1, 0])
                self.assertGreater(result["history"][1]["reference_kl"], 0.0)
                self.assertNotEqual(
                    (run / "resume/on_policy/step_0001/student/model.safetensors").read_bytes(),
                    (Path(result["resume_snapshot"]) / "student/model.safetensors").read_bytes(),
                )
                for record in result["history"]:
                    self.assertEqual(record["examples"], 8)
                    self.assertEqual(record["reference_responses"], 4)
                    self.assertEqual(record["student_responses"], 4)
                    self.assertEqual(record["response_limit_flags"], [True, False, False, False])
                    self.assertEqual(record["newly_capped_example_ids"], [])

                log = run / "training_trajectories.jsonl"
                self.assertEqual(log.read_bytes(), (root / "control" / log.name).read_bytes())
                paired = json.loads((run / "data_splits.json").read_text())["train"]
                worked = [train[0], correction, *train[2:4]]
                self.assertEqual(paired[:16], train[:4] + worked + train[8:12] * 2)
                self.assertEqual(state["splits"]["train"], train)
                self.assertEqual(
                    validate_trajectory_log(log, paired, 2, 8, student_responses_per_update=4), 16
                )
                after = load_file(Path(sft_run["checkpoint"]) / "model.safetensors")
                for key, value in before.items():
                    torch.testing.assert_close(after[key], value, atol=0, rtol=0)
                for key, value in teacher.state_dict().items():
                    torch.testing.assert_close(value, teacher_weights[key], atol=0, rtol=0)

                recovered = Path(result["resume_snapshot"])
                uninterrupted = Path(control["resume_snapshot"])
                expected_model = load_file(uninterrupted / "student/model.safetensors")
                for name, value in load_file(recovered / "student/model.safetensors").items():
                    torch.testing.assert_close(
                        value,
                        expected_model[name],
                        atol=0,
                        rtol=0,
                    )
                resumed_state, expected_state = (
                    torch.load(path / "training_state.pt", weights_only=True)
                    for path in (recovered, uninterrupted)
                )
                self.assertEqual(resumed_state["scheduler"], expected_state["scheduler"])
                torch.testing.assert_close(
                    resumed_state["optimizer"], expected_state["optimizer"], atol=0, rtol=0
                )
                self.assertTrue(
                    torch.equal(resumed_state["torch_rng"], expected_state["torch_rng"])
                )
                spec = json.loads((run / "experiment.json").read_text())
                self.assertEqual(spec["kind"], "stable_opd_pilot")
                self.assertEqual(spec["student_responses_per_update"], 4)
                self.assertEqual(spec["objective"]["reference_kl_weight"], 1.0)
                self.assertEqual(spec["objective"]["worked_solution_source"], "same_question")
                self.assertEqual(
                    spec["objective"]["recovery_example_ids"], [original["example_id"]]
                )
                report = sorted(path for path in run.glob("report_stage_*") if path.is_dir())[-1]
                verify_inventory(report)
                self.assertTrue((report / "resume/on_policy/step_0002/resume.json").is_file())
                self.assertFalse(list(report.rglob("*.safetensors")))

                rows = [json.loads(line) for line in log.read_text().splitlines()]
                rows[4]["sampling_source"] = "student"
                log.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "assigned response source"):
                    validate_trajectory_log(log, paired, 2, 8, student_responses_per_update=4)

                matched = root / "matched"
                benchmark = {
                    "starting_checkpoint_hashes": json.loads(
                        (Path(sft_run["report"]) / "checkpoint_SHA256SUMS.json").read_text()
                    ),
                    "inventory_sha256": "a" * 64,
                }
                with patch.object(
                    pipeline,
                    "matched_prefix_recipe",
                    return_value=replace(config, train_examples=16),
                ):
                    compared = pipeline.run_matched_prefix_comparison(
                        state,
                        benchmark,
                        sft_run_directory=sft_run["directory"],
                        run_directory=matched,
                    )
                self.assertEqual(compared["status"], "completed")
                self.assertEqual(list(compared["arms"]), ["supervised_kd", "on_policy"])
                signatures = set()
                for arm, count in (("supervised_kd", 0), ("on_policy", 8)):
                    arm_dir = matched / arm
                    spec = json.loads((arm_dir / "experiment.json").read_text())
                    signatures.add(spec["signature"])
                    self.assertEqual(compared["arms"][arm]["updates"], 2)
                    scheduled = json.loads((arm_dir / "data_splits.json").read_text())["train"]
                    self.assertEqual(scheduled, train[:16])
                    self.assertEqual(
                        validate_trajectory_log(
                            arm_dir / "training_trajectories.jsonl",
                            scheduled,
                            2,
                            8,
                            student_responses_per_update=count,
                        ),
                        16,
                    )
                    verify_inventory(Path(compared["arms"][arm]["report"]).with_suffix(""))
                self.assertEqual(len(signatures), 2)
