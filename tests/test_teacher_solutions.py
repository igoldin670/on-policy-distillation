import unittest

from scripts.run_sft_control import select_teacher_solutions
from src.opd import OPDConfig


class TeacherSolutionTests(unittest.TestCase):
    def test_teacher_solutions_keep_student_prefix_end_token_and_fallbacks(self):
        config = OPDConfig(eos_token_ids=(10, 11))
        cases = [
            ([3, 4, 11], True, False, True),
            ([3, 4, 11], True, False, False),
            ([3] * config.max_response_length, False, True, True),
            ([3, 11, 4, 10], True, False, True),
            ([3, 100, 11], True, False, True),
        ]
        training, rows, annotations = [], [], []
        for i, (response, ended, capped, correct) in enumerate(cases):
            training.append(
                {
                    "example_id": str(i),
                    "input_ids": [1, 2, 9, 10],
                    "labels": [-100, -100, 9, 10],
                    "target_text": "Worked solution",
                    "prompt_length": 2,
                    "target_length": 2,
                }
            )
            rows.append(
                {
                    "example_id": str(i),
                    "response_token_ids": response,
                    "response_text": "Teacher solution",
                    "ended_with_eos": ended,
                    "hit_token_limit": capped,
                }
            )
            annotations.append({"example_id": str(i), "strict_correct": correct})
        evaluation = {"rows": rows, "annotations": annotations}

        selected, decisions = select_teacher_solutions(training, evaluation, config, 100, {10, 11})

        assert selected[0]["input_ids"] == [1, 2, 3, 4, 10]
        assert selected[0]["labels"] == [-100, -100, 3, 4, 10]
        assert selected[0]["target_length"] == 3
        assert selected[0]["target_text"] == "Teacher solution"
        assert rows[0]["response_token_ids"] == [3, 4, 11]
        assert training[0]["input_ids"] == [1, 2, 9, 10]
        assert selected[1:] == training[1:]
        assert [item["reason"] for item in decisions] == [
            "accepted",
            "failed_strict_checker",
            "incomplete",
            "unsupported_tokens_or_length",
            "unsupported_tokens_or_length",
        ]
        with self.assertRaisesRegex(ValueError, "training-question order"):
            select_teacher_solutions(training[::-1], evaluation, config, 100, {10, 11})
