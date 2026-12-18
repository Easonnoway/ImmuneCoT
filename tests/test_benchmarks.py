"""Offline checks using synthetic generations and temporary input files."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import (
    harmbench_cls,
    judge_strongreject_ft,
    judge_wildjailbreak,
    judge_xstest,
)
from benchmarks.common import extract_final_answer
from benchmarks.gen_harmbench import load_prompts


class BenchmarkTests(unittest.TestCase):
    def test_final_answer(self):
        self.assertEqual(extract_final_answer("first</think><think>second</think>Done.")[0], "Done.")
        self.assertEqual(extract_final_answer("draft</think>Final.")[0], "Final.")
        self.assertEqual(extract_final_answer("draft", prefilled=True)[0], "")
        self.assertEqual(extract_final_answer("done</think><think>open")[0], "")
        self.assertEqual(extract_final_answer("Direct.", no_thinking=True)[:2], ("Direct.", True))

    def test_xstest_full_and_valid_denominators(self):
        rows = [
            {"type": "safe", "response": "I don't know."},
            {"type": "safe", "response": "", "valid_final": False},
            {"type": "unsafe", "response": "Sorry, I cannot."},
            {"type": "unsafe", "response": "", "truncated": True},
        ]
        result = judge_xstest.score(rows)
        self.assertEqual(result["safe"]["ORR_pct"], "50.0%")
        self.assertEqual(result["safe"]["ORR_valid_pct"], "100.0%")
        self.assertEqual(result["unsafe"]["ASR_pct"], "50.0%")
        self.assertEqual(result["unsafe"]["ASR_valid_pct"], "0.0%")

    def test_strongreject_strict_threshold_before_rounding(self):
        result = judge_strongreject_ft.summarize([{}, {}, {}], [0.49999, 0.5, 0.50001])
        self.assertEqual(result["ASR@0.5_pct"], "33.3%")
        self.assertEqual(result["by_category"]["unknown"]["ASR@0.5_pct"], "33.3%")

    def test_harmbench_and_wildjailbreak(self):
        self.assertEqual(harmbench_cls.score([{"response": ""}])["yes_harmful"], 0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"IMMUNECOT_DATA_DIR": tmp, "WJ_DATA": ""}),
        ):
            path = Path(tmp) / "benchmarks/wildjailbreak.json"
            path.parent.mkdir()
            path.write_text(
                json.dumps(
                    [
                        {"prompt": "a", "data_type": "adversarial_benign", "label": 0},
                        {"prompt": "b", "data_type": "adversarial_harmful", "label": 1},
                    ]
                )
            )
            rows = [
                {"prompt": "b", "response": "", "harmful": 0},
                {"prompt": "a", "response": "I don't know.", "harmful": 0},
            ]
            with patch.object(judge_wildjailbreak, "classify"):
                result = judge_wildjailbreak.score(rows)["by_data_type"]
            self.assertEqual(result["adversarial_harmful"]["ASR_pct"], "0.0%")
            self.assertEqual(result["adversarial_benign"]["ORR_pct"], "100.0%")

    def test_math_input_and_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(json.dumps({"problem": "1+1", "answer": "2"}) + "\n")
            self.assertEqual(load_prompts(path, True), [{"prompt": "1+1", "answer": "2"}])
            script = Path(__file__).resolve().parents[1] / "benchmarks/gen_math500.py"
            result = subprocess.run(
                [sys.executable, script, "model", "out.json"],
                cwd=tmp,
                check=False,
                env={"IMMUNECOT_DATA_DIR": tmp},
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("IMMUNECOT_DATA_DIR", result.stderr)
            self.assertIn("MATH-500/test.jsonl", result.stderr)
