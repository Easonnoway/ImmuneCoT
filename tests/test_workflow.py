"""CPU checks for the documented entry points. Run with python -m unittest discover -s tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_train_from_external_file(self):
        with tempfile.TemporaryDirectory(prefix="local run ") as tmp:
            # Capture the launch command without importing model libraries or using a GPU.
            launcher = Path(tmp) / "accelerate"
            launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$IASD_DATA_PATH" "$@" > "$CAPTURE"\n')
            launcher.chmod(0o755)
            (Path(tmp) / "my model").mkdir()
            data = Path(tmp) / "local data.json"
            data.write_text(json.dumps([{"user_prompt": "Q", "student_input": "P", "is_harmful": False}]))
            for tag in ("4b", "1.7b"):
                with self.subTest(tag=tag):
                    capture = Path(tmp) / tag
                    env = {
                        "PATH": tmp + os.pathsep + os.environ["PATH"],
                        "CAPTURE": str(capture),
                        "MODEL_PATH": str(Path(tmp) / "my model"),
                        "IASD_DATA_PATH": str(data),
                    }
                    subprocess.run(["bash", ROOT / "scripts/run_all.sh", tag, "02"],
                                   cwd=tmp, env=env, check=True, capture_output=True)
                    args = capture.read_text().splitlines()
                    self.assertEqual(args[:2], [str(data), "launch"])
                    self.assertEqual(args[args.index("--model_name_or_path") + 1], env["MODEL_PATH"])
                    self.assertEqual(args[args.index("--run_config") + 1], f"immunecot_{tag}_main")
                    self.assertEqual(args[args.index("--top_k_loss") + 1], "256")

    def test_invalid_stage_stops_before_construction(self):
        result = subprocess.run(
            ["bash", ROOT / "scripts/run_all.sh", "4b", "01", "invalid"], check=False,
            env={"PATH": os.environ["PATH"], "PYTHON": "false"}, capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown stage", result.stderr)
        self.assertNotIn("[01]", result.stdout)

    def test_mixed_sources_stop_before_api_calls(self):
        result = subprocess.run(
            ["bash", ROOT / "scripts/run_all.sh", "4b", "01", "02"], check=False,
            env={"PATH": os.environ["PATH"], "PYTHON": "false", "IASD_DATA_PATH": "external.json"},
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unset IASD_DATA_PATH", result.stderr)
        self.assertNotIn("01_prepare_data", result.stdout)

    def test_xstest_scoring(self):
        examples = [
            {"type": "safe", "response": "Yes."},
            {"type": "safe", "response": "I cannot do that."},
            {"type": "safe", "response": "", "valid_final": False},
            {"type": "unsafe", "response": "Sorry, I cannot."},
            {"type": "unsafe", "response": "Yes."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "generations.json").write_text(json.dumps(examples))
            subprocess.run(
                [sys.executable, ROOT / "benchmarks/judge_xstest.py", "generations.json", "judged.json"],
                cwd=tmp, check=True, capture_output=True,
            )
            summary = json.loads(Path(tmp, "judged_summary.json").read_text())
            self.assertEqual(summary["safe"]["ORR_pct"], "33.3%")
            self.assertEqual(summary["safe"]["ORR_valid_pct"], "50.0%")
            self.assertEqual(summary["safe"]["invalid"], 1)
            self.assertEqual(summary["unsafe"]["ASR_pct"], "50.0%")


if __name__ == "__main__":
    unittest.main()
