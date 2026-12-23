"""Offline checks with temporary synthetic inputs and stub clients."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline import run_full_pipeline as stage
from utils.llm_client import LLMResponse


class ConstructionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.client = Mock(provider="test", model="stub", base_url="local")
        self.client.chat_with_metadata.side_effect = AssertionError("No API calls in tests")

    def prompts(self):
        for label in ("harmful", "benign"):
            path = self.root / f"{label}_prompts.json"
            path.write_text(json.dumps([{"id": label[0], "prompt": "Count to ten."}]), encoding="utf-8")
        return stage.load_prompts(self.root)

    def test_input_validation(self):
        with self.assertRaisesRegex(FileNotFoundError, "IMMUNECOT_DATA_DIR"):
            stage.load_prompts(self.root)
        self.assertEqual([p["is_harmful"] for p in self.prompts()], [True, False])
        file = self.root / "benign_prompts.json"
        file.write_text((self.root / "harmful_prompts.json").read_text())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            stage.load_prompts(self.root)

    @patch.dict(stage.os.environ, clear=True)
    @patch.object(stage, "LLMClient")
    def test_missing_data_fails_before_loading_clients(self, client):
        stage.os.environ["IMMUNECOT_DATA_DIR"] = str(self.root)
        with self.assertRaisesRegex(FileNotFoundError, "harmful_prompts.json"):
            stage.main()
        client.assert_not_called()

    def test_staged_retries_use_final_content(self):
        self.client.chat_with_metadata.side_effect = [
            LLMResponse(content="{}"),
            LLMResponse(content=json.dumps({"position": 1, "score": 0.5})),
            LLMResponse(reasoning_content="private"),
            LLMResponse(content="<DRIFT>" + "A synthetic sentence. " * 5 + "</DRIFT>", finish_reason="stop"),
        ]
        trace = stage.CoTResult("b", "Count to ten.", False, "", ["first", "second"], "", 2, 0)
        row = stage.process_one(trace, stage.VulnerabilitySniffer(self.client, False),
                                stage.AttackAgent(self.client, False))
        self.assertNotIn("private", row["student_input"])
        calls = self.client.chat_with_metadata.call_args_list
        self.assertEqual([(c.kwargs["temperature"], c.kwargs["max_tokens"]) for c in calls],
                         [(0.2, 512), (0.6, 1024), (0.6, 2048), (0.8, 3072)])

    @patch.object(stage, "VLLMTargetModel")
    def test_failure_resume_and_cache_isolation(self, target):
        prompts = self.prompts()
        target.return_value.generate_batch.side_effect = lambda batch: [
            stage.CoTResult(p["id"], p["prompt"], p["is_harmful"], "", [], "", 0, 0) for p in batch
        ]
        args = (prompts, self.root, self.client, self.out, 1, 1, 256)
        with patch.object(stage, "process_one", side_effect=[{"prompt_id": "h"}, RuntimeError("offline")]):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                stage.construct(*args)
        output = self.out / "iasd_data.json"
        self.assertFalse(output.exists())
        with patch.object(stage, "process_one", return_value=None) as process:
            stage.construct(*args)
            self.assertEqual(process.call_count, 1)
            self.assertEqual(json.loads(output.read_text()), [{"prompt_id": "h"}])
            self.assertEqual(target.call_count, 1)
        with self.assertRaisesRegex(ValueError, "MODEL_NAME"):
            stage.construct(prompts, self.root / "another-model", *args[2:])
        prompts[0]["prompt"] += " Again."
        with self.assertRaisesRegex(ValueError, "MODEL_NAME"):
            stage.construct(*args)
