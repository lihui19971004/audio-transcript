import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio_transcript import usage


class UsageTests(unittest.TestCase):
    def test_workbench_only_and_partial_reporting(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(usage, "LOG", Path(folder) / "log"):
            usage.record("summary", "ignored")
            self.assertFalse(usage.LOG.exists())
            token = usage.enabled.set(True)
            try:
                usage.record("summary", "a", {"usage": {"prompt_tokens": 8, "completion_tokens": 2}})
                usage.record("summary", "a", {"usage": {"total_tokens": 20}})
                usage.record("summary", "a", {"content": "private"})
                usage.record("local", "b")
            finally:
                usage.enabled.reset(token)
            self.assertNotIn("private", usage.LOG.read_text())
            data = usage.report()
            self.assertEqual(len(data["days"]), 30)
            self.assertEqual(sum(data["days"].values()), 4)
            self.assertEqual(sum(filter(None, data["tokens"].values())), 30)
            self.assertEqual(data["models"][0]["tokens_reported"], 2)
            self.assertEqual(data["models"][0]["incoming"], 8)
            self.assertNotIn("tokens", data["models"][1])

    def test_report_splits_cost_by_category(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(usage, "LOG", Path(folder) / "log"):
            token = usage.enabled.set(True)
            try:
                # AI 总结：1M 输入 + 1M 输出（DeepSeek flash）
                usage.record("AI 总结", "deepseek-v4-flash-ga-260731",
                             {"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}})
                # 在线语音：豆包按音频计价
                usage.record("在线识别", "doubao-seed-2-1-lite-260915",
                             {"usage": {"prompt_tokens": 22_500, "completion_tokens": 15_000}})
                # 本地转录免费
                usage.record("本地转录", "SenseVoice")
            finally:
                usage.enabled.reset(token)
            data = usage.report()
        summary = data["totals"]["summary"]
        speech = data["totals"]["speech"]
        self.assertAlmostEqual(summary["cost"], 5.0)
        self.assertAlmostEqual(summary["peak"], 10.0)
        self.assertAlmostEqual(speech["cost"], 0.3105, places=4)
        self.assertAlmostEqual(speech["peak"], 0.3105, places=4)
        self.assertEqual(data["totals"]["free"]["cost"], 0.0)
        self.assertEqual(data["unpriced"], 0)
        self.assertIn("DeepSeek", data["note"])
        kinds = {(m["kind"], m["model"]) for m in data["models"]}
        self.assertIn(("在线识别", "doubao-seed-2-1-lite-260915"), kinds)

    def test_unpriced_service_is_flagged(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(usage, "LOG", Path(folder) / "log"):
            token = usage.enabled.set(True)
            try:
                usage.record("在线识别", "whisper-1",
                             {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}})
            finally:
                usage.enabled.reset(token)
            data = usage.report()
            self.assertEqual(data["unpriced"], 1)
            self.assertEqual(data["totals"]["speech"]["cost"], 0.0)
