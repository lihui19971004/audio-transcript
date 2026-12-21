import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from audio_transcript.config import (asr_settings, llm_settings, mask_secret,
                                     parse_env_file, update_env_file)


class ConfigTests(unittest.TestCase):
    def test_parse_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# comment\nA=1\nB='two'\n\n", encoding="utf-8")
            self.assertEqual(parse_env_file(path), {"A": "1", "B": "two"})

    def test_parse_missing_file(self):
        self.assertEqual(parse_env_file(Path("/nonexistent/.env")), {})

    def test_update_env_file_preserves_and_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# comment\nA=1\nB=2\n", encoding="utf-8")
            update_env_file({"B": "22", "C": "3"}, path)
            self.assertEqual(
                parse_env_file(path), {"A": "1", "B": "22", "C": "3"}
            )
            self.assertIn("# comment", path.read_text(encoding="utf-8"))

    def test_asr_settings_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = asr_settings(path)
        self.assertEqual(settings["base_url"], "https://api.openai.com/v1")
        self.assertEqual(settings["model"], "whisper-1")
        self.assertEqual(settings["api_key"], "")

    def test_asr_settings_from_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("ASR_API_KEY=sk-test\nASR_MODEL=gpt-4o-transcribe\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = asr_settings(path)
        self.assertEqual(settings["api_key"], "sk-test")
        self.assertEqual(settings["model"], "gpt-4o-transcribe")

    def test_llm_settings_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = llm_settings(path)
        self.assertEqual(settings["model"], "deepseek-v4-flash-ga-260731")
        self.assertIn("ark.cn-beijing.volces.com", settings["base_url"])

    def test_mask_secret(self):
        self.assertEqual(mask_secret(""), "")
        self.assertEqual(mask_secret("abc"), "***")
        self.assertEqual(mask_secret("sk-1234567890"), "***7890")


if __name__ == "__main__":
    unittest.main()
