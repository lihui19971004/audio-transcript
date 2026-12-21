from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from audio_transcript import profiles, history, workbench


class HistoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.audio = Path(folder.name) / "demo.wav"

    def test_repeated_runs_and_parent_isolation(self):
        first, second = [history.save(self.audio, {"rows": []}, model="m", limit=45) for _ in range(2)]
        for text in ("one", "two"):
            review = history.save(self.audio, text, parent=first, model="l")
        self.assertEqual(len(history.versions(self.audio)), 4)
        self.assertEqual(history.read(self.audio, review, first)[1], "two")
        with self.assertRaises(ValueError):
            history.read(self.audio, review, second)
        with self.assertRaises(ValueError):
            history.read(self.audio.with_name("other.wav"), first)

    def test_legacy_import_is_idempotent(self):
        path, key = workbench.cache_file(self.audio, "sensevoice", "zh")
        path.write_text('{"rows":[{"text":"old"}]}')
        self.audio.with_name(f"demo.wav.{key}.qa.json").write_text('[{"answer":"a"}]')
        for _ in range(2):
            workbench.import_history(self.audio)
        versions = history.versions(self.audio)
        self.assertEqual(len(versions), 2)
        self.assertEqual(next(v for v in versions if not v["parent"])["language"], "zh")

    def test_profiles(self):
        with patch.object(profiles, "PATH", self.audio.with_suffix(".json")):
            profiles.PATH.write_text("[]")
            for kind in ("llm", "llm", "volcano"):
                profiles.update(dict(kind=kind, base_url="https://example.invalid", model="m", api_key="test-secret"))
            items = profiles.public()
            self.assertEqual(len(items), 3)
            self.assertNotIn("test-secret", json.dumps(items))
            item = dict(items[0], api_key="", name="edited")
            profiles.update(item)
            self.assertEqual(profiles.resolve(item["id"], "llm")["api_key"], "test-secret")
            with self.assertRaises(ValueError):
                profiles.update(dict(item, base_url="https://changed.invalid"))
            profiles.update(dict(id=item["id"], delete=True))
            self.assertEqual(len(profiles.public()), 2)
