import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from audio_transcript import models
from audio_transcript.workbench import export_qa, local_audio, offline_models, paragraph_groups


def row(start, end, text):
    return {"start": start, "end": end, "text": text,
            "at": [start] * len(text)}


class WorkbenchTests(unittest.TestCase):
    def test_paragraph_groups_splits_on_pause(self):
        rows = [row(0.0, 1.0, "第一句。"), row(5.0, 6.0, "第二句。")]
        groups = list(paragraph_groups(rows, 45))
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0][0]["text"], "第一句。")

    def test_paragraph_groups_keeps_short_continuous_text(self):
        rows = [row(0.0, 1.0, "第一句"), row(1.2, 2.0, "接着")]
        groups = list(paragraph_groups(rows, 220))
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)

    def test_export_qa_escapes_user_text(self):
        page = export_qa([{"category": "<分类>", "question": "<问题>",
                           "answer": "a & b", "start": 1.5}])
        self.assertIn("&lt;分类&gt;", page)
        self.assertIn("&lt;问题&gt;", page)
        self.assertIn("a &amp; b", page)

    def test_local_audio_rejects_traversal(self):
        with self.assertRaises(ValueError):
            local_audio("../outside.mp3")
        with self.assertRaises(ValueError):
            local_audio("missing-file.mp3")


class OfflineModelInfoTests(unittest.TestCase):
    """模型设置面板需要同时给出「已占用」和「待下载」两种大小。"""

    def _catalog(self, tmp):
        folder = Path(tmp)
        installed = folder / "installed"
        installed.mkdir()
        (installed / "model.bin").write_bytes(b"x" * 1000)
        return {
            "demo": models.ModelSpec(
                id="demo", name="Demo", directory=installed, engine="sensevoice",
                files=(models.ModelFile("model.bin", "http://example/demo", 1000, None),),
            ),
            "silero-vad": replace(models.CATALOG["silero-vad"], directory=folder / "vad"),
        }

    def test_installed_model_reports_disk_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = self._catalog(tmp)
            with mock.patch.dict(models.CATALOG, catalog, clear=True):
                items = offline_models()
        item = items["demo"]
        self.assertTrue(item["installed"])
        self.assertEqual(item["installed_size"], 1000)
        # 语音活动检测模型还没下载，只计算待下载部分
        self.assertEqual(item["size"], 643854)

    def test_installed_size_is_zero_without_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = self._catalog(tmp)
            empty = Path(tmp) / "empty"
            empty.mkdir()
            catalog["demo"] = replace(catalog["demo"], directory=empty)
            with mock.patch.dict(models.CATALOG, catalog, clear=True):
                items = offline_models()
        item = items["demo"]
        self.assertFalse(item["installed"])
        self.assertEqual(item["installed_size"], 0)
        self.assertEqual(item["size"], 1000 + 643854)


if __name__ == "__main__":
    unittest.main()
