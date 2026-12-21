import tempfile
import unittest
from pathlib import Path

from audio_transcript.hotwords import apply_corrections, load_corrections


class HotwordTests(unittest.TestCase):
    def test_apply_corrections(self):
        corrections = {"投点": "头肩", "abc": "XYZ"}
        self.assertEqual(apply_corrections("投点abc", corrections), "头肩XYZ")
        self.assertEqual(apply_corrections("", corrections), "")
        self.assertEqual(apply_corrections("无关文本", {}), "无关文本")

    def test_load_corrections_parses_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hotwords.txt"
            path.write_text(
                "# comment\n投点=头肩\n 续创 = 旭创\nplain term\n\n",
                encoding="utf-8",
            )
            corrections = load_corrections(path)
        self.assertEqual(corrections, {"投点": "头肩", "续创": "旭创"})

    def test_load_missing_file_returns_empty(self):
        self.assertEqual(load_corrections(Path("/nonexistent/hotwords.txt")), {})


if __name__ == "__main__":
    unittest.main()
