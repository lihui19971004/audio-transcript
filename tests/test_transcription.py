import tempfile
import unittest
from pathlib import Path

from audio_transcript.transcription import (character_times, read_transcript,
                                            seconds, timestamp, write_html)


class TranscriptionTests(unittest.TestCase):
    def test_seconds_and_timestamp(self):
        self.assertAlmostEqual(seconds("01:02:03.500"), 3723.5)
        self.assertEqual(timestamp(16000 * 3723.5, 16000), "01:02:03.500")

    def test_character_times_are_aligned(self):
        times = character_times("你好", [("你", 0.0), ("好", 0.5)], 0.0, 1.0)
        self.assertEqual(len(times), 2)
        self.assertAlmostEqual(times[0], 0.0)
        self.assertAlmostEqual(times[1], 0.5)

    def test_read_transcript_validates_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            transcript = Path(directory) / "sample.txt"
            transcript.write_text(
                "[00:00:00.000 - 00:00:01.000] 第一句\n"
                "[00:00:02.000 - 00:00:03.000] 第二句\n",
                encoding="utf-8",
            )
            segments = read_transcript(transcript)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[1][2], "第二句")

    def test_read_transcript_rejects_invalid_text(self):
        with tempfile.TemporaryDirectory() as directory:
            transcript = Path(directory) / "sample.txt"
            transcript.write_text("not a transcript line\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_transcript(transcript)

    def test_write_html_uses_web_template(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.mp3"
            output = audio.with_suffix(".html")
            write_html(audio, output,
                       [("00:00:00.000", "00:00:01.000", "你好", [])])
            page = output.read_text(encoding="utf-8")
        self.assertIn("sample", page)
        self.assertIn(">你</span>", page)
        self.assertIn(">好</span>", page)
        self.assertNotIn("@@ROWS@@", page)


if __name__ == "__main__":
    unittest.main()
