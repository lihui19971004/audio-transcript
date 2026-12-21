import unittest
from unittest.mock import patch

from audio_transcript.alignment import align
from audio_transcript.workbench import calibrate_volcano


class AlignmentTests(unittest.TestCase):
    def test_pauses_clock_tags_and_word_changes(self):
        source = [dict(text="今天开会[00:07]讨论 AI 方案[无语音]", start=4)]
        ref = [dict(text="今天开会", at=[1, 1.2, 1.4, 1.6], end=2),
               dict(text="讨论新方案", at=[12, 12.3, 12.6, 13, 13.3], end=13.6)]
        rows, starts = align(source, ref)
        self.assertEqual(starts, {4: 1})
        self.assertEqual([r["text"] for r in rows], ["今天开会", "讨论 AI 方案"])
        self.assertLess(rows[0]["end"], 2)
        self.assertEqual(rows[1]["at"][0], 12)
        self.assertEqual(len(rows[1]["at"]), 6)
        self.assertEqual(rows[1]["at"], sorted(rows[1]["at"]))

    def test_unrelated_audio(self):
        self.assertIsNone(align([dict(text="今天开会")], [dict(text="明天放假", at=[1,2,3,4])]))

    @patch("audio_transcript.workbench.history.versions", return_value=[])
    @patch("audio_transcript.workbench.engine_ready", return_value=False)
    def test_no_model_keeps_cloud_rows(self, *_):
        rows = [dict(text="保留原文")]
        result, note = calibrate_volcano(None, rows, "zh", lambda _: None)
        self.assertIs(result, rows)
        self.assertIn("豆包时间戳", note)
