import base64
import io
import json
import shutil
import wave
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from audio_transcript.config import volc_asr_settings
from audio_transcript.engines.volcano import (FileUploadError,
                                              VolcanoEngine, _parse_timestamp,
                                              file_transfer_ready)


def _engine():
    return VolcanoEngine(
        language="zh",
        settings={"api_key": "k", "base_url": "http://x", "model": "m"},
        progress=lambda *a, **k: None,
    )


class VolcanoTests(unittest.TestCase):
    def test_inline_timestamps(self):
        rows = _engine()._parse("[00:01]甲[00:03.50]乙 [无语音][00:05]丙", None,
                                offset=300, duration=8)
        self.assertEqual([row[2] for row in rows], ["甲", "乙", "丙"])
        self.assertEqual(rows[1][:2], ("00:05:03.500", "00:05:05.000"))

    def test_parse_timestamp(self):
        self.assertEqual(_parse_timestamp("00:00"), 0.0)
        self.assertEqual(_parse_timestamp("01:02"), 62.0)
        self.assertEqual(_parse_timestamp("01:02:03"), 3723.0)

    def test_parse_segments(self):
        text = "[00:00] 你好\n[00:03] 世界"
        with mock.patch("audio_transcript.engines.volcano.media_duration", return_value=10.0):
            segments = _engine()._parse(text, Path("x.mp3"))
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][2], "你好")
        self.assertEqual(segments[0][0], "00:00:00.000")
        self.assertEqual(segments[0][1], "00:00:03.000")
        self.assertEqual(segments[1][1], "00:00:10.000")

    def test_parse_no_timestamps(self):
        text = "没有时间戳的文本"
        with mock.patch("audio_transcript.engines.volcano.media_duration", return_value=5.0):
            segments = _engine()._parse(text, Path("x.mp3"))
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][2], "没有时间戳的文本")

    def test_parse_word_timestamps(self):
        """豆包实际返回逐字时间戳，必须剥离标记并保留字级对齐。"""
        text = ("[00:00.63-00:00.96]开[00:00.96-00:01.20]放[00:01.20-00:01.44]时"
                "[00:01.44-00:01.80]间[00:01.80-00:02.10]点。")
        rows = _engine()._parse(text, None, duration=5.6)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], "开放时间点。")
        self.assertEqual(rows[0][0], "00:00:00.630")
        self.assertEqual(rows[0][1], "00:00:02.100")
        tokens = rows[0][3]
        self.assertEqual([t for t, _ in tokens], ["开", "放", "时", "间", "点。"])
        self.assertEqual([o for _, o in tokens][0], 0.0)
        self.assertAlmostEqual([o for _, o in tokens][-1], 1.17, places=3)

    def test_parse_word_timestamps_splits_on_gap(self):
        text = ("[00:00.00-00:00.30]你[00:00.30-00:00.60]好"
                "[00:05.00-00:05.30]世[00:05.30-00:05.60]界")
        rows = _engine()._parse(text, None, duration=6.0)
        self.assertEqual([r[2] for r in rows], ["你好", "世界"])
        self.assertEqual(rows[0][0], "00:00:00.000")
        self.assertEqual(rows[0][1], "00:00:00.600")
        self.assertEqual(rows[1][0], "00:00:05.000")
        self.assertEqual(rows[1][3][0], ("世", 0.0))

    def test_parse_offset_applies_to_word_timestamps(self):
        text = "[00:00.10-00:00.40]甲[00:00.40-00:00.70]乙[00:00.70-00:01.00]丙"
        rows = _engine()._parse(text, None, offset=30.0, duration=2.0)
        self.assertEqual(rows[0][2], "甲乙丙")
        self.assertEqual(rows[0][0], "00:00:30.100")

    def test_parse_short_line_format_still_works(self):
        """少于 3 个逐字时间戳时回落到按行解析。"""
        text = "[00:00] 你好\n[00:03] 世界"
        with mock.patch("audio_transcript.engines.volcano.media_duration", return_value=10.0):
            rows = _engine()._parse(text, Path("x.mp3"))
        self.assertEqual([r[2] for r in rows], ["你好", "世界"])
        self.assertEqual(rows[0][1], "00:00:03.000")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_big_wav_streams_and_merges_without_network(self):
        from audio_transcript.engines.volcano import MAX_INLINE_BYTES, RATE

        frames = 810 * RATE
        sizes, progress = [], []

        def response(request, **kwargs):
            payload = json.loads(request.data)
            self.assertLess(len(request.data), MAX_INLINE_BYTES)
            url = payload["input"][0]["content"][0]["audio_url"]
            self.assertTrue(url.startswith("data:audio/wav;base64,"))
            with wave.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as wav:
                self.assertEqual(wav.getframerate(), RATE)
                sizes.append(wav.getnframes())
            return io.BytesIO(b'{"output_text":"[00:00] start\\n[00:02] end"}')

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", ""))
                wav.writeframes(bytes(frames * 2))
            self.assertGreater(path.stat().st_size, MAX_INLINE_BYTES)
            with mock.patch("audio_transcript.engines.volcano.file_transfer_ready",
                            return_value=False), \
                    mock.patch("urllib.request.urlopen", side_effect=response):
                rows = _engine().transcribe_file(path, progress=lambda msg, **kw: progress.append(msg))
            self.assertEqual(path.stat().st_size, frames * 2 + 44)
        self.assertEqual(len(sizes), 3)
        self.assertEqual(sum(sizes), frames)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1][1], "00:13:30.000")
        self.assertTrue(all(a[1] == b[0] for a, b in zip(rows, rows[1:])))
        self.assertIn("第 3 段", progress[-1])

    def test_parse_offsets_and_invalid_times(self):
        rows = _engine()._parse("[00:00] A\n[00:00] B\n[00:06] C", None, offset=30, duration=5)
        self.assertEqual(rows[0][:3], ("00:00:30.000", "00:00:35.000", "A B C"))

    def test_workbench_resume(self):
        from audio_transcript.recording_plan import RecordingPlan

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
                "audio_transcript.recording_plan.media_duration", return_value=600
        ), mock.patch("audio_transcript.engines.volcano.media_duration", return_value=600), mock.patch(
                "audio_transcript.engines.volcano._wav_chunks",
                side_effect=lambda _: (part for part in [(0, 298, b"first"), (298, 298, b"second"), (596, 4, b"last")])
        ), mock.patch("audio_transcript.engines.volcano.file_transfer_ready", return_value=False):
            audio = Path(tmp) / "demo.wav"
            audio.touch()
            engine = _engine()
            profile = dict(engine.settings, id="model1")
            engine.checkpoint = RecordingPlan(audio, profile, "zh")
            with mock.patch.object(engine, "_request", side_effect=["[00:00] A", ValueError("offline")]):
                with self.assertRaisesRegex(ValueError, "第 2 段"):
                    engine.transcribe_file(audio, progress=mock.Mock())
            self.assertEqual(RecordingPlan(audio, profile, "en").count, 0)
            engine.checkpoint = RecordingPlan(audio, profile, "zh")
            self.assertEqual(engine.checkpoint.describe()["completed"], 1)
            with mock.patch.object(engine, "_request", side_effect=["[00:00] B", "[00:00] C"]) as call:
                rows = engine.transcribe_file(audio, progress=mock.Mock())
            self.assertEqual([c.args[0] for c in call.call_args_list], [b"second", b"last"])
            self.assertEqual([r[2] for r in rows], ["A", "B", "C"])
            self.assertEqual(rows[-1][1], "00:10:00.000")
            engine.checkpoint.clear()
            self.assertFalse(engine.checkpoint.path.exists())

    def test_extract_text(self):
        self.assertEqual(_engine()._extract_text({"output_text": "  文本  "}), "文本")
        self.assertEqual(_engine()._extract_text({"output": [{"content": [{"text": "a"}]}]}), "a")
        self.assertEqual(_engine()._extract_text({}), "")


class VolcSettingsTests(unittest.TestCase):
    def test_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = volc_asr_settings(path)
        self.assertEqual(settings["base_url"], "https://ark.cn-beijing.volces.com/api/v3")
        self.assertEqual(settings["model"], "doubao-seed-2-1-lite-260915")
        self.assertEqual(settings["api_key"], "")


class VolcFilesApiTests(unittest.TestCase):
    def test_file_transfer_thresholds(self):
        from audio_transcript.engines.volcano import MAX_FILE_BYTES, MAX_FILE_SECONDS

        self.assertTrue(file_transfer_ready(1_000_000, 900))
        self.assertFalse(file_transfer_ready(MAX_FILE_BYTES + 1, 900))
        self.assertFalse(file_transfer_ready(1_000_000, MAX_FILE_SECONDS + 1))
        self.assertFalse(file_transfer_ready(1_000_000, 0.0))

    def test_multipart_encodes_purpose_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "voice.mp3"
            audio.write_bytes(b"FAKEAUDIO")
            body = _engine()._multipart("BOUNDARY", audio)
        self.assertIn(b'name="purpose"', body)
        self.assertIn(b"user_data", body)
        self.assertIn(b'name="file"; filename="voice.mp3"', body)
        self.assertIn(b"FAKEAUDIO", body)
        self.assertTrue(body.endswith(b"--BOUNDARY--\r\n"))

    def test_upload_path_sends_file_id_instead_of_audio(self):
        seen = {}

        def fake(request, **kwargs):
            url = request.full_url
            if url.endswith("/files"):
                seen["upload"] = request.data
                return io.BytesIO(json.dumps({"id": "file-1", "status": "processing"}).encode())
            if url.endswith("/files/file-1"):
                return io.BytesIO(json.dumps({"id": "file-1", "status": "active"}).encode())
            if url.endswith("/responses"):
                seen["content"] = json.loads(request.data)["input"][0]["content"]
                return io.BytesIO(json.dumps(
                    {"output_text": "[00:00] 你好\n[00:05] 世界"}).encode())
            raise AssertionError(f"unexpected request: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "long.mp3"
            audio.write_bytes(b"FAKEAUDIO")
            engine = _engine()
            with mock.patch("audio_transcript.engines.volcano.media_duration", return_value=900), \
                    mock.patch("urllib.request.urlopen", side_effect=fake):
                rows = engine.transcribe_file(audio, progress=lambda *a, **k: None)

        self.assertIn(b"user_data", seen["upload"])
        self.assertEqual(seen["content"][0], {"type": "input_audio", "file_id": "file-1"})
        self.assertNotIn("audio_url", seen["content"][0])
        self.assertEqual(rows[0][0], "00:00:00.000")
        self.assertEqual(rows[0][2], "你好")
        self.assertEqual(rows[-1][1], "00:15:00.000")

    def test_upload_failure_falls_back_to_chunks(self):
        messages = []
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "long.mp3"
            audio.write_bytes(b"FAKEAUDIO")
            engine = _engine()
            with mock.patch("audio_transcript.engines.volcano.media_duration", return_value=900), \
                    mock.patch.object(engine, "_transcribe_by_file",
                                      side_effect=FileUploadError("HTTP 503")), \
                    mock.patch("audio_transcript.engines.volcano._wav_chunks",
                               side_effect=lambda _: (part for part in [(0.0, 30.0, b"chunk")])), \
                    mock.patch.object(engine, "_request", return_value="[00:00] A"):
                rows = engine.transcribe_file(audio, progress=lambda msg, **kw: messages.append(msg))

        self.assertEqual([row[2] for row in rows], ["A"])
        self.assertTrue(any("整段上传不可用" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
