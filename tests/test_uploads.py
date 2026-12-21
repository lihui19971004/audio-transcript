import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from audio_transcript.uploads import import_recording


class UploadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_audio_and_collision(self):
        path, extracted = import_recording(self.folder, "录音.m4a", io.BytesIO(b"abc"), 3)
        self.assertFalse(extracted)
        with self.assertRaisesRegex(ValueError, "同名"):
            import_recording(self.folder, "录音.mp4", io.BytesIO(b"test"), 4)
        self.assertEqual(path.read_bytes(), b"abc")

    def test_interrupted_upload(self):
        with self.assertRaisesRegex(ValueError, "中断"):
            import_recording(self.folder, "test.mov", io.BytesIO(b"abc"), 4)
        self.assertEqual(list(self.folder.iterdir()), [])

    def video(self, audio):
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:duration=1"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac"]
        return subprocess.check_output(cmd + ["-c:v", "mpeg4", "-movflags", "frag_keyframe+empty_moov",
                                             "-f", "mp4", "pipe:1"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_only_audio_saved(self):
        data = self.video(True)
        path, extracted = import_recording(self.folder, "视频.MP4", io.BytesIO(data), len(data))
        self.assertTrue(extracted)
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "视频.m4a"])
        streams = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                           "stream=codec_type", "-of", "csv=p=0", str(path)])
        self.assertEqual(streams.strip(), b"audio")

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_no_audio(self):
        data = self.video(False)
        with self.assertRaisesRegex(ValueError, "音轨"):
            import_recording(self.folder, "silent.mp4", io.BytesIO(data), len(data))
        self.assertEqual(list(self.folder.iterdir()), [])


class WorkbenchPortTests(unittest.TestCase):
    def test_second_launch_cannot_share_first_listener(self):
        from audio_transcript.workbench import local_server
        with local_server(0) as first:
            with self.assertRaises(OSError):
                with local_server(first.server_port):
                    pass
            with local_server(first.server_port, auto=True) as second:
                self.assertNotEqual(first.server_port, second.server_port)
