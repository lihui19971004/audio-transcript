import unittest

from audio_transcript.doctor import diagnose


class DoctorTests(unittest.TestCase):
    def test_diagnose_returns_checks(self):
        checks = diagnose()
        self.assertGreaterEqual(len(checks), 4)
        names = {check["name"] for check in checks}
        self.assertIn("Python ≥ 3.11", names)
        self.assertIn("FFmpeg 可用", names)
        self.assertTrue(any(name.startswith("识别模型：") for name in names))
        for check in checks:
            self.assertIsInstance(check["ok"], bool)
            self.assertIn("detail", check)


if __name__ == "__main__":
    unittest.main()
