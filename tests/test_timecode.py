import unittest

from audio_transcript.timecode import format_seconds, seconds, timestamp


class TimecodeTests(unittest.TestCase):
    def test_seconds(self):
        self.assertAlmostEqual(seconds("01:02:03.500"), 3723.5)

    def test_timestamp_sample_based(self):
        self.assertEqual(timestamp(16000 * 3723.5, 16000), "01:02:03.500")

    def test_format_seconds(self):
        self.assertEqual(format_seconds(0.0), "00:00:00.000")
        self.assertEqual(format_seconds(3723.5), "01:02:03.500")
        self.assertEqual(format_seconds(2.5), "00:00:02.500")


if __name__ == "__main__":
    unittest.main()
