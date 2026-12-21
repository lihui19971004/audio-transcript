import unittest
from datetime import datetime

from audio_transcript import pricing


BEIJING = pricing.BEIJING


def _report(kind, model, incoming, outgoing):
    return pricing.estimate(kind, model, incoming, outgoing)


class PriceTableTests(unittest.TestCase):
    def test_peak_windows(self):
        # 2026-12-16 是周三
        self.assertTrue(pricing.is_peak(datetime(2026, 12, 16, 10, 0, tzinfo=BEIJING)))
        self.assertTrue(pricing.is_peak(datetime(2026, 12, 16, 15, 0, tzinfo=BEIJING)))
        self.assertFalse(pricing.is_peak(datetime(2026, 12, 16, 8, 30, tzinfo=BEIJING)))
        self.assertFalse(pricing.is_peak(datetime(2026, 12, 16, 12, 30, tzinfo=BEIJING)))
        self.assertFalse(pricing.is_peak(datetime(2026, 12, 16, 20, 0, tzinfo=BEIJING)))
        # 周六全天空闲
        self.assertFalse(pricing.is_peak(datetime(2026, 12, 19, 10, 0, tzinfo=BEIJING)))

    def test_category_mapping(self):
        self.assertEqual(pricing.category_of("AI 总结"), "summary")
        self.assertEqual(pricing.category_of("在线识别"), "speech")
        self.assertEqual(pricing.category_of("本地转录"), "free")
        self.assertEqual(pricing.category_of("其他"), "other")

    def test_deepseek_flash_off_peak(self):
        low, high, priced = _report("AI 总结", "deepseek-v4-flash-ga-260731", 1_000_000, 1_000_000)
        self.assertTrue(priced)
        self.assertAlmostEqual(low, 1.0 + 4.0)      # 未命中输入 1 元 + 输出 4 元
        self.assertAlmostEqual(high, 2.0 + 8.0)     # 高峰翻倍

    def test_deepseek_pro_is_more_expensive(self):
        flash = _report("AI 总结", "deepseek-v4-flash-ga-260731", 1_000_000, 0)
        pro = _report("AI 总结", "deepseek-v4-pro-0813", 1_000_000, 0)
        self.assertAlmostEqual(pro[0], 4.5)
        self.assertGreater(pro[0], flash[0])

    def test_doubao_audio_pricing(self):
        """1 小时录音约 22500 音频 token + 15000 输出 token ≈ 0.31 元。"""
        low, high, priced = _report("在线识别", "doubao-seed-2-1-lite-260915", 22_500, 15_000)
        self.assertTrue(priced)
        self.assertEqual(low, high)                 # 豆包无峰谷
        self.assertAlmostEqual(low, 0.3105, places=4)

    def test_local_transcription_is_free(self):
        self.assertEqual(_report("本地转录", "SenseVoice", None, None), (0.0, 0.0, True))

    def test_unknown_service_is_not_priced(self):
        self.assertEqual(_report("在线识别", "whisper-1", 1000, 500)[2], False)

    def test_note_mentions_sources(self):
        self.assertIn("DeepSeek", pricing.note())
        self.assertIn("火山方舟", pricing.note())


if __name__ == "__main__":
    unittest.main()
