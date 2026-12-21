import unittest

from audio_transcript.engines import (ENGINE_IDS, engine_ready, get_engine,
                                      list_engines)
from audio_transcript.engines.base import EngineInfo


class EngineTests(unittest.TestCase):
    def test_registry_has_expected_engines(self):
        self.assertEqual(
            ENGINE_IDS,
            ("sensevoice", "paraformer", "paraformer-pytorch",
             "whisper-small", "whisper-large-v3-turbo", "whisper-large-v3",
             "openai-compat", "volcano"),
        )
        self.assertEqual(len(list_engines()), 8)

    def test_get_engine_validates_language(self):
        engine = get_engine("sensevoice", language="zh")
        self.assertEqual(engine.id, "sensevoice")
        self.assertEqual(engine.language, "zh")
        with self.assertRaises(ValueError):
            get_engine("paraformer", language="zh")  # Paraformer 仅支持 auto

    def test_default_language_is_zh(self):
        self.assertEqual(get_engine("sensevoice").language, "zh")

    def test_unknown_engine_raises(self):
        with self.assertRaises(ValueError):
            get_engine("does-not-exist")

    def test_readiness(self):
        from audio_transcript.paths import SENSEVOICE_DIR, PARAFORMER_ONNX_DIR
        for name, directory in (("sensevoice", SENSEVOICE_DIR), ("paraformer", PARAFORMER_ONNX_DIR)):
            self.assertEqual(engine_ready(name), all((directory / f).is_file()
                             for f in ("model.int8.onnx", "tokens.txt")))
        self.assertIsInstance(engine_ready("paraformer-pytorch"), bool)
        self.assertIsInstance(engine_ready("openai-compat"), bool)
        self.assertIsInstance(engine_ready("volcano"), bool)
        for engine_id in ("whisper-small", "whisper-large-v3-turbo", "whisper-large-v3"):
            self.assertIsInstance(engine_ready(engine_id), bool)

    def test_info_is_engine_info(self):
        info = list_engines()[0]
        self.assertIsInstance(info, EngineInfo)
        self.assertIn(info.id, ENGINE_IDS)
        self.assertTrue(info.languages)


if __name__ == "__main__":
    unittest.main()
