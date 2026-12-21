import tempfile
import unittest
from pathlib import Path
from unittest import mock

import audio_transcript.engines.whisper as whisper_module
from audio_transcript.engines.whisper import (WhisperLargeEngine,
                                              WhisperSmallEngine,
                                              WhisperTurboEngine)
from audio_transcript.models import CATALOG, is_ready


def _engine(cls=WhisperTurboEngine):
    return cls(language="zh", progress=lambda *a, **k: None)


class _Word:
    def __init__(self, word, start):
        self.word = word
        self.start = start


class _Segment:
    def __init__(self, text, words):
        self.text = text
        self.words = words


class _FakeModel:
    def __init__(self, segments, calls=None):
        self.segments = segments
        self.calls = calls if calls is not None else []

    def transcribe(self, samples, **kwargs):
        self.calls.append(kwargs)
        return iter(self.segments), None


class WhisperCatalogTests(unittest.TestCase):
    def test_catalog_exposes_three_whisper_models(self):
        for model_id in ("whisper-small", "whisper-large-v3-turbo", "whisper-large-v3"):
            self.assertIn(model_id, CATALOG)
            self.assertEqual(CATALOG[model_id].engine, model_id)

    def test_whisper_models_not_ready_before_download(self):
        self.assertFalse(is_ready("whisper-small"))
        self.assertFalse(is_ready("whisper-large-v3"))

    def test_small_spec_lists_ct2_files(self):
        names = [mf.name for mf in CATALOG["whisper-small"].files]
        self.assertEqual(names, ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])

    def test_large_spec_includes_preprocessor(self):
        names = [mf.name for mf in CATALOG["whisper-large-v3"].files]
        self.assertIn("preprocessor_config.json", names)
        self.assertIn("vocabulary.json", names)


class WhisperEngineTests(unittest.TestCase):
    def test_ids_and_languages(self):
        self.assertEqual(WhisperSmallEngine.id, "whisper-small")
        self.assertEqual(WhisperTurboEngine.id, "whisper-large-v3-turbo")
        self.assertEqual(WhisperLargeEngine.id, "whisper-large-v3")
        for cls in (WhisperSmallEngine, WhisperTurboEngine, WhisperLargeEngine):
            self.assertEqual(cls.kind, "offline")
            self.assertIn("zh", cls.languages)
            with self.assertRaises(ValueError):
                cls(language="fr")

    def test_ready_requires_runtime_and_files(self):
        with mock.patch.object(whisper_module, "find_spec", return_value=None):
            self.assertFalse(WhisperTurboEngine.is_ready())
        with mock.patch.object(whisper_module, "find_spec", return_value=object()), \
                mock.patch.object(WhisperTurboEngine, "model_dir", Path("/nonexistent")):
            self.assertFalse(WhisperTurboEngine.is_ready())

    def test_load_without_runtime_raises(self):
        with mock.patch.object(whisper_module, "find_spec", return_value=None):
            with self.assertRaises(ValueError):
                _engine()._load()

    def test_recognize_maps_words_to_tokens(self):
        model = _FakeModel([_Segment("你好", [_Word("你", 0.0), _Word("好", 0.5)])])
        engine = _engine()
        engine._recognizer = model
        engine._backend = "faster_whisper"
        engine._language = "zh"
        content, tokens = engine.recognize([0.0] * 16000, 16000)
        self.assertEqual(content, "你好")
        self.assertEqual(tokens, [("你", 0.0), ("好", 0.5)])
        kwargs = model.calls[0]
        self.assertTrue(kwargs["word_timestamps"])
        self.assertFalse(kwargs["condition_on_previous_text"])

    def test_recognize_joins_cjk_without_spaces(self):
        model = _FakeModel([_Segment("你好", [_Word("你好", 0.0)]),
                            _Segment("世界", [_Word("世界", 1.0)])])
        engine = _engine()
        engine._recognizer = model
        engine._backend = "faster_whisper"
        engine._language = "zh"
        content, tokens = engine.recognize([0.0] * 16000, 16000)
        self.assertEqual(content, "你好世界")
        self.assertEqual(len(tokens), 2)

    def test_recognize_keeps_space_between_english_words(self):
        model = _FakeModel([_Segment("hello", [_Word("hello", 0.0)]),
                            _Segment("world", [_Word("world", 0.5)])])
        engine = _engine()
        engine._recognizer = model
        engine._backend = "faster_whisper"
        engine._language = "en"
        content, _tokens = engine.recognize([0.0] * 16000, 16000)
        self.assertEqual(content, "hello world")

    def test_short_samples_return_empty(self):
        engine = _engine()
        engine._recognizer = _FakeModel([])
        self.assertEqual(engine.recognize([0.0] * 100, 16000), ("", []))

    def test_auto_language_passes_none(self):
        engine = _engine()
        engine._recognizer = _FakeModel([])
        engine._backend = "faster_whisper"
        engine._language = None
        with mock.patch.object(engine, "_transcribe", return_value=("x", [])) as call:
            engine.recognize([0.0] * 16000, 16000)
        self.assertIsNone(engine._language)

    def test_recognize_before_load_raises(self):
        with self.assertRaises(ValueError):
            _engine().recognize([0.0] * 16000, 16000)


class WhisperWhisperxBackendTests(unittest.TestCase):
    def test_whisperx_dict_segments(self):
        class FakeWhisperx:
            def transcribe(self, samples, **kwargs):
                return {"segments": [
                    {"text": "你好", "words": [{"word": "你", "start": 0.0},
                                               {"word": "好", "start": 0.4}]},
                ]}

        engine = _engine()
        engine._recognizer = FakeWhisperx()
        engine._backend = "whisperx"
        engine._language = "zh"
        content, tokens = engine.recognize([0.0] * 16000, 16000)
        self.assertEqual(content, "你好")
        self.assertEqual(tokens, [("你", 0.0), ("好", 0.4)])

    def test_whisperx_without_words_still_returns_text(self):
        class FakeWhisperx:
            def transcribe(self, samples, **kwargs):
                return {"segments": [{"text": "纯文本"}]}

        engine = _engine()
        engine._recognizer = FakeWhisperx()
        engine._backend = "whisperx"
        engine._language = "zh"
        content, tokens = engine.recognize([0.0] * 16000, 16000)
        self.assertEqual(content, "纯文本")
        self.assertEqual(tokens, [])


if __name__ == "__main__":
    unittest.main()
