"""WhisperX / faster-whisper engines (CTranslate2 Whisper models).

WhisperX 的转写核心就是 faster-whisper，这里直接用同一套 CTranslate2 模型，
以保持依赖轻量（WhisperX 额外的词级对齐和说话人分离需要 pyannote 与
HuggingFace token）。若同时装了 ``whisperx``，优先用它加载。

Whisper 是自回归模型，长录音必须切成短片段喂入；本工作台的 VAD 分段
（每段不超过 18 秒）正好满足这个要求，因此不需要额外的滑窗逻辑。
"""

from __future__ import annotations

import re
from importlib.util import find_spec

from ..paths import WHISPER_LARGE_DIR, WHISPER_SMALL_DIR, WHISPER_TURBO_DIR
from .base import ASREngine

SMALL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
LARGE_FILES = ("config.json", "model.bin", "preprocessor_config.json",
               "tokenizer.json", "vocabulary.json")

CJK_SPACE = re.compile(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])")


def _library():
    """返回可用的 Whisper 运行时；faster-whisper 是 WhisperX 的转写核心。"""
    if find_spec("whisperx") is not None:
        return "whisperx"
    if find_spec("faster_whisper") is not None:
        return "faster_whisper"
    return ""


class _WhisperEngine(ASREngine):
    kind = "offline"
    languages = ("auto", "zh", "en", "yue", "ja", "ko")
    model_dir = None
    model_files = LARGE_FILES
    requires = ("numpy", "sherpa_onnx")
    requires_any = ("whisperx", "faster_whisper")

    @classmethod
    def is_ready(cls) -> bool:
        if not _library():
            return False
        return all((cls.model_dir / name).is_file() for name in cls.model_files)

    def _load(self):
        library = _library()
        if not library:
            raise ValueError("Whisper 引擎需要 faster-whisper，请先安装 whisperx 或 faster-whisper")
        if not all((self.model_dir / name).is_file() for name in self.model_files):
            raise ValueError(f"{self.name} 的模型文件不完整，请先下载模型")
        language = None if self.language == "auto" else self.language
        self._language = language
        if library == "whisperx":
            import whisperx

            self._recognizer = whisperx.load_model(
                str(self.model_dir), device="cpu", compute_type="int8", language=language,
            )
            self._backend = "whisperx"
        else:
            from faster_whisper import WhisperModel

            self._recognizer = WhisperModel(
                str(self.model_dir), device="cpu", compute_type="int8",
            )
            self._backend = "faster_whisper"

    def recognize(self, samples, rate):
        if self._recognizer is None:
            raise ValueError(f"{self.name} 尚未加载")
        if len(samples) < rate // 10:
            return "", []
        return self._transcribe(samples)

    def _transcribe(self, samples):
        if self._backend == "whisperx":
            result = self._recognizer.transcribe(
                samples, batch_size=8, language=self._language, print_progress=False,
            )
            segments = result.get("segments") or []
            parts, tokens = [], []
            for segment in segments:
                text = (segment.get("text") or "").strip()
                if not text:
                    continue
                parts.append(text)
                for word in segment.get("words") or ():
                    value = (word.get("word") or "").strip()
                    if value:
                        tokens.append((value, float(word.get("start") or 0.0)))
            return self._join(parts, tokens)

        segments, _info = self._recognizer.transcribe(
            samples,
            language=self._language,
            task="transcribe",
            beam_size=5,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        parts, tokens = [], []
        for segment in segments:
            text = (segment.text or "").strip()
            if not text:
                continue
            parts.append(text)
            for word in getattr(segment, "words", None) or ():
                value = (word.word or "").strip()
                if value:
                    tokens.append((value, float(word.start)))
        return self._join(parts, tokens)

    @staticmethod
    def _join(parts, tokens):
        content = " ".join(" ".join(parts).split())
        content = CJK_SPACE.sub("", content)
        return content, tokens


class WhisperSmallEngine(_WhisperEngine):
    id = "whisper-small"
    name = "WhisperX small"
    model_dir = WHISPER_SMALL_DIR
    model_files = SMALL_FILES
    description = "约 480MB，CPU 上最快；英文/多语言长录音的轻量选择。"


class WhisperTurboEngine(_WhisperEngine):
    id = "whisper-large-v3-turbo"
    name = "WhisperX large-v3-turbo"
    model_dir = WHISPER_TURBO_DIR
    model_files = LARGE_FILES
    description = "约 1.6GB，速度与精度均衡，推荐默认。"


class WhisperLargeEngine(_WhisperEngine):
    id = "whisper-large-v3"
    name = "WhisperX large-v3"
    model_dir = WHISPER_LARGE_DIR
    model_files = LARGE_FILES
    description = "约 3.1GB，多语言最高精度，占用最大。"
