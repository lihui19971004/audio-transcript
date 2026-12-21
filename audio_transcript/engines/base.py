"""ASR engine abstraction.

Every transcription backend (an offline model or an online API) implements
:class:`ASREngine`. The shared pipeline in :mod:`audio_transcript.transcription`
only talks to this interface, so adding a new backend never touches the UI or
the VAD/FFmpeg logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class EngineInfo:
    id: str
    name: str
    kind: str
    languages: tuple[str, ...]
    description: str = ""


class ASREngine(ABC):
    """A pluggable speech-recognition engine."""

    id: str = ""
    name: str = ""
    kind: str = "offline"  # "offline" | "online"
    languages: tuple[str, ...] = ()
    description: str = ""
    # Online engines transcribe whole files instead of PCM chunks.
    supports_file_transcription: bool = False
    # Importable modules this engine needs (all of them).
    requires: tuple[str, ...] = ("numpy", "sherpa_onnx")
    # Importable modules of which at least one must be present.
    requires_any: tuple[str, ...] = ()

    def __init__(self, *, language: str, progress=print):
        if language not in self.languages:
            raise ValueError(
                f"{self.id} 不支持语言 {language}，可选：{', '.join(self.languages)}"
            )
        self.language = language
        self.progress = progress
        self._recognizer = None

    @classmethod
    def is_ready(cls) -> bool:
        """Whether the model files and dependencies for this engine are present."""
        return False

    @classmethod
    def info(cls) -> EngineInfo:
        return EngineInfo(cls.id, cls.name, cls.kind, cls.languages, cls.description)

    @abstractmethod
    def _load(self):
        """Build the underlying recognizer. Called once via :meth:`ensure_loaded`."""

    def ensure_loaded(self):
        if self._recognizer is None:
            self.progress(f"正在加载 {self.name}…", flush=True)
            self._load()
        return self._recognizer

    def recognize(self, samples, rate: int):
        """Recognize a float32 mono PCM chunk -> ``(text, [(token, offset_s), ...])``."""
        raise NotImplementedError(f"{self.id} 不支持分片识别")

    def transcribe_file(self, audio, progress=print):
        """Transcribe a whole audio file (online engines).

        Returns segments as ``(start, end, content, tokens)`` with string
        timestamps, matching the offline pipeline output.
        """
        raise NotImplementedError(f"{self.id} 不支持整文件转录")

    def close(self):
        self._recognizer = None
