"""Engine registry and factory."""

from __future__ import annotations

from .base import ASREngine, EngineInfo
from .openai_compat import OpenAICompatEngine
from .paraformer import ParaformerOnnxEngine, ParaformerTorchEngine
from .sensevoice import SenseVoiceEngine
from .volcano import VolcanoEngine
from .whisper import (WhisperLargeEngine, WhisperSmallEngine,
                      WhisperTurboEngine)

_ENGINES: dict[str, type[ASREngine]] = {
    SenseVoiceEngine.id: SenseVoiceEngine,
    ParaformerOnnxEngine.id: ParaformerOnnxEngine,
    ParaformerTorchEngine.id: ParaformerTorchEngine,
    WhisperSmallEngine.id: WhisperSmallEngine,
    WhisperTurboEngine.id: WhisperTurboEngine,
    WhisperLargeEngine.id: WhisperLargeEngine,
    OpenAICompatEngine.id: OpenAICompatEngine,
    VolcanoEngine.id: VolcanoEngine,
}

ENGINE_IDS = tuple(_ENGINES)


def engine_classes() -> dict[str, type[ASREngine]]:
    return dict(_ENGINES)


def list_engines() -> list[EngineInfo]:
    return [cls.info() for cls in _ENGINES.values()]


def engine_ready(engine_id: str) -> bool:
    try:
        return _ENGINES[engine_id].is_ready()
    except KeyError:
        return False


def get_engine(engine_id: str, *, language: str = "zh", progress=print) -> ASREngine:
    try:
        cls = _ENGINES[engine_id]
    except KeyError:
        raise ValueError(f"未知的识别模型：{engine_id}") from None
    return cls(language=language, progress=progress)
