"""SenseVoice offline engine (sherpa-onnx)."""

import re

from ..languages import LANGUAGES
from ..paths import SENSEVOICE_DIR
from .base import ASREngine


class SenseVoiceEngine(ASREngine):
    id = "sensevoice"
    name = "SenseVoice"
    kind = "offline"
    languages = tuple(LANGUAGES)
    description = "中英日韩粤多语种；中文开源模型准确率领先（CER 约 7.8%）。"

    @classmethod
    def is_ready(cls) -> bool:
        return (SENSEVOICE_DIR / "model.int8.onnx").is_file() and (
            SENSEVOICE_DIR / "tokens.txt"
        ).is_file()

    def _load(self):
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(SENSEVOICE_DIR / "model.int8.onnx"),
            tokens=str(SENSEVOICE_DIR / "tokens.txt"),
            language=self.language,
            use_itn=True,
            num_threads=4,
        )

    def recognize(self, samples, rate):
        stream = self._recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        self._recognizer.decode_stream(stream)
        result = stream.result
        content = re.sub(r"<\|[^|]*\|>", "", result.text)
        return " ".join(content.split()), list(zip(result.tokens, result.timestamps))
