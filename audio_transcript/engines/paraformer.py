"""Paraformer engines: ONNX (sherpa-onnx) and PyTorch (FunASR)."""

import re
from importlib.util import find_spec

from ..paths import PARAFORMER_ONNX_DIR, PARAFORMER_PYTORCH_DIR
from .base import ASREngine

TORCH_FILES = ("model.pt", "tokens.json", "config.yaml", "configuration.json", "am.mvn", "seg_dict")
TORCH_DEPS = ("funasr", "torch", "torchaudio", "modelscope")


class ParaformerOnnxEngine(ASREngine):
    id = "paraformer"
    name = "Paraformer-ONNX"
    kind = "offline"
    languages = ("auto",)
    description = "中英混合离线模型（INT8），可选。"

    @classmethod
    def is_ready(cls) -> bool:
        return (PARAFORMER_ONNX_DIR / "model.int8.onnx").is_file() and (
            PARAFORMER_ONNX_DIR / "tokens.txt"
        ).is_file()

    def _load(self):
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            str(PARAFORMER_ONNX_DIR / "model.int8.onnx"),
            str(PARAFORMER_ONNX_DIR / "tokens.txt"),
            num_threads=4,
        )

    def recognize(self, samples, rate):
        stream = self._recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        self._recognizer.decode_stream(stream)
        result = stream.result
        content = re.sub(r"<\|[^|]*\|>", "", result.text)
        return " ".join(content.split()), list(zip(result.tokens, result.timestamps))


class ParaformerTorchEngine(ASREngine):
    id = "paraformer-pytorch"
    name = "Paraformer-PyTorch"
    kind = "offline"
    languages = ("auto",)
    description = "Paraformer Large（中英混合），基于 FunASR，约 880 MB。"
    requires = ("numpy", "sherpa_onnx") + TORCH_DEPS

    @classmethod
    def is_ready(cls) -> bool:
        return all((PARAFORMER_PYTORCH_DIR / name).is_file() for name in TORCH_FILES) and all(
            find_spec(name) is not None for name in TORCH_DEPS
        )

    def _load(self):
        from funasr import AutoModel

        self._recognizer = AutoModel(
            model=str(PARAFORMER_PYTORCH_DIR),
            device="cpu",
            ncpu=4,
            disable_update=True,
            trust_remote_code=False,
        )

    def recognize(self, samples, rate):
        if len(samples) < rate // 10:
            return "", []
        result = self._recognizer.generate(
            input=samples, fs=rate, disable_pbar=True, pred_timestamp=True
        )[0]
        text = " ".join(result.get("text", "").split())
        text = re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", text)
        # FunASR timestamps correspond to CJK characters and whole Latin words.
        words = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|[^\W\s]", text)
        intervals = result.get("timestamp") or []
        tokens = (
            [(word, interval[0] / 1000) for word, interval in zip(words, intervals)]
            if len(words) == len(intervals)
            else []
        )
        return text, tokens
