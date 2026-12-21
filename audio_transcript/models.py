"""Model catalog and download manager."""

from __future__ import annotations

import argparse
import hashlib
import time
from functools import lru_cache
from urllib.error import HTTPError
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .paths import (MODELS_DIR, PARAFORMER_ONNX_DIR, PARAFORMER_PYTORCH_DIR,
                    SENSEVOICE_DIR, SILERO_VAD, WHISPER_LARGE_DIR,
                    WHISPER_SMALL_DIR, WHISPER_TURBO_DIR)


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    directory: Path
    files: tuple[ModelFile, ...]
    engine: str = ""
    description: str = ""


def _hf(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}"


PARAFORMER_TORCH_MODEL = "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"


def _mscope(filename: str) -> str:
    query = urlencode({"Revision": "v2.0.4", "FilePath": filename})
    return f"https://modelscope.cn/api/v1/models/iic/{PARAFORMER_TORCH_MODEL}/repo?{query}"


SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
PARAFORMER_ONNX_REPO = "csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14"
SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"


CATALOG: dict[str, ModelSpec] = {
    "sensevoice": ModelSpec(
        id="sensevoice",
        name="SenseVoice（多语种，推荐）",
        directory=SENSEVOICE_DIR,
        engine="sensevoice",
        description="中英日韩粤多语种，中文开源模型准确率领先。",
        files=(
            ModelFile("model.int8.onnx", _hf(SENSEVOICE_REPO, "model.int8.onnx"), 239233841,
                      "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
            ModelFile("tokens.txt", _hf(SENSEVOICE_REPO, "tokens.txt"), 315894,
                      "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
        ),
    ),
    "paraformer": ModelSpec(
        id="paraformer",
        name="Paraformer ONNX（中英混合，可选）",
        directory=PARAFORMER_ONNX_DIR,
        engine="paraformer",
        description="可选的中英混合离线模型。",
        files=(
            ModelFile("model.int8.onnx", _hf(PARAFORMER_ONNX_REPO, "model.int8.onnx"), 243371218,
                      "f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945"),
            ModelFile("tokens.txt", _hf(PARAFORMER_ONNX_REPO, "tokens.txt"), 75756),
        ),
    ),
    "paraformer-pytorch": ModelSpec(
        id="paraformer-pytorch",
        name="Paraformer Large PyTorch（中英混合）",
        directory=PARAFORMER_PYTORCH_DIR,
        engine="paraformer-pytorch",
        description="基于 FunASR，约 880 MB，需要 funasr/torch。",
        files=(
            ModelFile("tokens.json", _mscope("tokens.json"), 93676,
                      "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"),
            ModelFile("config.yaml", _mscope("config.yaml"), 2509,
                      "bfd424b9f61846aac63591e96fe24d66b35f4643bddcb4b9bb759db8f987ab79"),
            ModelFile("configuration.json", _mscope("configuration.json"), 472,
                      "b7d2917954fc547e43ad61486a5248596738cf5909907eade11e71c56f446f34"),
            ModelFile("am.mvn", _mscope("am.mvn"), 11203,
                      "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"),
            ModelFile("seg_dict", _mscope("seg_dict"), 8287834,
                      "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022"),
            ModelFile("model.pt", _mscope("model.pt"), 880502012,
                      "5bba782a5e9196166233b9ab12ba04cadff9ef9212b4ff6153ed9290ff679025"),
        ),
    ),
    "silero-vad": ModelSpec(
        id="silero-vad",
        name="Silero VAD（语音活动检测）",
        directory=MODELS_DIR,
        engine="",
        description="转录必需的语音活动检测模型。",
        files=(ModelFile("silero_vad.onnx", SILERO_VAD_URL, 643854,
                         "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),),
    ),
    # —— WhisperX / faster-whisper（CTranslate2 格式，供 Whisper 引擎使用）——
    "whisper-small": ModelSpec(
        id="whisper-small",
        name="Whisper small（约 480MB，CPU 友好）",
        directory=WHISPER_SMALL_DIR,
        engine="whisper-small",
        description="WhisperX 用的 faster-whisper small，英文/多语言长录音的轻量选择。",
        files=(
            ModelFile("config.json", _hf("Systran/faster-whisper-small", "config.json"), 2370),
            ModelFile("model.bin", _hf("Systran/faster-whisper-small", "model.bin"), 483546902,
                      "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
            ModelFile("tokenizer.json", _hf("Systran/faster-whisper-small", "tokenizer.json"), 2203239),
            ModelFile("vocabulary.txt", _hf("Systran/faster-whisper-small", "vocabulary.txt"), 459861),
        ),
    ),
    "whisper-large-v3-turbo": ModelSpec(
        id="whisper-large-v3-turbo",
        name="Whisper large-v3-turbo（约 1.6GB，推荐）",
        directory=WHISPER_TURBO_DIR,
        engine="whisper-large-v3-turbo",
        description="WhisperX 用的 faster-whisper turbo，速度接近 large-v3 的数倍，精度接近 large。",
        files=(
            ModelFile("config.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "config.json"), 2263),
            ModelFile("model.bin", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "model.bin"), 1617884929,
                      "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
            ModelFile("preprocessor_config.json",
                      _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "preprocessor_config.json"), 340),
            ModelFile("tokenizer.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "tokenizer.json"), 2710337),
            ModelFile("vocabulary.json", _hf("deepdml/faster-whisper-large-v3-turbo-ct2", "vocabulary.json"), 1068114),
        ),
    ),
    "whisper-large-v3": ModelSpec(
        id="whisper-large-v3",
        name="Whisper large-v3（约 3.1GB，最高精度）",
        directory=WHISPER_LARGE_DIR,
        engine="whisper-large-v3",
        description="WhisperX 用的 faster-whisper large-v3，多语言最高精度，内存与磁盘占用最大。",
        files=(
            ModelFile("config.json", _hf("Systran/faster-whisper-large-v3", "config.json"), 2394),
            ModelFile("model.bin", _hf("Systran/faster-whisper-large-v3", "model.bin"), 3087284237,
                      "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
            ModelFile("preprocessor_config.json",
                      _hf("Systran/faster-whisper-large-v3", "preprocessor_config.json"), 340),
            ModelFile("tokenizer.json", _hf("Systran/faster-whisper-large-v3", "tokenizer.json"), 2480617),
            ModelFile("vocabulary.json", _hf("Systran/faster-whisper-large-v3", "vocabulary.json"), 1068114),
        ),
    ),
}


@lru_cache(maxsize=64)
def _digest(path, size, mtime, inode):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path: Path, size: int | None, sha256: str | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 is None:
        return path.stat().st_size > 0
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ino) == sha256


def is_ready(model_id: str) -> bool:
    spec = CATALOG.get(model_id)
    if spec is None:
        return False
    return all(verify_file(spec.directory / mf.name, mf.size, mf.sha256) for mf in spec.files)


def list_models() -> list[dict]:
    return [
        {
            "id": spec.id,
            "name": spec.name,
            "ready": is_ready(spec.id),
            "engine": spec.engine,
            "description": spec.description,
        }
        for spec in CATALOG.values()
    ]


def download_file(spec: ModelSpec, mf: ModelFile, progress=print) -> None:
    spec.directory.mkdir(parents=True, exist_ok=True)
    target = spec.directory / mf.name
    if verify_file(target, mf.size, mf.sha256):
        progress(f"已就绪 {mf.name}", flush=True)
        return
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset and mf.size and offset >= mf.size:
            if verify_file(partial, mf.size, mf.sha256):
                partial.replace(target)
                return
            offset = 0
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            request = Request(mf.url, headers=headers)
            with urlopen(request, timeout=30) as response:
                mode = "ab" if response.status == 206 and offset else "wb"
                if response.status == 200:
                    offset, mode = 0, "wb"
                elif response.status != 206:
                    raise OSError(f"HTTP {response.status}")
                if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("服务器返回的续传位置不正确")
                last_update = 0
                with partial.open(mode) as handle:
                    while block := response.read(1024 * 1024):
                        handle.write(block)
                        offset += len(block)
                        if mf.size is not None and offset > mf.size:
                            raise ValueError(f"文件超出预期大小：{mf.name}")
                        if time.monotonic() - last_update >= .4:
                            total = mf.size or 0
                            progress(
                                f"{mf.name} · {offset / 1e6:.1f}"
                                + (f" / {total / 1e6:.1f} MB · {offset * 100 // total}%" if total else " MB"),
                                flush=True,
                            )
                            last_update = time.monotonic()
            if not verify_file(partial, mf.size, mf.sha256):
                raise ValueError(f"下载校验失败：{mf.name}")
            partial.replace(target)
            progress(f"已下载 {mf.name}", flush=True)
            return
        except OSError as error:
            if isinstance(error, HTTPError) and error.code == 416 and offset:
                partial.write_bytes(b"")
            if attempt == 4:
                raise
            progress(f"重试 {mf.name}: {error}", flush=True)
            time.sleep(1)


def download(model_id: str, progress=print) -> None:
    spec = CATALOG.get(model_id)
    if spec is None:
        raise ValueError(f"未知模型：{model_id}，可选：{', '.join(CATALOG)}")
    for mf in spec.files:
        download_file(spec, mf, progress)


def cli(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="audio-transcript models", description="模型下载与管理")
    sub = parser.add_subparsers(dest="action")
    sub.add_parser("list", help="列出所有模型及就绪状态")
    download_parser = sub.add_parser("download", help="下载模型")
    download_parser.add_argument("model_id", choices=tuple(CATALOG))
    args = parser.parse_args(argv)

    if args.action == "download":
        download(args.model_id)
        return 0

    width = max(len(item["id"]) for item in list_models())
    for item in list_models():
        mark = "[OK]" if item["ready"] else "[--]"
        print(f"{mark} {item['id']:<{width}}  {item['name']}")
        if item["description"]:
            print(f"      {item['description']}")
    return 0
