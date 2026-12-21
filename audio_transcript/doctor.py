"""Environment and model diagnostics: ``python -m audio_transcript doctor``."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .engines import engine_ready, list_engines
from .paths import AUDIO_DIR, ENV_FILE, MODELS_DIR


def _check(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def diagnose() -> list[dict]:
    checks: list[dict] = []
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(_check("Python ≥ 3.11", sys.version_info >= (3, 11), version))

    ffmpeg = shutil.which("ffmpeg")
    checks.append(_check("FFmpeg 可用", ffmpeg is not None, ffmpeg or "未找到，请加入 PATH"))

    for engine in list_engines():
        ready = engine_ready(engine.id)
        checks.append(_check(f"识别模型：{engine.name}", ready, engine.description))

    checks.append(_check("录音目录存在", AUDIO_DIR.is_dir(), str(AUDIO_DIR)))
    checks.append(_check("模型目录存在", MODELS_DIR.is_dir(), str(MODELS_DIR)))
    checks.append(_check("LLM 配置（.env）", ENV_FILE.is_file(), str(ENV_FILE)))

    return checks


def run(argv=None) -> int:
    checks = diagnose()
    for check in checks:
        mark = "[OK]" if check["ok"] else "[--]"
        detail = f" — {check['detail']}" if check["detail"] else ""
        print(f"{mark} {check['name']}{detail}")

    engines_ready = any(
        engine_ready(engine.id) and engine.kind == "offline" for engine in list_engines()
    )
    ffmpeg = shutil.which("ffmpeg") is not None
    critical_ok = ffmpeg and engines_ready
    print()
    if critical_ok:
        print("环境就绪，可以开始转录。")
        return 0
    print("环境未就绪：至少需要 FFmpeg 和一个可用的离线识别模型。")
    print("提示：运行 `python -m audio_transcript models list` 查看模型，")
    print("再运行 `python -m audio_transcript models download <模型id>` 下载。")
    return 1
