"""Configuration: read and write ``.env`` plus environment variables.

Secrets and endpoints live in the project ``.env`` (git-ignored); environment
variables take precedence. The web UI reads/writes these through
``GET/POST /api/settings``.
"""

from __future__ import annotations

import os
from pathlib import Path

from .paths import ENV_FILE


def parse_env_file(path=None) -> dict[str, str]:
    path = Path(path) if path else ENV_FILE
    settings: dict[str, str] = {}
    if not path.is_file():
        return settings
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        if separator and not key.lstrip().startswith("#"):
            settings[key.strip()] = value.strip().strip("'\"")
    return settings


def update_env_file(updates: dict[str, str], path=None) -> None:
    """Add or replace keys in ``.env`` while preserving other lines."""
    path = Path(path) if path else ENV_FILE
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    seen: set[str] = set()
    output: list[str] = []
    for line in lines:
        key, separator, _ = line.partition("=")
        stripped = key.strip()
        if separator and not key.lstrip().startswith("#") and stripped in updates:
            output.append(f"{stripped}={updates[stripped]}")
            seen.add(stripped)
        else:
            output.append(line)
    for key, value in updates.items():
        if key not in seen:
            output.append(f"{key}={value}")
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _env(key: str, file_settings: dict[str, str], default: str = "") -> str:
    return os.getenv(key) or file_settings.get(key, default)


def asr_settings(path=None) -> dict[str, str]:
    """Online ASR settings for the OpenAI-compatible adapter."""
    file_settings = parse_env_file(path)
    return {
        "api_key": _env("ASR_API_KEY", file_settings),
        "base_url": _env("ASR_BASE_URL", file_settings, "https://api.openai.com/v1"),
        "model": _env("ASR_MODEL", file_settings, "whisper-1"),
    }


def volc_asr_settings(path=None) -> dict[str, str]:
    """火山方舟（豆包大模型）语音识别设置。"""
    file_settings = parse_env_file(path)
    api_key = (
        os.getenv("VOLC_ASR_API_KEY")
        or file_settings.get("VOLC_ASR_API_KEY", "")
        or os.getenv("ASR_API_KEY")
        or file_settings.get("ASR_API_KEY", "")
    )
    return {
        "api_key": api_key,
        "base_url": _env("VOLC_ASR_BASE_URL", file_settings,
                         "https://ark.cn-beijing.volces.com/api/v3"),
        "model": _env("VOLC_ASR_MODEL", file_settings, "doubao-seed-2-1-lite-260915"),
    }


def llm_settings(path=None) -> dict[str, str]:
    """LLM settings for the QA summary backend."""
    file_settings = parse_env_file(path)
    # ``LLM_API_KEY`` is canonical (written by the settings UI); legacy keys
    # remain as fallbacks so existing ``.env`` files keep working.
    key = (
        os.getenv("LLM_API_KEY")
        or file_settings.get("LLM_API_KEY", "")
        or os.getenv("ARK_API_KEY")
        or file_settings.get("HUOSHANFANGZHOU_DEEPSEEK_API_KEY", "")
        or file_settings.get("ARK_API_KEY", "")
    )
    return {
        "api_key": key,
        "base_url": _env(
            "LLM_BASE_URL",
            file_settings,
            "https://ark.cn-beijing.volces.com/api/v3",
        ),
        "model": _env("ARK_MODEL", file_settings, "deepseek-v4-flash-ga-260731"),
    }


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 6:
        return "***"
    return "***" + secret[-4:]
