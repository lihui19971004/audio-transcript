"""OpenAI-compatible ``chat/completions`` backend for summaries."""

from __future__ import annotations

import json
from ..usage import record
import urllib.error
import urllib.request


def chat_completion(settings: dict, system: str, user: str, *, json_mode: bool = False,
                    max_tokens: int = 8192) -> str:
    if not settings.get("api_key"):
        raise ValueError("请在设置中配置 LLM API Key")
    payload = {
        "model": settings["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "thinking": {"type": "disabled"},
        "max_completion_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    endpoint = f"{settings['base_url'].rstrip('/')}/chat/completions"
    request = urllib.request.Request(
        endpoint,
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings['api_key']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
            record("AI 总结", settings["model"], result)
    except urllib.error.HTTPError as error:
        hints = {400: "检查模型 ID 和请求配置", 401: "检查 API Key",
                 403: "检查模型授权和余额", 404: "检查模型是否开通", 429: "请稍后重试"}
        raise ValueError(f"LLM 服务 HTTP {error.code}。{hints.get(error.code, '请稍后重试')}") from None
    except (urllib.error.URLError, TimeoutError):
        raise ValueError("连接 LLM 服务失败，请检查网络") from None
    try:
        return result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("LLM 服务返回格式无效，请重试") from None
