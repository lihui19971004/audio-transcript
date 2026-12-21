"""OpenAI-compatible online ASR engine.

Covers providers that expose ``POST {base_url}/audio/transcriptions``, such as
OpenAI, Groq, 火山引擎、阿里云百炼、硅基流动 and other OpenAI-compatible
gateways. Configure via ``ASR_API_KEY`` / ``ASR_BASE_URL`` / ``ASR_MODEL``.
"""

from __future__ import annotations

import json
from ..usage import record
import mimetypes
import subprocess
import urllib.error
import urllib.request
import uuid

from ..config import asr_settings
from ..timecode import format_seconds
from .base import ASREngine


class OpenAICompatEngine(ASREngine):
    id = "openai-compat"
    name = "在线识别（OpenAI 兼容）"
    kind = "online"
    languages = ("auto",)
    description = "通用 /audio/transcriptions 接口，覆盖 OpenAI、Groq、火山、阿里百炼、硅基流动等。"
    supports_file_transcription = True

    def __init__(self, *, language="auto", progress=print, settings=None):
        super().__init__(language=language, progress=progress)
        self.settings = settings or asr_settings()

    @classmethod
    def is_ready(cls) -> bool:
        return bool(asr_settings().get("api_key"))

    def _load(self):
        if not self.settings.get("api_key"):
            raise ValueError("未配置在线识别 API Key，请在设置中填写")

    def transcribe_file(self, audio, progress=print):
        progress(f"正在调用 {self.name}…", flush=True)
        endpoint = f"{self.settings['base_url'].rstrip('/')}/audio/transcriptions"
        try:
            result = self._post(endpoint, audio, verbose=True)
        except urllib.error.HTTPError as error:
            # Some gateways reject ``timestamp_granularities``; retry plain.
            if error.code in (400, 422):
                result = self._post(endpoint, audio, verbose=False)
            else:
                raise ValueError(f"在线识别 HTTP {error.code}: {error.reason}") from None
        except urllib.error.URLError as error:
            raise ValueError(f"连接在线识别服务失败：{error.reason}") from None
        return self._parse(result, audio)

    def _post(self, endpoint, audio, *, verbose: bool):
        boundary = uuid.uuid4().hex
        body = self._multipart(boundary, audio, verbose=verbose)
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.settings['api_key']}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.load(response)
            record("在线识别", self.settings["model"], result)
        return result

    def _multipart(self, boundary: str, audio, *, verbose: bool) -> bytes:
        fields = [("model", self.settings["model"])]
        if verbose:
            fields.append(("response_format", "verbose_json"))
            fields.append(("timestamp_granularities[]", "segment"))
        content_type = mimetypes.guess_type(str(audio))[0] or "application/octet-stream"
        parts: list[bytes] = []
        with open(audio, "rb") as handle:
            file_bytes = handle.read()
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{audio.name}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(file_bytes)
        parts.append(b"\r\n")
        for name, value in fields:
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts)

    def _parse(self, result, audio):
        segments = result.get("segments") or []
        if segments:
            return [
                (
                    format_seconds(float(seg["start"])),
                    format_seconds(float(seg["end"])),
                    " ".join(str(seg.get("text", "")).split()),
                    [(str(seg.get("text", "")), 0.0)],
                )
                for seg in segments
                if seg.get("text")
            ]
        text = " ".join(str(result.get("text", "")).split())
        if not text:
            return []
        duration = self._duration(audio)
        return [(format_seconds(0.0), format_seconds(duration), text, [(text, 0.0)])]

    def _duration(self, audio) -> float:
        try:
            output = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(audio)],
                capture_output=True, text=True, timeout=30,
            )
            return float(output.stdout.strip())
        except (OSError, ValueError):
            return 0.001
