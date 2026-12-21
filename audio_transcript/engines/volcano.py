"""火山方舟语音识别引擎（豆包大模型 Responses API）。

三条路径，按录音大小自动选择：

1. **内联**：短录音（≤ 5 分钟且 base64 后 ≤ 25MB）直接以 data URL 发送。
2. **Files API 直传**：中等录音（≤ 512MB、≤ 60 分钟）上传一次拿到 ``file_id``，
   用 ``{"type": "input_audio", "file_id": ...}`` 单次请求转录整段。
   好处是只切一次、上下文连续、不用本地重编码。
3. **本地分段**：更长的录音用 FFmpeg 解成 5 分钟 WAV 分片逐段转录，支持断点续跑。

配置见 ``VOLC_ASR_API_KEY`` / ``VOLC_ASR_BASE_URL`` / ``VOLC_ASR_MODEL``。

豆包「录音文件识别」（``volc.seedasr.auc`` / ``volc.bigasr.auc``，原生
submit/query 接口）只接受公网可访问的音频 URL，不适合本地文件，故未采用。
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave
from contextlib import closing

from ..config import volc_asr_settings
from ..media import media_duration
from ..timecode import format_seconds
from ..usage import record
from .base import ASREngine

MAX_INLINE_BYTES = 25_000_000          # base64 data URL 的单次上限
MAX_FILE_BYTES = 512 * 1024 * 1024     # Files API 单文件上限
MAX_FILE_SECONDS = 60 * 60             # 单次请求音频时长上限（官方硬限 120 分钟）
FILE_TIMEOUT_SECONDS = 600             # 上传后等待预处理完成的上限
RATE = 16000
CHUNK_SECONDS = 300


class FileUploadError(ValueError):
    """Files API 不可用；调用方可回退到本地分段。"""


def needs_chunks(size, duration):
    encoded_size = 4 * ((size + 2) // 3)
    return encoded_size + 4096 > MAX_INLINE_BYTES or not 0.001 < duration <= CHUNK_SECONDS


def file_transfer_ready(size, duration):
    """中等长度的录音：值得上传一次、单请求转录整段。"""
    return size <= MAX_FILE_BYTES and 0.001 < duration <= MAX_FILE_SECONDS


def _wav_chunks(audio):
    """Stream mono PCM once. Use decoded sample counts for gapless offsets."""
    import numpy as np

    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-map", "0:a:0",
               "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise ValueError("大录音需要 FFmpeg，请安装后重启工作台") from None
    with process:
        try:
            offset = 0
            pending = b""
            size = CHUNK_SECONDS * RATE * 2
            while True:
                pcm = pending + process.stdout.read(size + 2 - len(pending))
                if not pcm:
                    break
                cut = len(pcm)
                if cut > size:
                    # Find a quiet 100 ms frame within the last few seconds.
                    window = RATE // 10
                    frames = min(80, CHUNK_SECONDS * 2)
                    tail = np.frombuffer(pcm, dtype="<i2", count=size // 2)[-frames * window:]
                    energy = np.square(tail.astype(np.float32).reshape(frames, window)).mean(axis=1)
                    usable = max(1, frames - 20)
                    best = usable - 1 - int(energy[:usable][::-1].argmin())
                    cut = size - (frames - best) * window * 2 + window
                pending = pcm[cut:]
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wav:
                    wav.setparams((1, 2, RATE, 0, "NONE", ""))
                    wav.writeframes(pcm[:cut])
                yield offset / RATE, cut / (RATE * 2), buf.getvalue()
                offset += cut // 2
            if process.wait() or not offset:
                raise ValueError("FFmpeg 无法完整解码录音，请检查音频文件")
        finally:
            if process.poll() is None:
                process.kill()


_LANG_NAMES = {"auto": "自动识别", "zh": "中文", "en": "英文", "yue": "粤语",
               "ja": "日语", "ko": "韩语"}

_CLOCK = r"\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?"
INLINE_CLOCK = re.compile(rf"[\[（]{_CLOCK}[\]）]")
_TIMESTAMP_LINE = re.compile(rf"^\s*[\[（]?({_CLOCK})[\]）]?\s*[:：\-—]?\s*(.+)$")


def _parse_timestamp(value: str) -> float:
    parts = [float(p) for p in value.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# 豆包实际返回的逐字/逐词时间戳格式：``[00:00.63-00:00.96]开``
WORD_TIMED = re.compile(r"\[([\d:.]+)\s*-\s*([\d:.]+)\]([^\[]*)")
SENTENCE_END = tuple("。！？!?；;")
WORD_GAP = 0.8        # 相邻单元间隔超过它视为停顿
WORD_UNIT = 6.0       # 单个片段的时长上限
WORD_SENTENCE = 2.0   # 出现句末标点时允许提前断句


class VolcanoEngine(ASREngine):
    id = "volcano"
    name = "火山方舟（豆包大模型）"
    kind = "online"
    languages = ("auto", "zh", "en", "yue", "ja", "ko")
    description = "火山方舟 Responses API 语音识别，doubao-seed-* 大模型。"
    supports_file_transcription = True

    def __init__(self, *, language="zh", progress=print, settings=None):
        super().__init__(language=language, progress=progress)
        self.settings = settings or volc_asr_settings()
        self.checkpoint = None

    @classmethod
    def is_ready(cls) -> bool:
        return bool(volc_asr_settings().get("api_key"))

    def _load(self):
        if not self.settings.get("api_key"):
            raise ValueError("未配置火山方舟 API Key，请在设置中填写")

    def transcribe_file(self, audio, progress=print):
        self._load()
        duration = media_duration(audio)
        size = audio.stat().st_size
        if not needs_chunks(size, duration):
            progress(f"正在调用 {self.name}…", flush=True)
            mime = mimetypes.guess_type(str(audio))[0] or "application/octet-stream"
            return self._parse(self._request(audio.read_bytes(), mime), audio, duration=duration)

        if file_transfer_ready(size, duration):
            try:
                return self._transcribe_by_file(audio, progress, duration)
            except FileUploadError as error:
                progress(f"整段上传不可用（{error}），改用本地分段识别…", flush=True)

        rows = []
        progress("正在本地解码并分段…", flush=True)
        with closing(_wav_chunks(audio)) as chunks:
            for index, (offset, length, data) in enumerate(chunks, 1):
                span = f"{format_seconds(offset)[:-4]} – {format_seconds(offset + length)[:-4]}"
                saved = self.checkpoint
                if saved and index <= saved.count:
                    if index == saved.count:
                        if abs(saved.until - (offset + length)) > 0.001:
                            raise ValueError("录音分段已变化，请重新开始转录")
                        rows.extend(saved.rows)
                    continue
                progress(f"正在转录第 {index} 段 · {span}", flush=True,
                         completed=index - 1, position=offset, duration=duration)
                try:
                    text = self._request(data, "audio/wav")
                    rows.extend(self._parse(text, audio, offset=offset, duration=length))
                except (ValueError, TimeoutError) as error:
                    raise ValueError(f"第 {index} 段（{span}）转录失败：{error}") from error
                if saved:
                    saved.write(index, offset + length, rows)
                progress(f"已完成第 {index} 段 · {span}", flush=True,
                         completed=index, position=offset + length, duration=duration)
        return rows

    # ——— Files API 直传 ———

    def _transcribe_by_file(self, audio, progress, duration):
        megabytes = audio.stat().st_size / 1e6
        progress(f"正在上传录音到火山方舟（{megabytes:.1f} MB）…", flush=True)
        file_id = self._upload(audio)
        progress("已上传，等待服务端预处理…", flush=True)
        self._wait_active(file_id, progress)
        progress("正在转录整段录音…", flush=True)
        text = self._post({"type": "input_audio", "file_id": file_id})
        return self._parse(text, audio, duration=duration)

    def _upload(self, audio) -> str:
        boundary = uuid.uuid4().hex
        body = self._multipart(boundary, audio)
        endpoint = f"{self.settings['base_url'].rstrip('/')}/files"
        info = self._files_request(endpoint, data=body, headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        })
        file_id = info.get("id")
        if not isinstance(file_id, str) or not file_id:
            raise FileUploadError("上传未返回文件 ID")
        return file_id

    def _multipart(self, boundary: str, audio) -> bytes:
        name = audio.name.replace('"', "_")
        content_type = mimetypes.guess_type(str(audio))[0] or "application/octet-stream"
        parts = [
            (f"--{boundary}\r\n"
             f'Content-Disposition: form-data; name="purpose"\r\n\r\nuser_data\r\n').encode(),
            (f"--{boundary}\r\n"
             f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
             f"Content-Type: {content_type}\r\n\r\n").encode(),
            audio.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        return b"".join(parts)

    def _wait_active(self, file_id, progress, timeout=FILE_TIMEOUT_SECONDS):
        endpoint = f"{self.settings['base_url'].rstrip('/')}/files/{file_id}"
        deadline = time.monotonic() + timeout
        delay = 1.0
        while True:
            info = self._files_request(endpoint)
            status = info.get("status")
            if status == "active":
                return
            if status == "failed":
                message = (info.get("error") or {}).get("message") or "预处理失败"
                raise FileUploadError(f"服务端无法处理该录音：{message}")
            if time.monotonic() > deadline:
                raise FileUploadError("等待文件预处理超时")
            time.sleep(delay)
            delay = min(5.0, delay * 1.5)

    def _files_request(self, endpoint, data=None, headers=None, timeout=120):
        request = urllib.request.Request(
            endpoint, data=data,
            headers={"Authorization": f"Bearer {self.settings['api_key']}", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise ValueError(f"火山方舟 HTTP {error.code}：请检查 API Key 与模型开通状态") from None
            if error.code == 413:
                raise FileUploadError("录音超过 512MB 上传上限") from None
            raise FileUploadError(f"火山方舟 HTTP {error.code}：{error.reason}") from None
        except urllib.error.URLError as error:
            raise FileUploadError(f"连接火山方舟失败：{error.reason}") from None

    # ——— Responses API ———

    def _request(self, data, content_type):
        data_url = f"data:{content_type};base64,{base64.b64encode(data).decode()}"
        if len(data_url) > MAX_INLINE_BYTES:
            raise ValueError("编码后的音频片段过大")
        return self._post({"type": "input_audio", "audio_url": data_url})

    def _post(self, audio_part):
        payload = {
            "model": self.settings["model"],
            "instructions": (
                f"你是专业的语音识别（ASR）引擎。请将音频逐字转写为"
                f"{_LANG_NAMES.get(self.language, '中文')}文本，只输出转写内容，"
                "不要添加解释、总结或评论。按时间顺序分段，每段一行，格式为："
                "[HH:MM:SS] 该段文本。时间相对本段音频起点，从 00:00:00 开始计时。"
                "保留数字和专有名词，自动添加标点。无语音时仅输出 [无语音]。"
            ),
            "input": [{"role": "user", "content": [
                audio_part,
                {"type": "input_text", "text": "请转写这段音频。"},
            ]}],
        }
        endpoint = f"{self.settings['base_url'].rstrip('/')}/responses"
        request = urllib.request.Request(
            endpoint,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.settings['api_key']}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
                record("在线识别", self.settings["model"], result)
        except urllib.error.HTTPError as error:
            raise ValueError(f"火山方舟 HTTP {error.code}: {error.reason}") from None
        except urllib.error.URLError as error:
            raise ValueError(f"连接火山方舟失败：{error.reason}") from None
        if result.get("status") in {"failed", "incomplete"}:
            raise ValueError("模型未完成转录，请检查模型输出限制")
        text = self._extract_text(result)
        if not text:
            raise ValueError("模型未返回转录结果")
        return "" if text == "[无语音]" else text

    def _extract_text(self, result) -> str:
        text = result.get("output_text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        parts = []
        for item in result.get("output") or []:
            for content in item.get("content") or []:
                value = content.get("text") if isinstance(content, dict) else None
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts).strip()

    def _parse(self, text, audio, *, offset=0.0, duration=None):
        text = (text or "").replace("[无语音]", "").strip()
        if not text:
            return []
        if duration is None:
            duration = media_duration(audio)

        # 优先处理逐字/逐词时间戳：模型对较短音频默认这样返回，
        # 能给出精确到字的对齐，比按行粗分好得多。
        timed = [(_parse_timestamp(start), _parse_timestamp(end), chunk.strip())
                 for start, end, chunk in WORD_TIMED.findall(text)]
        spoken = [(start, end, chunk) for start, end, chunk in timed if chunk]
        if len(spoken) >= 3:
            return self._group_words(spoken, offset, duration)

        segments = []
        for line in INLINE_CLOCK.sub(r"\n\g<0>", text).splitlines():
            match = _TIMESTAMP_LINE.match(line.strip())
            if not match:
                if line.strip() and not segments:
                    segments.append((0.0, line.strip()))
                    continue
                if segments and line.strip():
                    at, previous = segments[-1]
                    segments[-1] = (at, previous + " " + line.strip())
                continue
            content = match.group(2).strip()
            if content:
                segments.append((_parse_timestamp(match.group(1)), content))
        if not segments:
            return [(format_seconds(offset), format_seconds(offset + duration),
                     " ".join(text.split()), [(text, 0.0)])]
        ordered = []
        for at, content in segments:
            if ordered and (at <= ordered[-1][0] or at >= duration):
                ordered[-1][1] += " " + content
            else:
                ordered.append([at if at < duration else 0.0, content])
        rows = []
        for index, (start, content) in enumerate(ordered):
            end = ordered[index + 1][0] if index + 1 < len(ordered) else duration
            rows.append((format_seconds(offset + start), format_seconds(offset + end),
                         content, [(content, 0.0)]))
        return rows

    def _group_words(self, spoken, offset, duration):
        """把逐字时间戳合并成可读片段，同时保留字级偏移做高亮对齐。"""
        units = []
        for start, end, chunk in spoken:
            if duration and start >= duration:
                continue
            units.append((max(0.0, start), max(start, min(duration or end, end)), chunk))

        segments, buffer = [], []

        def flush():
            if not buffer:
                return
            base = buffer[0][0]
            tokens, content = [], ""
            for abs_start, _abs_end, token in buffer:
                if (content and token[0].isascii() and token[0].isalnum()
                        and content[-1].isascii() and content[-1].isalnum()):
                    content += " "
                content += token
                tokens.append((token, round(abs_start - base, 3)))
            segments.append((base, buffer[-1][1], content, tokens))
            buffer.clear()

        for abs_start, abs_end, token in units:
            if buffer:
                previous = buffer[-1]
                if (abs_start - previous[1] > WORD_GAP
                        or abs_start - buffer[0][0] >= WORD_UNIT
                        or (previous[1] - buffer[0][0] >= WORD_SENTENCE
                            and previous[2].endswith(SENTENCE_END))):
                    flush()
            buffer.append((abs_start, abs_end, token))
        flush()

        return [(format_seconds(offset + start), format_seconds(offset + end), content, tokens)
                for start, end, content, tokens in segments]
