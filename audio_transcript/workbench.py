"""Local transcription and QA workbench. Run: python -m audio_transcript."""

import argparse
import errno
import socket
import base64
import hashlib
import hmac
import html
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import history, library, models, profiles, usage, uploads
from sqlite3 import Error as DatabaseError
from .config import (asr_settings, llm_settings, mask_secret, update_env_file,
                     volc_asr_settings)
from .engines import ENGINE_IDS, engine_classes, engine_ready, get_engine, list_engines
from .languages import LANGUAGES
from importlib.util import find_spec
from .recording_plan import RecordingPlan
from .paths import AUDIO_DIR, WEB_DIR, SILERO_VAD
from .summarize import get_template, list_templates, summarize, update_template
from .transcription import character_times, read_transcript, seconds, transcribe

FORMATS = library.FORMATS
library_lock = threading.Lock()
MAX_UPLOAD_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB
PARAGRAPH_PAUSES = {45: 2, 110: 4, 220: 7}
MODEL_LABELS = {"sensevoice": "SenseVoice", "paraformer": "Paraformer-ONNX",
                "paraformer-pytorch": "Paraformer-PyTorch", "openai-compat": "在线识别",
                "volcano": "火山方舟",
                "whisper-small": "WhisperX-small",
                "whisper-large-v3-turbo": "WhisperX-turbo",
                "whisper-large-v3": "WhisperX-large"}
jobs = {}
guard = threading.Lock()


download_state = {}
download_lock = threading.Lock()


def offline_models():
    vad = models.is_ready("silero-vad")
    items = {}
    for key, spec in models.CATALOG.items():
        if not spec.engine:
            continue
        installed = models.is_ready(key)
        engine_class = engine_classes().get(spec.engine)
        required = tuple(getattr(engine_class, "requires", ()))
        any_of = tuple(getattr(engine_class, "requires_any", ()))
        missing = [name for name in required if find_spec(name) is None]
        if any_of and all(find_spec(name) is None for name in any_of):
            missing.append(" 或 ".join(any_of))
        pending = [spec, models.CATALOG["silero-vad"]]
        size = sum(f.size or 0 for model in pending for f in model.files
                   if not models.verify_file(model.directory / f.name, f.size, f.sha256))
        installed_size = sum(
            (spec.directory / f.name).stat().st_size
            for f in spec.files if (spec.directory / f.name).is_file()
        )
        items[key] = dict(installed=installed, vad=vad, missing=missing, size=size,
                          installed_size=installed_size,
                          ready=installed and vad and not missing,
                          source=urllib.parse.urlsplit(spec.files[0].url).hostname)
    return items


def start_download(key):
    spec = models.CATALOG.get(key)
    if not spec or not spec.engine:
        raise ValueError("请从离线语音模型列表中选择")
    with download_lock:
        if download_state.get("state") == "running":
            raise ValueError("已有模型正在下载，请稍后再试")
        download_state.clear()
        download_state.update(id=key, state="running", message="正在连接下载源…")

    def progress(message, **kwargs):
        with download_lock:
            download_state.update(message=message)

    def run():
        try:
            for model_id in ("silero-vad", key):
                models.download(model_id, progress)
                if not models.is_ready(model_id):
                    raise ValueError("文件校验未通过，请重新下载")
            state, message = "done", "已下载并校验"
        except Exception as error:
            state = "error"
            message = str(error) if isinstance(error, (OSError, ValueError)) else type(error).__name__
        with download_lock:
            download_state.update(state=state, message=message)

    threading.Thread(target=run, daemon=True).start()


def local_audio(name):
    return library.locate(AUDIO_DIR, name)


def library_action(data):
    action = data.get("action")
    if action == "search":
        query = data["query"].strip()
        matches = {}
        if query:
            for key in library.scan(AUDIO_DIR)[0]:
                audio = local_audio(key)
                import_history(audio)
                hits = library.matches(audio, query)
                if hits:
                    matches[key] = hits
        return {"matches": matches}
    with guard:
        if any(job.get("state") == "running" for job in jobs.values()):
            raise ValueError("请等待正在处理的任务完成")
    if action == "preview-folder":
        return library.folder_preview(AUDIO_DIR, data["source"])
    if action == "delete-folder":
        library.delete_folder(AUDIO_DIR, data["source"], data.get("token"))
        return {"ok": True}
    if action == "rename-folder":
        return {"folder": library.rename_folder(AUDIO_DIR, data["source"], data["name"])}
    if action == "move-folder":
        return {"folder": library.move_folder(AUDIO_DIR, data["source"], data["folder"])}
    if action == "mkdir":
        parent = library.locate(AUDIO_DIR, data.get("folder", ""), folder=True)
        path = parent / library.validate(data["name"])
        if path.exists():
            raise ValueError("已有同名文件夹或文件")
        path.mkdir()
        return {"folder": path.relative_to(AUDIO_DIR).as_posix()}
    audio = local_audio(data["file"])
    if action == "preview":
        return library.preview(audio)
    if action == "delete":
        library.remove(audio, data.get("token"))
        return {"ok": True}
    if action == "rename":
        target = audio.with_name(library.validate(data["name"]) + audio.suffix)
    elif action == "move":
        target = library.locate(AUDIO_DIR, data["folder"], folder=True) / audio.name
    else:
        raise ValueError("未知的录音操作")
    library.validate(target.name)
    library.relocate(audio, target)
    return {"name": target.relative_to(AUDIO_DIR).as_posix()}


def existing_rows(audio):
    txt = audio.with_suffix(".txt")
    if not txt.is_file():
        return []
    segments = read_transcript(txt)
    page = audio.with_suffix(".html")
    precise = []
    if page.is_file():
        precise = re.findall(r'<button type="button" class="segment"[^>]*>(.*?)</button>', page.read_text(encoding="utf-8"), re.S)
    rows = make_rows([(*segment, []) for segment in segments])
    if len(precise) == len(rows):
        for row, markup in zip(rows, precise):
            times = list(map(float, re.findall(r'class="char" data-at="([\d.]+)"', markup)))
            if len(times) == len(row["at"]) and all(row["start"] <= value <= row["end"] for value in times):
                row["at"] = times
    return rows


def make_rows(segments):
    rows = []
    for start, end, content, tokens in segments:
        start, end = seconds(start), seconds(end)
        rows.append({"start": start, "end": end, "text": content,
                     "at": [round(t, 3) for t in character_times(content, tokens, start, end)]})
    return rows


def calibrate_volcano(audio, rows, language, progress):
    """Use the same recording's offline timings when available. Keep cloud results on failure."""
    try:
        from .alignment import align
        progress("正在用本地语音时间戳校准豆包文稿…")
        for item in history.versions(audio):
            if not item["parent"] and item.get("engine") == "sensevoice" and item.get("language") == language:
                reference = history.read(audio, item["id"])[1]["rows"]
                break
        else:
            if not engine_ready("sensevoice") or not SILERO_VAD.is_file():
                return rows, "未安装本地校准模型，使用豆包时间戳"
            local = get_engine("sensevoice", language=language, progress=progress)
            reference = make_rows(transcribe(audio, local, progress=progress))
        result = align(rows, reference)
        if result:
            return result[0], "本地时间校准"
        return rows, "匹配不足，使用豆包时间戳"
    except Exception as exc:
        return rows, f"本地校准失败（{type(exc).__name__}），使用豆包时间戳"


def cache_file(audio, model, language):
    digest = hashlib.sha256(f"{model}/{language}".encode()).hexdigest()[:12]
    return audio.with_name(f"{audio.name}.{digest}.transcript.json"), digest


def summary_file(audio, key):
    return audio.with_name(f"{audio.name}.{key}.summary.json")


def import_history(audio):
    sources = []
    for engine in list_engines():
        for language in LANGUAGES:
            path, key = cache_file(audio, engine.id, language)
            if path.is_file():
                sources.append((key, path, engine.id, engine.name, language))
    txt = audio.with_suffix(".txt")
    if txt.is_file():
        sources.append(("existing", txt, "existing", "已有文稿", "auto"))
    if not sources:
        return
    with history.database(audio) as db:
        db.execute("BEGIN IMMEDIATE")
        known = {json.loads(meta).get("source_key") for meta, in db.execute(
            "SELECT metadata FROM versions WHERE audio=? AND parent=''", (audio.name,))}
        for key, path, engine, label, language in sources:
            stamp = f"{key}:{path.stat().st_mtime_ns}"
            if stamp in known:
                continue
            try:
                content = {"rows": existing_rows(audio)} if key == "existing" else cached_transcript(path)
            except ValueError:
                continue
            if not content.get("rows"):
                continue
            parent = history.insert(db, audio, content, source=path, source_key=stamp,
                                    engine=engine, model=label, language=language, limit=None)
            for summary in (summary_file(audio, key), audio.with_name(f"{audio.name}.{key}.qa.json")):
                if not summary.is_file():
                    continue
                try:
                    results = json.loads(summary.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                if isinstance(results, list):
                    results = {"qa": results}
                if isinstance(results, dict):
                    for template, result in results.items():
                        history.insert(db, audio, result, source=summary, parent=parent,
                                       template=template, label=template, model="模型未记录", limit=None)


def cached_transcript(path):
    if not path.is_file():
        return {"rows": []}
    cached = json.loads(path.read_text(encoding="utf-8"))
    return {"rows": cached} if isinstance(cached, list) else cached


def pause_for(limit):
    """Pause threshold (seconds) for the given paragraph length in characters."""
    if limit <= 45:
        return 2
    if limit <= 110:
        return 4
    if limit <= 220:
        return 7
    return max(2.0, limit / 28.0)


def paragraph_groups(rows, limit):
    group, count = [], 0
    for row in rows:
        if group:
            previous = group[-1]
            if (row["start"] - previous["end"] >= pause_for(limit)
                    or row.get("supplement") != previous.get("supplement")
                    or count >= limit * 1.45
                    or (count >= limit * .7 and previous["text"].endswith(tuple("。！？!?；;.")))):
                yield group
                group, count = [], 0
        group.append(row)
        count += len(row["at"])
    if group:
        yield group


def export_qa(items):
    if not items:
        return '<section class="qa-panel"><h2>问答总结</h2><p>暂无已保存的 QA 总结。</p></section>'
    groups, articles = {}, []
    for index, item in enumerate(items, 1):
        category = html.escape(item.get("category") or "未分类")
        title = html.escape(item["question"])
        answer = html.escape(item["answer"])
        groups.setdefault(category, []).append(f'<a href="#qa-{index}">{index}. {title}</a>')
        start = float(item["start"])
        articles.append(f'<article id="qa-{index}"><h3>{index}. {title}</h3><p>{answer}</p>'
                        f'<button type="button" data-source="{start:.3f}">定位原文</button></article>')
    index = "".join(f'<h3>{category}</h3>{"".join(links)}' for category, links in groups.items())
    return ('<section class="qa-panel"><h2>问答总结</h2><div class="qa-grid">'
            f'<nav aria-label="问题索引">{index}</nav><div class="qa-answers">{"".join(articles)}</div>'
            '</div></section>')


def export_transcript(audio, rows, model, language, limit, qa=(), *, replace=False, markdown=""):
    if not rows:
        raise ValueError("当前没有可保存的文稿")
    paragraphs = []
    for group in paragraph_groups(rows, limit):
        start, end = group[0]["start"], group[-1]["end"]
        total = int(start)
        clock = f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"
        content = ["【SenseVoice 补录】 "] if group[0].get("supplement") else []
        for index, row in enumerate(group):
            if index:
                previous = group[index - 1]["text"]
                if (previous.endswith(tuple("。！？!?；;，,.、"))
                        or (re.search(r"[a-zA-Z0-9]$", previous) and re.match(r"[a-zA-Z0-9]", row["text"]))):
                    content.append(" ")
            times = iter(row["at"])
            for char in row["text"]:
                escaped = html.escape(char)
                content.append(escaped if char.isspace() else
                               f'<span class="char" data-at="{next(times):.3f}" '
                               f'data-until="{row["end"]:.3f}">{escaped}</span>')
        paragraphs.append(f'<li><button type="button" class="segment" data-start="{start:.3f}" '
                          f'data-end="{end:.3f}"><time>{clock}</time><span>{"".join(content)}</span></button></li>')
    name = f"{audio.name}__{MODEL_LABELS.get(model, '已有文稿' if model == 'existing' else '火山方舟')}__{language}__约{limit}字"
    values = {"TITLE": html.escape(name), "AUDIO": urllib.parse.quote(audio.name),
              "ROWS": "\n".join(paragraphs), "QA": (f'<section class="qa-panel"><h2>AI 总结</h2><div style="overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere">{html.escape(markdown)}</div></section>'
                                          if markdown else export_qa(qa))}
    template = (WEB_DIR / "transcript.html").read_text(encoding="utf-8")
    page = re.sub(r"@@(TITLE|AUDIO|ROWS|QA)@@", lambda match: values[match[1]], template)
    with guard:
        revision = 1
        while True:
            suffix = f"__v{revision}" if revision > 1 else ""
            path = audio.with_name(name + suffix + ".html")
            if replace or not path.exists():
                temp = path.with_suffix(".html.tmp")
                temp.write_text(page, encoding="utf-8")
                temp.replace(path)
                return path
            if path.read_text(encoding="utf-8") == page:
                return path
            revision += 1


def save_settings(data):
    """Persist ASR/LLM settings to ``.env``; return the changed keys."""
    updates = {}
    for section, mapping in (
        (data.get("asr") or {}, (("api_key", "ASR_API_KEY"), ("base_url", "ASR_BASE_URL"), ("model", "ASR_MODEL"))),
        (data.get("volc") or {}, (("api_key", "VOLC_ASR_API_KEY"), ("base_url", "VOLC_ASR_BASE_URL"), ("model", "VOLC_ASR_MODEL"))),
        (data.get("llm") or {}, (("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"), ("model", "ARK_MODEL"))),
    ):
        for key, env_key in mapping:
            if key not in section:
                continue
            value = str(section[key]).strip()
            if key == "api_key" and (not value or value.startswith("***")):
                continue  # 保留已有密钥
            updates[env_key] = value
    update_env_file(updates)
    return list(updates)


class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        if not getattr(self.server, "lan_auth", None):
            return True
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.lan_auth):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Recording Workbench"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def respond(self, status, data, content_type="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def validate_host(self):
        expected = f"{self.server.server_address[0]}:{self.server.server_port}"
        if self.headers.get("Host") != expected:
            raise ValueError("请使用启动时显示的本机地址")
        return "http://" + expected

    def get_audio(self, audio):
        try:
            stream = audio.open("rb")
        except FileNotFoundError:
            self.respond(404, {"error": "录音已移动或删除"})
            return
        with stream as file:
            size = os.fstat(file.fileno()).st_size
            header = self.headers.get("Range")
            first, last = 0, size - 1
            if header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                if not match or int(match[1]) >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                first = int(match[1])
                last = min(last, int(match[2])) if match[2] else last
                if last < first:
                    raise ValueError("无效的音频范围")
            self.send_response(206 if header else 200)
            self.send_header("Content-Type", mimetypes.guess_type(audio)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if header:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            file.seek(first)
            remaining = last - first + 1
            while remaining:
                block = file.read(min(256 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def handle_upload(self):
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        name = query.get("name", [""])[0]
        folder = library.locate(AUDIO_DIR, query.get("folder", [""])[0], folder=True)
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD_SIZE:
            raise ValueError("文件大小无效或超过 2GB 上限")
        path, video = uploads.import_recording(folder, name, self.rfile, length)
        self.respond(200, {"name": path.relative_to(AUDIO_DIR).as_posix(), "extracted": video})

    def do_GET(self):
        if not self.authorized():
            return
        try:
            self.validate_host()
            url = urllib.parse.urlsplit(self.path)
            shared = bool(getattr(self.server, "lan_auth", None))
            if shared and url.path not in {"/", "/api/config", "/api/audio", "/api/templates"}:
                self.respond(403, {"error": "局域网仅可查看录音和文稿"})
                return
            query = urllib.parse.parse_qs(url.query)
            if url.path == "/":
                self.respond(200, (WEB_DIR / "workbench.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/usage":
                self.respond(200, usage.report())
            elif url.path == "/api/offline":
                with download_lock:
                    status = download_state.copy()
                self.respond(200, {"download": status, "models": offline_models(),
                                   "local": not getattr(self.server, "lan_auth", None)})
            elif url.path == "/api/config":
                offline = offline_models()
                recordings, folders = library.scan(AUDIO_DIR)
                self.respond(200, {"readOnly": shared, "recordings": recordings, "folders": folders, "languages": LANGUAGES,
                                   "sensevoice": engine_ready("sensevoice"),
                                   "paraformer_pytorch": engine_ready("paraformer-pytorch"),
                                   "paraformer": engine_ready("paraformer"),
                                   "engines": [{"id": engine.id, "name": engine.name,
                                                "ready": offline[engine.id]["ready"] if engine.id in offline else engine_ready(engine.id),
                                                "languages": list(engine.languages)}
                                               for engine in list_engines()]})
            elif url.path == "/api/profiles":
                self.respond(200, {"profiles": profiles.public()})
            elif url.path == "/api/settings":
                asr = asr_settings()
                volc = volc_asr_settings()
                llm = llm_settings()
                self.respond(200, {
                    "asr": {"api_key": mask_secret(asr["api_key"]),
                            "base_url": asr["base_url"], "model": asr["model"]},
                    "volc": {"api_key": mask_secret(volc["api_key"]),
                             "base_url": volc["base_url"], "model": volc["model"]},
                    "llm": {"api_key": mask_secret(llm["api_key"]),
                            "base_url": llm["base_url"], "model": llm["model"]},
                })
            elif url.path == "/api/templates":
                templates = list_templates()
                if shared:
                    templates = [{k: t[k] for k in ("id", "name", "kind")} for t in templates]
                self.respond(200, {"templates": templates})
            elif url.path == "/api/audio":
                self.get_audio(local_audio(query.get("file", [""])[0]))
            elif url.path == "/api/job":
                with guard:
                    status = jobs.get(query.get("key", [""])[0], {}).copy()
                started_at = status.pop("started_at", None)
                if started_at is not None:
                    status["elapsed_seconds"] = time.monotonic() - started_at
                self.respond(200, status)
            else:
                self.respond(404, {"error": "找不到页面"})
        except ConnectionError:
            return
        except (ValueError, OSError) as error:
            self.respond(400, {"error": str(error)})

    def do_POST(self):
        with library_lock:
            self.post_locked()

    def post_locked(self):
        if not self.authorized():
            return
        try:
            origin = self.validate_host()
            if self.headers.get("Origin") != origin:
                self.respond(403, {"error": "只接受工作台页面发起的请求"})
                return
            if getattr(self.server, "lan_auth", None) and self.path not in {
                    "/api/history", "/api/version", "/api/library"}:
                self.respond(403, {"error": "局域网仅支持只读访问"})
                return
            if self.path.split("?")[0] == "/api/upload":
                self.handle_upload()
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(403, {"error": "只接受工作台页面发起的请求"})
                return
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= (128000 if self.path == "/api/templates" else 8192):
                raise ValueError("请求大小无效")
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/offline":
                if getattr(self.server, "lan_auth", None):
                    self.respond(403, {"error": "请在本机工作台下载离线模型"})
                    return
                start_download(data.get("id"))
                self.respond(202, {"ok": True})
                return
            if self.path == "/api/library":
                if getattr(self.server, "lan_auth", None) and data.get("action") != "search":
                    raise ValueError("仅可在本机管理文件")
                self.respond(200, library_action(data))
                return
            if self.path == "/api/profiles":
                profiles.update(data)
                self.respond(200, {"profiles": profiles.public()})
                return
            if self.path == "/api/settings":
                self.respond(200, {"ok": True, "saved": save_settings(data)})
                return
            if self.path == "/api/templates":
                self.respond(200, update_template(data))
                return
            audio = local_audio(data.get("file"))
            if self.path == "/api/recording-plan":
                profile = profiles.resolve(data.get("profile") or "volcano", "volcano")
                plan = RecordingPlan(audio, profile, data.get("language", "auto"))
                self.respond(200, plan.describe())
                return
            if self.path == "/api/history":
                import_history(audio)
                self.respond(200, {"versions": history.versions(audio)})
                return
            version = data.get("version")
            summary_id = data.get("summary")
            if self.path == "/api/version":
                if summary_id:
                    _, result = history.read(audio, summary_id, version)
                    self.respond(200, {"result": result})
                else:
                    _, content = history.read(audio, version)
                    self.respond(200, content)
                return
            limit = data.get("limit", 110)
            if type(limit) is not int or not 20 <= limit <= 5000:
                raise ValueError("分段字数需在 20–5000 之间")
            if self.path == "/api/export" and version:
                meta, content = history.read(audio, version)
                result = history.read(audio, summary_id, version)[1] if summary_id else []
                output = export_transcript(audio, content["rows"], meta["engine"], meta["language"],
                                           limit, result if isinstance(result, list) else [],
                                           markdown=result if isinstance(result, str) else "")
                self.respond(200, {"name": output.name})
                return
            model, language = data.get("model", "sensevoice"), data.get("language", "auto")
            if self.path == "/api/summarize" and version:
                model, language = "sensevoice", "auto"  # 旧文稿不依赖当前识别引擎
            if model not in ENGINE_IDS:
                raise ValueError("未知的识别模型")
            get_engine(model, language=language)  # 校验模型与语言是否兼容
            use_existing = data.get("existing") is True
            cache, cache_key = cache_file(audio, model, language)
            summary_path = summary_file(audio, "existing" if use_existing else cache_key)
            if self.path in {"/api/transcript", "/api/export", "/api/summary"}:
                transcript = {"rows": existing_rows(audio)} if use_existing else cached_transcript(cache)
                rows = transcript["rows"]
                if self.path == "/api/export":
                    limit = data.get("limit")
                    if type(limit) is not int or not (20 <= limit <= 5000):
                        raise ValueError("分段字数需在 20–5000 之间")
                    if use_existing:
                        model, language = "sensevoice", "auto"
                    summaries = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
                    qa = summaries.get("qa") if isinstance(summaries.get("qa"), list) else []
                    output = export_transcript(audio, rows, model, language, limit, qa)
                    self.respond(200, {"name": output.name})
                elif self.path == "/api/summary":
                    summaries = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
                    self.respond(200, {"summaries": summaries})
                else:
                    self.respond(200, transcript)
                return
            if self.path not in {"/api/transcribe", "/api/summarize"}:
                self.respond(404, {"error": "找不到操作"})
                return
            template_id = data.get("template", "qa")
            template = get_template(template_id)
            job_id = secrets.token_hex(16)
            is_transcription = self.path == "/api/transcribe"

            profile = None
            if is_transcription and model in {"openai-compat", "volcano"}:
                profile = profiles.resolve(data.get("profile") or model, model)
            elif not is_transcription:
                profile = profiles.resolve(data.get("llm") or "llm", "llm")

            def progress(message, **details):
                with guard:
                    jobs[job_id]["message"] = message
                    for key in ("completed", "position", "duration"):
                        if key in details:
                            jobs[job_id][key] = details[key]

            def run():
                usage.enabled.set(True)
                try:
                    if is_transcription:
                        engine = engine_classes()[model](language=language, progress=progress,
                                                         **({"settings": profile} if profile else {}))
                        plan = None
                        if model == "volcano":
                            plan = RecordingPlan(audio, profile, language)
                            if data.get("restart") is True:
                                plan.clear()
                            engine.checkpoint = plan
                        rows = make_rows(transcribe(audio, engine, progress=progress))
                        if not rows:
                            if plan:
                                plan.clear()
                            raise ValueError("未识别到可用文稿")
                        timing = {}
                        if model == "volcano":
                            rows, timing["alignment"] = calibrate_volcano(audio, rows, language, progress)
                        if model not in {"openai-compat", "volcano"}:
                            usage.record("本地转录", engine.name)
                        elapsed = round(time.monotonic() - started_at, 3)
                        label = profiles.label(profile) if profile else engine.name
                        saved = history.save(audio, {"rows": rows, "elapsed_seconds": elapsed},
                                             model=label, engine=model, language=language, limit=limit, **timing)
                        if plan and plan.split:
                            plan.clear()
                    else:
                        parent = version
                        if not parent:
                            import_history(audio)
                            parent = next((v["id"] for v in history.versions(audio) if not v["parent"]
                                           and (v["engine"] == "existing" if use_existing else
                                                v["engine"] == model and v["language"] == language)), None)
                        _, source = history.read(audio, parent)
                        result = summarize(source["rows"], template_id, profile)
                        saved = history.save(audio, result, parent=parent, model=profiles.label(profile),
                                             template=template_id, label=template.name, limit=limit)
                    status = {"state": "done", "version": saved}
                except Exception as error:
                    status = {"state": "error", "message": str(error) if isinstance(error, (OSError, ValueError, ImportError)) else type(error).__name__}
                with guard:
                    jobs[job_id] = status

            with guard:
                if jobs.get(job_id, {}).get("state") != "running":
                    if any(job.get("state") == "running" for job in jobs.values()):
                        raise ValueError("已有任务正在运行，请等它完成")
                    started_at = time.monotonic()
                    jobs[job_id] = {"state": "running", "message": "正在处理…"}
                    if is_transcription:
                        jobs[job_id]["started_at"] = started_at
                    threading.Thread(target=run, daemon=True).start()
            self.respond(202, {"job": job_id})
        except (ValueError, OSError, AttributeError, TypeError, KeyError, DatabaseError) as error:
            self.respond(400, {"error": str(error)})

    def do_DELETE(self):
        if self.authorized():
            self.respond(405, {"error": "不支持此操作"})


class WorkbenchServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR lets unrelated workbench copies receive the same requests.
    if os.name == "nt":
        allow_reuse_address = False

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()


def local_server(port, *, auto=False):
    try:
        return WorkbenchServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        if not auto or (exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) not in (10013, 10048)):
            raise
        print(f"端口 {port} 已被占用，正在为本次启动分配独立端口。", flush=True)
        return WorkbenchServer(("127.0.0.1", 0), Handler)


class LanServer(WorkbenchServer):
    def verify_request(self, request, client_address):
        return ipaddress.ip_address(client_address[0]) in self.lan_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="本机端口（默认 8766）")
    parser.add_argument("--open", action="store_true", help="打开默认浏览器")
    parser.add_argument("--lan", type=ipaddress.IPv4Interface, metavar="IP/PREFIX",
                        help="在指定私有 IPv4 网卡上为同子网启用口令访问")
    args = parser.parse_args()
    if args.lan and (args.lan.network.prefixlen < 16 or not any(
        args.lan.network.subnet_of(ipaddress.ip_network(network))
        for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    )):
        parser.error("--lan 需要私有 IPv4 地址及实际子网前缀")
    demo = AUDIO_DIR.parent / "demo"
    if not AUDIO_DIR.exists() and demo.is_dir():
        shutil.copytree(demo, AUDIO_DIR)
    if not shutil.which("ffmpeg"):
        print("未找到 FFmpeg，新转录需要将 FFmpeg 加入 PATH。")
    auto = args.open and not args.lan and args.port is None
    with local_server(8766 if args.port is None else args.port, auto=auto) as server:
        lan = None
        if args.lan:
            lan = LanServer((str(args.lan.ip), server.server_port), Handler)
            lan.lan_network = args.lan.network
            password = secrets.token_urlsafe(18)
            lan.lan_auth = b"Basic " + base64.b64encode(f"workbench:{password}".encode())
            threading.Thread(target=lan.serve_forever, daemon=True).start()
            print(f"LAN: http://{args.lan.ip}:{lan.server_port}/", flush=True)
            print(f"Username: workbench | Password: {password}", flush=True)
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if args.open:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if lan:
                lan.shutdown()
                lan.server_close()


if __name__ == "__main__":
    main()
