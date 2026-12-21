"""Shared transcription pipeline: FFmpeg decode, VAD, alignment, HTML export.

This module owns the parts that are identical for every engine (decoding audio
to PCM, voice-activity segmentation, character-level time alignment and HTML
rendering). The actual recognition is delegated to an :class:`ASREngine`.
"""

import argparse
import html
import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

from .engines import ENGINE_IDS, get_engine
from .hotwords import apply_corrections, load_corrections
from .languages import LANGUAGES
from .paths import SILERO_VAD, WEB_DIR
from .timecode import seconds, timestamp

TIME = r"\d{2,}:\d{2}:\d{2}\.\d{3}"
LINE = re.compile(rf"\[({TIME}) - ({TIME})\]\s+(\S.*)")
AUDIO_EXTENSIONS = {".mp3", ".m4a", ".wav"}


def read_transcript(path):
    segments = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        match = LINE.fullmatch(line.strip())
        if not match:
            raise ValueError(f"{path.name} 第 {number} 行须为 [HH:MM:SS.mmm - HH:MM:SS.mmm] 文本")
        start, end, content = match.groups()
        if seconds(end) <= seconds(start) or (segments and seconds(start) < seconds(segments[-1][0])):
            raise ValueError(f"{path.name} 第 {number} 行的时间范围或顺序无效")
        segments.append((start, end, content))
    return segments


def decode_command(audio, rate):
    return ["ffmpeg", "-v", "error", "-nostdin", "-i", str(audio),
            "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"]


def transcribe(audio, engine, *, existing=None, progress=print, corrections=None):
    """Transcribe an audio file with the given engine.

    Returns segments as ``(start, end, content, tokens)`` tuples where ``start``
    and ``end`` are ``HH:MM:SS.mmm`` strings and ``tokens`` carry word/char-level
    second offsets for alignment.
    """
    import numpy as np
    import sherpa_onnx

    if corrections is None:
        corrections = load_corrections()

    if engine.supports_file_transcription:
        if existing is not None:
            raise ValueError(f"{engine.name} 不支持为已有文稿补齐字级时间，请直接转录")
        segments = engine.transcribe_file(audio, progress=progress)
        return [
            (start, end, apply_corrections(content, corrections), tokens)
            for start, end, content, tokens in segments
        ]

    rate = 16000
    engine.ensure_loaded()
    command = decode_command(audio, rate)

    if existing is not None:
        progress("正在为已有文稿补齐字级时间…", flush=True)
        with tempfile.TemporaryFile() as pcm:
            if subprocess.run(command, stdout=pcm).returncode:
                raise ValueError("FFmpeg 未能完整解码音频")
            aligned = []
            for start, end, content in existing:
                first, last = (round(seconds(value) * rate) for value in (start, end))
                pcm.seek(first * 4)
                samples = np.frombuffer(pcm.read((last - first) * 4), dtype="<f4")
                tokens = engine.recognize(samples, rate)[1] if len(samples) >= rate // 10 else []
                aligned.append((start, end, content, tokens))
                if len(aligned) % 100 == 0:
                    progress(f"已对齐 {len(aligned)}/{len(existing)} 段", flush=True)
            return aligned

    config = sherpa_onnx.VadModelConfig()
    config.sample_rate = rate
    config.silero_vad.model = str(SILERO_VAD)
    config.silero_vad.max_speech_duration = 18
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    window = config.silero_vad.window_size
    segments = []
    total = 0
    next_update = 120

    def collect():
        while not vad.empty():
            part = vad.front
            start = part.start
            samples = np.array(part.samples, dtype=np.float32, copy=True)
            vad.pop()
            end = min(start + len(samples), total)
            if end <= start:
                continue
            content, tokens = engine.recognize(samples[:end - start], rate)
            if content:
                content = apply_corrections(content, corrections)
                segments.append((timestamp(start, rate), timestamp(end, rate), content, tokens))

    progress("正在本地转录…", flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            while block := decoder.stdout.read(window * 4 * 32):
                frames = np.frombuffer(block, dtype="<f4")
                for offset in range(0, len(frames), window):
                    chunk = frames[offset:offset + window]
                    total += len(chunk)
                    if len(chunk) < window:
                        chunk = np.pad(chunk, (0, window - len(chunk)))
                    vad.accept_waveform(chunk)
                    collect()
                if total >= next_update * rate:
                    progress(f"已处理 {timestamp(total, rate)}，识别 {len(segments)} 段", flush=True)
                    next_update += 120
            if decoder.wait():
                raise ValueError("FFmpeg 未能完整解码音频")
            vad.flush()
            collect()
        finally:
            if decoder.poll() is None:
                decoder.kill()
    return segments


def character_times(content, tokens, start, end):
    duration = end - start
    source, offsets = [], []
    for index, (token, offset) in enumerate(tokens):
        chars = [char for char in token.removesuffix("@@").replace("▁", " ") if not char.isspace()]
        left = max(offsets[-1] if offsets else 0, min(duration, offset))
        right = min(duration, tokens[index + 1][1]) if index + 1 < len(tokens) else duration
        for pos, char in enumerate(chars):
            source.append(char)
            offsets.append(left + max(0, right - left) * pos / len(chars))

    target = [char for char in content if not char.isspace()]
    anchors = {-1: 0, len(target): duration}
    for match in SequenceMatcher(None, source, target, autojunk=False).get_matching_blocks():
        for index in range(match.size):
            anchors[match.b + index] = offsets[match.a + index]

    timing = []
    points = sorted(anchors.items())
    for (left, begin), (right, finish) in zip(points, points[1:]):
        for pos in range(max(0, left), right):
            fraction = (pos - max(left, 0)) / (right - max(left, 0))
            timing.append(start + begin + (finish - begin) * fraction)
    return timing


def timed_characters(content, tokens, start, end):
    times = iter(character_times(content, tokens, start, end))
    return "".join(html.escape(char) if char.isspace() else
                   f'<span class="char" data-at="{next(times):.3f}">{html.escape(char)}</span>'
                   for char in content)


def write_html(audio, output, segments, replace=False):
    rows = []
    for start, end, content, tokens in segments:
        rows.append(
            f'<li><button type="button" class="segment" data-start="{seconds(start):.3f}" '
            f'data-end="{seconds(end):.3f}"><time>{start.rsplit(".", 1)[0]}</time>'
            f'<span>{timed_characters(content, tokens, seconds(start), seconds(end))}</span></button></li>'
        )
    template = (WEB_DIR / "transcript.html").read_text(encoding="utf-8")
    values = {"TITLE": html.escape(audio.stem), "AUDIO": quote(audio.name),
              "ROWS": "\n".join(rows), "QA": ""}
    page = re.sub(r"@@(TITLE|AUDIO|ROWS|QA)@@", lambda match: values[match[1]], template)
    if not replace:
        with output.open("x", encoding="utf-8") as file:
            file.write(page)
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(page)
            file.close()
            temporary.replace(output)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def transcribe_file(audio, *, model="sensevoice", language=None, existing=None,
                    progress=print, corrections=None):
    """Convenience wrapper that builds an engine from the registry."""
    language = language or ("auto" if model in ("paraformer", "paraformer-pytorch") else "zh")
    engine = get_engine(model, language=language, progress=progress)
    return transcribe(audio, engine, existing=existing, progress=progress, corrections=corrections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="本地 MP3、M4A 或 WAV 文件")
    parser.add_argument("--transcript", type=Path, help="指定已有的时间戳 TXT 文稿")
    parser.add_argument("--replace-html", action="store_true", help="更新已有 HTML")
    parser.add_argument("--model", choices=ENGINE_IDS)
    parser.add_argument("--language", choices=LANGUAGES)
    args = parser.parse_args()
    audio = args.audio.resolve()
    output = audio.with_suffix(".html")
    transcript = args.transcript or audio.with_suffix(".txt")
    try:
        if audio.suffix.lower() not in AUDIO_EXTENSIONS or not audio.is_file():
            raise ValueError("请提供存在的 MP3、M4A 或 WAV 文件")
        if output.exists() and not args.replace_html:
            raise FileExistsError(f"HTML 已存在：{output}。可用 --replace-html 更新")
        reuse = args.transcript is not None or (transcript.exists() and not (args.model or args.language))
        segments = transcribe_file(audio, model=args.model or "sensevoice",
                                   language=args.language,
                                   existing=read_transcript(transcript) if reuse else None)
        if not segments:
            raise ValueError("没有可生成页面的文稿段落")
        if not reuse and not transcript.exists():
            with transcript.open("x", encoding="utf-8") as file:
                file.writelines(f"[{start} - {end}] {content}\n" for start, end, content, _ in segments)
        write_html(audio, output, segments, replace=args.replace_html)
        print(f"已生成 {len(segments)} 段的同步文稿：{output}")
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"生成失败：{error}\n")


if __name__ == "__main__":
    main()
