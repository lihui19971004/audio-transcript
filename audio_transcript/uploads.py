"""Import local recordings and extract a single audio track from videos."""
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import library

VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".wmv", ".flv",
         ".mpeg", ".mpg", ".ts", ".mts", ".m2ts", ".3gp"}


def extract_audio(source, output):
    try:
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
            "-format_whitelist", "mov,matroska,webm,avi,asf,flv,mpeg,mpegts",
            "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-map_metadata", "-1", "-map_chapters", "-1", "-c:a", "aac",
            "-ac", "2", "-ar", "48000", "-b:a", "128k", "-abort_on", "empty_output",
            str(output),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=7200)
    except FileNotFoundError as exc:
        raise ValueError("视频提取需要 FFmpeg，请安装后重启工作台") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("提取音频超时，请缩短视频后重试") from exc
    if result.returncode or not output.is_file() or not output.stat().st_size:
        if b"matches no streams" in result.stderr:
            raise ValueError("视频没有可用音轨，请选择带声音的视频")
        raise ValueError("无法提取音频，请检查视频是否损坏或格式是否受支持")


def import_recording(folder, name, stream, length):
    target = folder / library.validate(name)
    video = target.suffix.lower() in VIDEO
    if video:
        target = target.with_suffix(".m4a")
    elif target.suffix.lower() not in library.FORMATS:
        raise ValueError("请选择 MP3、M4A、WAV 音频或 MP4、MOV、MKV 等视频")
    if target.exists() or library.linked(target):
        raise ValueError(f"同名录音已存在：{target.name}，请改名后重新上传")
    # Keep temporary video files outside the library, even during conversion.
    with tempfile.TemporaryDirectory(prefix="recording-import-") as tmp:
        source = Path(tmp) / ("input" + Path(name).suffix.lower())
        with source.open("xb") as dest:
            while length:
                block = stream.read(min(256 * 1024, length))
                if not block:
                    raise ValueError("上传中断，请重新选择文件")
                dest.write(block)
                length -= len(block)
        output = Path(tmp) / "audio.m4a" if video else source
        if video:
            extract_audio(source, output)
        with output.open("rb") as src, target.open("xb") as dest:
            try:
                shutil.copyfileobj(src, dest, 1024 * 1024)
                dest.flush()
            except OSError:
                dest.close()
                target.unlink(missing_ok=True)
                raise
    return target, video
