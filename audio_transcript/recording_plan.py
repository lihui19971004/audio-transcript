"""Local staging for the workbench's long recording jobs."""
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from .engines.volcano import CHUNK_SECONDS, needs_chunks
from .media import media_duration


class RecordingPlan:
    def __init__(self, audio, profile, language):
        stat = audio.stat()
        self.size = stat.st_size
        self.duration = media_duration(audio)
        self.split = needs_chunks(self.size, self.duration)
        key = (profile["id"], profile["base_url"], profile["model"], language,
               stat.st_size, stat.st_mtime_ns, CHUNK_SECONDS)
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]
        self.path = audio.with_name(f"{audio.name}.{digest}.resume.json")
        self.count, self.until, self.rows = 0, 0, []
        if self.split and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.count, self.until, self.rows = data["count"], data["until"], data["rows"]

    def describe(self):
        return dict(size=self.size, duration=self.duration, split=self.split,
                    minutes=CHUNK_SECONDS // 60, completed=self.count, position=self.until,
                    estimated=math.ceil(self.duration / CHUNK_SECONDS) if self.duration > 0.001 else None,
                    ready=not self.split or bool(shutil.which("ffmpeg")))

    def write(self, count, until, rows):
        data = dict(count=count, until=until, rows=rows)
        temp = NamedTemporaryFile("w", dir=self.path.parent, delete=False, encoding="utf-8")
        try:
            with temp:
                json.dump(data, temp, ensure_ascii=False)
            Path(temp.name).replace(self.path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        self.count, self.until, self.rows = count, until, rows

    def clear(self):
        self.path.unlink(missing_ok=True)
        self.count, self.until, self.rows = 0, 0, []
