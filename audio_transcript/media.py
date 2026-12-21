"""Media helpers shared by engines."""

from __future__ import annotations

import subprocess
from pathlib import Path


def media_duration(path) -> float:
    """Return the audio duration in seconds via ffprobe (0.001 on failure)."""
    try:
        output = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float(output.stdout.strip())
    except (OSError, ValueError):
        return 0.001
