"""Timestamp helpers shared by the pipeline and engines."""


def seconds(timestamp: str) -> float:
    """Convert ``HH:MM:SS.mmm`` to float seconds."""
    hours, minutes, secs = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(secs)


def timestamp(sample, rate: int) -> str:
    """Convert a sample index at ``rate`` to ``HH:MM:SS.mmm``."""
    whole, millis = divmod(round(sample * 1000 / rate), 1000)
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_seconds(value: float) -> str:
    """Convert float seconds to ``HH:MM:SS.mmm``."""
    whole, millis = divmod(round(value * 1000), 1000)
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
