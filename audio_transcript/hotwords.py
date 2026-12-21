"""Terminology correction applied after recognition.

This is a safe, engine-agnostic accuracy aid: an exact-substring replacement
map (``错写=正确``) is applied to the recognised text. It does not attempt to
re-score the acoustic model, so it never corrupts text beyond the mappings a
user explicitly writes. Native acoustic hotword biasing is a separate,
engine-specific feature tracked for a later milestone.
"""

from pathlib import Path

DEFAULT_HOTWORDS_FILE = Path(__file__).with_name("hotwords.txt")


def load_corrections(path=None) -> dict[str, str]:
    """Parse a correction file into ``{wrong: correct}``.

    Only ``wrong=correct`` lines are corrections; blank lines and ``#``
    comments are ignored. Plain terms (no ``=``) are reserved for future
    native hotword biasing and currently have no effect.
    """
    path = Path(path) if path else DEFAULT_HOTWORDS_FILE
    corrections: dict[str, str] = {}
    if not path.is_file():
        return corrections
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        wrong, correct = (part.strip() for part in line.split("=", 1))
        if wrong and correct and wrong != correct:
            corrections[wrong] = correct
    return corrections


def apply_corrections(text: str, corrections: dict[str, str]) -> str:
    if not corrections or not text:
        return text
    for wrong, correct in corrections.items():
        text = text.replace(wrong, correct)
    return text
