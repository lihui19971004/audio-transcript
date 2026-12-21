"""Transfer local speech timings to a remote transcript without rewriting its words."""
import re

import numpy as np

from .engines.volcano import INLINE_CLOCK


def align(rows, reference):
    """Return calibrated rows and the old-to-new row start map, or None on mismatch."""
    from rapidfuzz.distance import Levenshtein

    pieces, source, target, times = [], [], [], []
    for row in rows:
        for part in INLINE_CLOCK.split(row["text"].replace("[无语音]", "")):
            part = part.strip()
            if part:
                pieces.append((row, part))
                source.extend(c for c in part if not c.isspace())
    for row in reference:
        chars = [c for c in row["text"] if not c.isspace()]
        if len(chars) != len(row["at"]):
            return None
        target.extend(chars)
        times.extend(row["at"])

    def normalized(chars):
        indices = [i for i, c in enumerate(chars) if c.isalnum()]
        return [chars[i].lower() for i in indices], indices

    left, li = normalized(source)
    right, ri = normalized(target)
    if min(len(left), len(right)) < 4:
        return None
    anchors = {}
    # Ignore isolated matches (especially fillers in omitted speech).
    for op, i, j, k, m in Levenshtein.opcodes(left, right):
        if op == "equal" and j - i >= 2:
            anchors.update(zip(li[i:j], ri[k:m]))
    if len(anchors) < .5 * max(len(left), len(right)):
        return None

    anchors.setdefault(0, 0)
    anchors.setdefault(len(source) - 1, len(times) - 1)
    x, y = zip(*sorted(anchors.items()))
    pos = np.interp(np.arange(len(source)), x, y)
    clock = np.maximum.accumulate(times)
    lo, hi = clock[np.floor(pos).astype(int)], clock[np.ceil(pos).astype(int)]
    # Interpolate in character space so pauses aren't spread over the sentence.
    at = lo + (pos % 1) * np.minimum(hi - lo, .35)
    at = at.round(3).tolist()
    result, starts = [], {}
    cursor = 0
    for row, part in pieces:
        offsets = [m.start() for m in re.finditer(r"\S", part)] + [len(part)]
        stop = cursor + len(offsets) - 1
        first = cursor
        for i in range(cursor + 1, stop + 1):
            if i < stop and at[i] - at[i - 1] < .85:
                continue
            end = min(at[i] if i < len(at) else reference[-1]["end"], round(at[i-1] + .3, 3))
            text = part[offsets[first-cursor]:offsets[i-cursor]].strip()
            starts.setdefault(row["start"], at[first])
            result.append(dict(row, text=text, start=at[first], end=end, at=at[first:i]))
            first = i
        cursor = stop
    return result, starts
