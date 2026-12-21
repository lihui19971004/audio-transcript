"""Daily model activity. Never store prompts, filenames or credentials."""
import json
import logging
import threading
from collections import Counter
from contextvars import ContextVar
from datetime import date, timedelta

from .paths import AUDIO_DIR
from . import pricing

LOG = AUDIO_DIR / ".model-usage.jsonl"
enabled = ContextVar("workbench_usage", default=False)
_lock = threading.Lock()


def record(kind, model, response=None):
    if not enabled.get():
        return
    usage = response.get("usage") if isinstance(response, dict) else None
    usage = usage if isinstance(usage, dict) else {}

    def number(key, alias=""):
        value = usage.get(key, usage.get(alias))
        return value if type(value) is int and value >= 0 else None

    incoming = number("input_tokens", "prompt_tokens")
    outgoing = number("output_tokens", "completion_tokens")
    total = number("total_tokens")
    if total is None and None not in (incoming, outgoing):
        total = incoming + outgoing
    event = dict(day=date.today().isoformat(), kind=kind, model=model,
                 tokens=total, incoming=incoming, outgoing=outgoing)
    try:
        with _lock, LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
    except OSError:
        logging.exception("Unable to save model usage")


def report():
    today = date.today()
    days = {(today - timedelta(days=i)).isoformat(): 0 for i in reversed(range(30))}
    tokens = dict.fromkeys(days)
    cost = dict.fromkeys(days)
    cost_peak = dict.fromkeys(days)
    groups = {}
    totals = {name: {"cost": 0.0, "peak": 0.0} for name in ("summary", "speech", "free", "other")}
    unpriced = 0
    if LOG.exists():
        with _lock, LOG.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item["day"] not in days:
                    continue
                day = item["day"]
                days[day] += 1
                if item["tokens"] is not None:
                    tokens[day] = (tokens[day] or 0) + item["tokens"]
                key = item["kind"], item["model"]
                counts = groups.setdefault(key, Counter())
                counts["calls"] += 1
                for field in ("tokens", "incoming", "outgoing"):
                    if item[field] is not None:
                        counts[field] += item[field]
                        counts[field + "_reported"] += 1

                low, high, priced = pricing.estimate(
                    item["kind"], item["model"], item.get("incoming"), item.get("outgoing"))
                if not priced:
                    unpriced += 1
                counts["cost"] = counts.get("cost", 0.0) + low
                counts["cost_peak"] = counts.get("cost_peak", 0.0) + high
                if not priced:
                    counts["unpriced"] = counts.get("unpriced", 0) + 1
                if priced:
                    cost[day] = (cost[day] or 0.0) + low
                    cost_peak[day] = (cost_peak[day] or 0.0) + high
                    bucket = totals[pricing.category_of(item["kind"])]
                    bucket["cost"] += low
                    bucket["peak"] += high
    return {
        "days": days,
        "tokens": tokens,
        "cost": cost,
        "cost_peak": cost_peak,
        "totals": totals,
        "unpriced": unpriced,
        "note": pricing.note(),
        "models": [dict(kind=k, model=m, **c) for (k, m), c in groups.items()],
    }
