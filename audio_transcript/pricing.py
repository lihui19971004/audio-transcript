"""按公开牌价估算费用，不涉及任何账户信息。

价格来源：
- DeepSeek 官网「模型 & 价格」，元 / 百万 tokens，区分空闲与高峰时段。
  高峰时段为北京时间工作日 9:00–12:00、14:00–18:00。
- 火山方舟豆包大模型，元 / 百万 tokens，音频输入单独计价，无峰谷差异。

估算口径：输入一律按「缓存未命中」计价（偏保守，实际往往更低）；
由于用量日志只记录日期不记录时刻，结果给出空闲与高峰两条边界。
拿不到公开单价的模型（如按分钟计费的 whisper）标记为未知，不做猜测。
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

try:  # 北京时间；缺少 tzdata 时退回本地时间
    from zoneinfo import ZoneInfo

    BEIJING = ZoneInfo("Asia/Shanghai")
except Exception:  # pragma: no cover - 环境缺少时区库
    BEIJING = timezone(timedelta(hours=8))

PEAK_WINDOWS = ((time(9, 0), time(12, 0)), (time(14, 0), time(18, 0)))

# (缓存命中, 缓存未命中, 输出)，每项为 (空闲时段单价, 高峰时段单价)
DEEPSEEK = {
    "flash": ((0.02, 0.04), (1.0, 2.0), (4.0, 8.0)),
    "pro": ((0.15, 0.30), (4.5, 9.0), (13.5, 27.0)),
}

# 火山方舟豆包大模型：音频输入 / 音频缓存命中 / 输出
DOUBAO = {"input": 12.0, "hit": 2.4, "output": 2.7}

CATEGORIES = {"AI 总结": "summary", "在线识别": "speech", "本地转录": "free"}

CATEGORY_NAMES = {"summary": "AI 总结", "speech": "在线语音", "free": "本地转录"}


def category_of(kind: str) -> str:
    return CATEGORIES.get(kind, "other")


def is_peak(moment: datetime | None = None) -> bool:
    """北京时间工作日的高峰时段。"""
    moment = (moment or datetime.now(BEIJING)).astimezone(BEIJING)
    if moment.weekday() >= 5:
        return False
    clock = moment.time()
    return any(start <= clock < end for start, end in PEAK_WINDOWS)


def _deepseek_family(model: str) -> str:
    return "pro" if "pro" in (model or "").lower() else "flash"


def _doubao(model: str) -> bool:
    name = (model or "").lower()
    return "doubao" in name or "seed" in name


def estimate(kind: str, model: str, incoming, outgoing) -> tuple[float, float, bool]:
    """返回 ``(空闲时段估算, 高峰时段估算, 是否有公开单价)``，单位为元。"""
    incoming = incoming or 0
    outgoing = outgoing or 0
    category = category_of(kind)
    if category == "free":
        return 0.0, 0.0, True
    if category == "summary":
        hit, miss, output = DEEPSEEK[_deepseek_family(model)]
        off = incoming / 1e6 * miss[0] + outgoing / 1e6 * output[0]
        peak = incoming / 1e6 * miss[1] + outgoing / 1e6 * output[1]
        return off, peak, True
    if category == "speech":
        if not _doubao(model):
            return 0.0, 0.0, False
        cost = incoming / 1e6 * DOUBAO["input"] + outgoing / 1e6 * DOUBAO["output"]
        return cost, cost, True
    return 0.0, 0.0, False


def note() -> str:
    return ("费用按公开牌价估算：AI 总结用 DeepSeek 官网价（输入按缓存未命中计），"
            "在线语音用火山方舟豆包音频价；用量日志不含时刻，故给出空闲与高峰两个边界。")
