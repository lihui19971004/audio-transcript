"""Template-driven AI summary generation."""

from __future__ import annotations

import json
import time as _time
from uuid import uuid4

from ..config import llm_settings
from ..paths import CUSTOM_TEMPLATES_FILE
from .providers import chat_completion
from .templates import BUILTIN_TEMPLATES, SummaryTemplate

MAX_CHARS = 250_000


def _clock(seconds: float) -> str:
    return _time.strftime("%H:%M:%S" if seconds >= 3600 else "%M:%S", _time.gmtime(seconds))


def _numbered(rows) -> str:
    return "\n".join(
        f"[{i}] ({_clock(row['start'])}) {row['text']}" for i, row in enumerate(rows, 1)
    )


def load_custom_templates(path=None) -> list[SummaryTemplate]:
    path = path or CUSTOM_TEMPLATES_FILE
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    templates = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not item.get("id") or not item.get("prompt"):
            continue
        templates.append(SummaryTemplate(
            id=str(item["id"]).strip(),
            name=str(item.get("name") or item["id"]).strip(),
            description=str(item.get("description") or "").strip(),
            format="markdown",
            prompt=str(item["prompt"]),
            builtin=False,
        ))
    return templates


def save_custom_templates(templates, path=None) -> None:
    path = path or CUSTOM_TEMPLATES_FILE
    payload = [
        {"id": t.id, "name": t.name, "description": t.description, "prompt": t.prompt}
        for t in templates
    ]
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    part.replace(path)


def list_templates(path=None) -> list[dict]:
    return [t.to_dict() for t in (*BUILTIN_TEMPLATES, *load_custom_templates(path))
            if t.builtin or t.id not in {b.id for b in BUILTIN_TEMPLATES}]


def get_template(template_id: str, path=None) -> SummaryTemplate:
    for template in (*BUILTIN_TEMPLATES, *load_custom_templates(path)):
        if template.id == template_id:
            return template
    raise ValueError(f"未知的总结模板：{template_id}")


def update_template(data, path=None):
    items = load_custom_templates(path)
    key = data.get("id") or uuid4().hex
    if any(t.id == key for t in BUILTIN_TEMPLATES):
        raise ValueError("内置模板仅供查看")
    old = next((t for t in items if t.id == key), None)
    if data.get("id") and not old:
        raise ValueError("模板已不存在，请刷新页面")
    if data.get("delete") is True:
        if not old:
            raise ValueError("请选择要删除的模板")
        items.remove(old)
    else:
        name = data.get("name", "").strip()
        prompt = data.get("prompt", "").strip()
        if not name or not prompt or len(name) > 60 or len(prompt) > 20000:
            raise ValueError("模板名需为 1–60 字，提示词需为 1–20000 字")
        if any(t.id != key and t.name.casefold() == name.casefold() for t in (*BUILTIN_TEMPLATES, *items)):
            raise ValueError("模板名称已存在")
        item = SummaryTemplate(id=key, name=name, prompt=prompt, builtin=False,
                               description=data.get("description", "").strip())
        if old:
            items[items.index(old)] = item
        else:
            items.append(item)
    save_custom_templates(items, path)
    return {"id": key, "templates": list_templates(path)}


def _source_index(item, rows):
    """把模型给的段落编号（1 起）换算成 rows 下标；无效时返回 None。"""
    try:
        index = int(item["source"]) - 1
    except (KeyError, ValueError, TypeError):
        return None
    return index if 0 <= index < len(rows) else None


def _parse_qa(content: str, rows) -> list[dict]:
    items = json.loads(content).get("qa", [])
    qa = []
    for item in items:
        index = _source_index(item, rows)
        if index is None:
            continue
        if isinstance(item.get("question"), str) and isinstance(item.get("answer"), str):
            category = item.get("category")
            qa.append({
                "question": item["question"],
                "answer": item["answer"],
                "start": rows[index]["start"],
                "category": category.strip() if isinstance(category, str) else "",
            })
    return qa


def _parse_chapters(items, rows) -> list[dict]:
    """章节绑定真实时间戳：模型只给段落编号，时间由程序映射，不会漂移。"""
    chapters, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        index = _source_index(item, rows)
        if not isinstance(title, str) or index is None:
            continue
        start = rows[index]["start"]
        if start in seen:          # 同一段落开始的章节只保留第一条
            continue
        seen.add(start)
        chapters.append({"title": title.strip(), "start": start})
    chapters.sort(key=lambda chapter: chapter["start"])
    for position, chapter in enumerate(chapters):
        following = chapters[position + 1]["start"] if position + 1 < len(chapters) else None
        chapter["end"] = following
    return chapters


def _parse_deep(content: str, rows) -> dict:
    data = json.loads(content)
    summary = data.get("summary")
    if not isinstance(summary, str):
        summary = ""
    keypoints = [p.strip() for p in data.get("keypoints") or []
                 if isinstance(p, str) and p.strip()]
    chapters = _parse_chapters(data.get("chapters"), rows)
    if not summary and not keypoints and not chapters:
        raise ValueError()
    return {"summary": summary.strip(), "keypoints": keypoints, "chapters": chapters}


def summarize(rows, template_id: str, settings: dict | None = None, *, template=None):
    """Generate a summary for ``rows`` with the given template.

    Returns ``qa`` items for the QA template, chapter items for 章节速览,
    a dict for 文稿章节与概览, and markdown text otherwise.
    """
    template = template or get_template(template_id)
    settings = settings or llm_settings()
    numbered = _numbered(rows)
    if not numbered or len(numbered) > MAX_CHARS:
        raise ValueError("文稿为空，或超过单次总结的 25 万字符上限")
    kind = template.kind or ("qa" if template.format == "json" else "")
    content = chat_completion(settings, template.prompt, numbered,
                              json_mode=template.format == "json",
                              max_tokens=16384 if kind == "deep" else 8192)
    if kind == "qa":
        try:
            qa = _parse_qa(content, rows)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            raise ValueError("LLM 服务返回的 QA 格式无效，请重试") from None
        if not qa:
            raise ValueError("LLM 服务返回的 QA 为空，请重试")
        return qa
    if kind == "chapters":
        try:
            chapters = _parse_chapters(json.loads(content).get("chapters"), rows)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            raise ValueError("LLM 服务返回的章节格式无效，请重试") from None
        if not chapters:
            raise ValueError("LLM 服务返回的章节为空，请重试")
        return chapters
    if kind == "deep":
        try:
            return _parse_deep(content, rows)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            raise ValueError("LLM 服务返回的结构化总结格式无效，请重试") from None
    return content.strip()
