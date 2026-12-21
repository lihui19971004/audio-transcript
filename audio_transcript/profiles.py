"""Named online models for the workbench."""
import json
import threading
from urllib.parse import urlsplit
from uuid import uuid4

from .config import asr_settings, llm_settings, volc_asr_settings, mask_secret
from .paths import PROJECT_ROOT

PATH = PROJECT_ROOT / ".env.models.json"
_lock = threading.Lock()


def load():
    if PATH.exists():
        return json.loads(PATH.read_text(encoding="utf-8"))
    defaults = [("openai-compat", asr_settings()), ("volcano", volc_asr_settings()),
                ("llm", llm_settings())]
    return [dict(id=kind, kind=kind, name=cfg["model"], **cfg) for kind, cfg in defaults]


def label(item):
    if item["name"] == item["model"]:
        return item["model"]
    return f"{item['name']} ({item['model']})"


def public():
    return [dict(item, api_key=mask_secret(item["api_key"])) for item in load()]


def resolve(key, kind):
    for item in load():
        if item["id"] == key and item["kind"] == kind:
            if not item["api_key"]:
                raise ValueError("请先配置模型密钥")
            return item
    raise ValueError("所选模型已不存在，请刷新页面")


def update(data):
    with _lock:
        items = load()
        key = data.get("id")
        old = next((p for p in items if p["id"] == key), None)
        if key and not old:
            raise ValueError("模型不存在")
        if data.get("delete") is True:
            if not old:
                raise ValueError("请选择要删除的模型")
            items.remove(old)
        else:
            kind = data["kind"]
            if kind not in ("llm", "openai-compat", "volcano"):
                raise ValueError("未知模型类型")
            url = data["base_url"].strip().rstrip("/")
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
                raise ValueError("请填写有效的 HTTP 或 HTTPS 服务地址")
            secret = data.get("api_key", "").strip()
            if not secret and old and old["base_url"].rstrip("/") == url:
                secret = old["api_key"]
            if not secret or secret.startswith("***"):
                raise ValueError("新增模型或变更服务地址时，请填写 API Key")
            model = data["model"].strip()
            name = data.get("name", "").strip() or model
            if not model:
                raise ValueError("请填写模型 ID")
            item = dict(id=key or uuid4().hex, kind=kind, model=model, name=name,
                        base_url=url, api_key=secret)
            if old:
                items[items.index(old)] = item
            else:
                items.append(item)
        temp = PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(PATH)
