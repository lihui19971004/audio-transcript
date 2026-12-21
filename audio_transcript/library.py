"""Filesystem-backed recording tree and linked workbench files."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote

from . import history

FORMATS = {".mp3", ".wav", ".m4a"}


def validate(name):
    if (not isinstance(name, str) or not name.strip() or name in (".", "..")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((" ", "."))
            or (os.path.isreserved(name) if hasattr(os.path, "isreserved") else Path(name).is_reserved()) or name.startswith(".") or len(name) > 200):
        raise ValueError("名称无效，请检查特殊字符、长度或末尾空格")
    return name


def linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def locate(root, key, *, folder=False):
    if not isinstance(key, str):
        raise ValueError("路径无效")
    path = root
    if key or not folder:
        for part in key.split("/"):
            path = path / validate(part)
            if linked(path) or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("不支持链接目录")
    if folder:
        if not path.is_dir():
            raise ValueError("文件夹不存在")
    elif not path.is_file() or path.suffix.lower() not in FORMATS:
        raise ValueError("音频文件不存在")
    return path.resolve()


def folder_preview(root, source):
    root = root.resolve()
    folder = locate(root, source, folder=True)
    if folder == root:
        raise ValueError("不能删除录音根目录")
    files, folders, stamp = [], [], []

    def collect(path):
        if linked(path) or not path.resolve().is_relative_to(folder):
            raise ValueError("目录中存在链接，请先移除链接")
        stat = path.stat()
        name = path.relative_to(folder).as_posix()
        stamp.append((name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        if path.is_dir():
            for child in sorted(path.iterdir()):
                collect(child)
            if path != folder:
                folders.append(name)
        else:
            files.append(name)

    collect(folder)
    token = hashlib.sha256(repr((str(folder), stamp)).encode()).hexdigest()
    return dict(files=files, folders=folders, token=token,
                recordings=sum(Path(name).suffix.lower() in FORMATS for name in files))


def delete_folder(root, source, token):
    folder = locate(root, source, folder=True)
    info = folder_preview(root, source)
    if token != info["token"]:
        raise ValueError("文件夹内容已变化，请重新确认")
    # Only remove the entries shown in the preview, never newly added files.
    for name in info["files"]:
        (folder / name).unlink()
    for name in info["folders"]:
        (folder / name).rmdir()
    folder.rmdir()


def rename_folder(root, source, name):
    root = root.resolve()
    path = locate(root, source, folder=True)
    if path == root:
        raise ValueError("不能重命名根目录")
    target = path.with_name(validate(name))
    if target != path and (linked(target) or target.exists()):
        raise ValueError("已存在同名文件夹或文件")
    if path.name != target.name:
        path.rename(target)
    return target.relative_to(root).as_posix()


def move_folder(root, source, destination):
    root = root.resolve()
    path = locate(root, source, folder=True)
    parent = locate(root, destination, folder=True)
    if path == root or parent.is_relative_to(path):
        raise ValueError("不能移动根目录，或将文件夹移入自身及其子文件夹")
    target = parent / path.name
    if target != path:
        if linked(target) or target.exists():
            raise ValueError("目标目录中已存在同名文件夹或文件")
        path.rename(target)
    return target.relative_to(root).as_posix()


def scan(root):
    files, folders = [], []
    for base, dirs, names in os.walk(root):
        path = Path(base)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not linked(path / d))
        folders.extend((path / d).relative_to(root).as_posix() for d in dirs)
        for name in sorted(names):
            file = path / name
            if file.suffix.lower() in FORMATS and not name.startswith(".") and not linked(file):
                files.append(file.relative_to(root).as_posix())
    return files, folders


def related(audio):
    paths = [audio]
    siblings = list(audio.parent.iterdir())
    shared = any(p != audio and p.stem.casefold() == audio.stem.casefold()
                 and p.suffix.lower() in FORMATS for p in siblings)
    pattern = re.compile(re.escape(audio.name) +
                         r"(?:\.(?:[0-9a-f]{12}|existing)\.(?:transcript|summary|qa|resume)\.json"
                         r"|__.+?__[^_]+__约\d+字(?:__v\d+)?\.html)", re.I)
    for path in siblings:
        if not path.is_file() or linked(path):
            continue
        if pattern.fullmatch(path.name):
            paths.append(path)
        elif not shared and path.stem.casefold() == audio.stem.casefold() and path.suffix.lower() in (".txt", ".html"):
            paths.append(path)
    return paths


def preview(audio):
    paths = related(audio)
    versions = history.versions(audio)
    ids = sorted(item["id"] for item in versions)
    stamp = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    token = hashlib.sha256(repr((str(audio), stamp, ids)).encode()).hexdigest()
    return dict(files=[p.name for p in paths], versions=len(ids), token=token,
                reviews=[[v["parent"], v["id"]] for v in versions if v["parent"]])


def remove(audio, token):
    info = preview(audio)
    if token != info["token"]:
        raise ValueError("文件已变化，请重新确认")
    # Stage only individually matched files. Restore them if Windows has a file locked.
    stage = Path(tempfile.mkdtemp(dir=audio.parent, prefix=".delete-"))
    moved = []
    try:
        with history.database(audio) as db:
            db.execute("DELETE FROM versions WHERE audio=?", (audio.name,))
            for name in info["files"]:
                original = audio.parent / name
                original.rename(stage / name)
                moved.append(original)
    except Exception:
        for path in reversed(moved):
            (stage / path.name).rename(path)
        stage.rmdir()
        raise
    for path in moved:
        (stage / path.name).unlink()
    stage.rmdir()


def relocate(audio, target):
    if target == audio and target.name == audio.name:
        return
    if linked(target) or (target.exists() and target != audio):
        raise ValueError("目标已有同名录音")
    if target != audio and (len(related(target)) > 1 or history.versions(target)):
        raise ValueError("目标存在同名关联文稿，请更换名称")
    plan = {}
    for path in related(audio):
        if path == audio:
            dest = target
        elif path.stem == audio.stem:
            dest = target.with_suffix(path.suffix)
        else:
            dest = target.with_name(target.name + path.name[len(audio.name):])
        if linked(dest) or (dest.exists() and dest != path):
            raise ValueError("目标存在同名文件：" + dest.name)
        plan[path] = dest
    moved, originals = [], {}
    try:
        with history.database(audio) as db:
            if target.parent != audio.parent:
                db.execute("ATTACH DATABASE ? AS dest", (str(target.parent / ".history.sqlite3"),))
                db.execute("""INSERT INTO dest.versions SELECT ?,id,parent,created,metadata,content
                              FROM main.versions WHERE audio=?""", (target.name, audio.name))
                db.execute("DELETE FROM main.versions WHERE audio=?", (audio.name,))
            else:
                db.execute("UPDATE versions SET audio=? WHERE audio=?", (target.name, audio.name))
            for path, dest in plan.items():
                path.rename(dest)
                moved.append((path, dest))
                if dest.suffix.lower() == ".html" and audio.name != target.name:
                    original = dest.read_bytes()
                    revised = original.replace(('src="' + quote(audio.name) + '"').encode(),
                                               ('src="' + quote(target.name) + '"').encode())
                    if original != revised:
                        originals[dest] = original
                        dest.write_bytes(revised)
    except Exception:
        for path, dest in reversed(moved):
            if dest in originals:
                dest.write_bytes(originals[dest])
            dest.rename(path)
        raise


def matches(audio, query):
    needle = query.lower()
    results = []
    with history.database(audio) as db:
        for version, parent, raw in db.execute(
                "SELECT id,parent,content FROM versions WHERE audio=? ORDER BY created DESC", (audio.name,)):
            data = json.loads(raw)
            if not parent:
                text = "".join(r["text"] for r in data["rows"])
            elif isinstance(data, list):
                text = " ".join(str(row.get(k, "")) for row in data for k in ("category", "question", "answer", "title"))
            else:
                text = str(data)
            pos = text.lower().find(needle)
            if pos >= 0:
                results.append(dict(draft=parent or version, review=version if parent else "",
                                    snippet=text[max(0, pos-14):pos+len(query)+24]))
    return results
