"""Append-only workbench snapshots, scoped to one recording."""
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from uuid import uuid4


@contextmanager
def database(audio):
    with closing(sqlite3.connect(audio.parent / ".history.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS versions (
            audio TEXT, id TEXT, parent TEXT, created TEXT, metadata TEXT, content TEXT,
            PRIMARY KEY(audio, id))""")
        yield db


def save(audio, content, *, parent="", **metadata):
    with database(audio) as db:
        return insert(db, audio, content, parent=parent, **metadata)


def insert(db, audio, content, *, parent="", source=None, **metadata):
    version = uuid4().hex
    when = datetime.now()
    if source:
        when = datetime.fromtimestamp(source.stat().st_mtime)
        metadata["legacy"] = True
    db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)",
               (audio.name, version, parent, when.isoformat(timespec="microseconds"),
                json.dumps(metadata), json.dumps(content, ensure_ascii=False)))
    return version


def versions(audio):
    with database(audio) as db:
        return [dict(id=v, parent=p, created=t, **json.loads(meta))
                for v, p, t, meta in db.execute(
                    """SELECT id,parent,created,metadata FROM versions
                    WHERE audio=? ORDER BY created DESC, rowid DESC""", (audio.name,))]


def read(audio, version, parent=""):
    with database(audio) as db:
        row = db.execute("""SELECT metadata,content FROM versions
                          WHERE audio=? AND id=? AND parent=?""", (audio.name, version, parent)).fetchone()
    if not row:
        raise ValueError("未找到对应的历史版本")
    return json.loads(row[0]), json.loads(row[1])
