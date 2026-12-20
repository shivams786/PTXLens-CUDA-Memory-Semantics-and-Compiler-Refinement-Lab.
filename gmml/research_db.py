"""Schema 1. One transaction per completed unit, portable JSON payloads."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .probes import save


@contextmanager
def database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise ValueError("unsupported research schema")
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, data TEXT NOT NULL, PRIMARY KEY(kind,id))"
            )
            db.execute("PRAGMA user_version=1")
        yield db
    finally:
        db.close()


def put(db, kind, key, item):
    db.execute(
        "INSERT OR REPLACE INTO records VALUES (?,?,?)",
        (kind, key, json.dumps(item, allow_nan=False)),
    )


def query(db, kind):
    for key, data in db.execute(
        "SELECT id,data FROM records WHERE kind=? ORDER BY id", (kind,)
    ):
        yield key, json.loads(data)


def export(path, kind, out=None):
    with database(path) as db:
        records = dict(query(db, kind))
    if out:
        save(out, records)
    return records


def record(path, kind, key, item):
    with database(path) as db, db:
        put(db, kind, key, item)
