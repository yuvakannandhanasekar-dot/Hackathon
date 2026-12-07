"""SQLite session store. Holds numbers and text only: angles, flags, plans.

Video is never stored (privacy by design).
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "movesafe.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user TEXT NOT NULL,
    created_at TEXT NOT NULL,
    movement TEXT, view TEXT, risk_level TEXT,
    score REAL, confidence REAL, n_reps INTEGER,
    clip_label TEXT,
    report_json TEXT, plan_json TEXT, explanation_json TEXT, metrics_json TEXT
);
CREATE TABLE IF NOT EXISTS flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    flag_id TEXT, side TEXT, label TEXT, expert TEXT,
    severity REAL, value_num REAL, value_text TEXT, reps TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user, movement, created_at);
"""


def db_path() -> Path:
    return Path(os.environ.get("MOVESAFE_DB", DEFAULT_DB))


@contextmanager
def connect(path: Path | str | None = None):
    p = Path(path or db_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def save_session(user: str, report: dict, plan: dict | None = None, explanation: dict | None = None,
                 clip_label: str = "", created_at: str | None = None, path=None) -> int:
    with connect(path) as con:
        cur = con.execute(
            "INSERT INTO sessions (user, created_at, movement, view, risk_level, score, confidence, n_reps,"
            " clip_label, report_json, plan_json, explanation_json, metrics_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (user.strip() or "athlete", created_at or datetime.now().isoformat(timespec="seconds"),
             report.get("movement"), report.get("view"), report.get("risk_level"), report.get("score"),
             report.get("confidence"), report.get("n_reps"), clip_label,
             json.dumps(report), json.dumps(plan or {}), json.dumps(explanation or {}),
             json.dumps(report.get("metrics", {}))))
        sid = cur.lastrowid
        con.executemany(
            "INSERT INTO flags (session_id, flag_id, side, label, expert, severity, value_num, value_text, reps)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [(sid, f["id"], f["side"], f["label"], f["expert"], f["severity"], f.get("value_num"),
              f["value"], ",".join(map(str, f["reps"]))) for f in report.get("flags", [])])
        return int(sid)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("report_json", "plan_json", "explanation_json", "metrics_json"):
        if k in d and d[k]:
            d[k.replace("_json", "")] = json.loads(d.pop(k))
        else:
            d.pop(k, None)
    return d


def list_users(path=None) -> list[str]:
    with connect(path) as con:
        return [r[0] for r in con.execute("SELECT DISTINCT user FROM sessions ORDER BY user")]


def list_sessions(user: str, movement: str | None = None, limit: int = 50, path=None) -> list[dict]:
    q = ("SELECT id, user, created_at, movement, view, risk_level, score, confidence, n_reps, clip_label,"
         " metrics_json FROM sessions WHERE user = ?")
    args: list = [user]
    if movement:
        q += " AND movement = ?"
        args.append(movement)
    q += " ORDER BY created_at DESC, id DESC LIMIT ?"
    args.append(limit)
    with connect(path) as con:
        rows = [_row(r) for r in con.execute(q, args)]
        for r in rows:
            r["flags"] = [dict(f) for f in con.execute(
                "SELECT flag_id, side, label, severity, value_num, value_text FROM flags WHERE session_id = ?",
                (r["id"],))]
        return rows


def get_session(session_id: int, path=None) -> dict | None:
    with connect(path) as con:
        r = con.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not r:
            return None
        d = _row(r)
        d["flags"] = [dict(f) for f in con.execute("SELECT * FROM flags WHERE session_id = ?", (session_id,))]
        return d


def delete_session(session_id: int, path=None) -> None:
    with connect(path) as con:
        con.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
