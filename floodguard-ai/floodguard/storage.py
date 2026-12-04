"""SQLite storage: watchlist, risk history, alerts, subscribers, users, audit log, zones,
relief camps and their resources, SOS requests and emergency alerts."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS locations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    admin1       TEXT DEFAULT '',
    country      TEXT DEFAULT '',
    lat          REAL NOT NULL,
    lon          REAL NOT NULL,
    created_at   REAL NOT NULL,
    last_score   INTEGER,
    last_level   TEXT,
    last_checked REAL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    score       INTEGER NOT NULL,
    level       TEXT NOT NULL,
    rain_24h    REAL,
    rain_72h    REAL,
    river_ratio REAL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_loc ON snapshots(location_id, created_at);
CREATE TABLE IF NOT EXISTS alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id  INTEGER NOT NULL,
    created_at   REAL NOT NULL,
    kind         TEXT NOT NULL,      -- 'warning' or 'all_clear'
    level        TEXT NOT NULL,
    score        INTEGER NOT NULL,
    title        TEXT NOT NULL,
    message      TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_alerts_time ON alerts(created_at);
CREATE TABLE IF NOT EXISTS subscribers (
    chat_id    INTEGER PRIMARY KEY,
    name       TEXT DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL,           -- viewer, operator, admin
    active        INTEGER NOT NULL DEFAULT 1,
    session_epoch INTEGER NOT NULL DEFAULT 0, -- bumped to sign the user out everywhere
    created_at    REAL NOT NULL,
    last_login    REAL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    username TEXT,
    action   TEXT NOT NULL,
    detail   TEXT DEFAULT '',
    ip       TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
CREATE TABLE IF NOT EXISTS zones (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL,
    polygon    TEXT NOT NULL,              -- JSON [[lat, lon], ...]
    notes      TEXT DEFAULT '',
    created_by TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS shelters (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    lat        REAL NOT NULL,
    lon        REAL NOT NULL,
    capacity   INTEGER DEFAULT 0,
    contact    TEXT DEFAULT '',
    address    TEXT DEFAULT '',
    notes      TEXT DEFAULT '',
    active     INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS resources (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    shelter_id INTEGER NOT NULL,
    item       TEXT NOT NULL,
    category   TEXT NOT NULL,
    quantity   REAL NOT NULL DEFAULT 0,
    unit       TEXT DEFAULT 'units',
    min_level  REAL NOT NULL DEFAULT 0,
    notes      TEXT DEFAULT '',
    updated_at REAL NOT NULL,
    updated_by TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_resources_shelter ON resources(shelter_id);
CREATE TABLE IF NOT EXISTS sos_requests (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    token       TEXT NOT NULL UNIQUE,      -- secret the reporter uses to follow the request
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    name        TEXT DEFAULT '',
    phone       TEXT DEFAULT '',
    lat         REAL NOT NULL,
    lon         REAL NOT NULL,
    accuracy_m  INTEGER,
    people      INTEGER NOT NULL DEFAULT 1,
    needs       TEXT NOT NULL,             -- JSON list
    vulnerable  INTEGER NOT NULL DEFAULT 0,
    message     TEXT DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'open',
    assigned_to TEXT DEFAULT '',
    notes       TEXT DEFAULT '',           -- internal, coordinators only
    public_note TEXT DEFAULT '',           -- shown to the reporter
    source      TEXT DEFAULT 'public',
    ip          TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_sos_status ON sos_requests(status, created_at);
CREATE TABLE IF NOT EXISTS emergency_alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    ended_at   REAL,
    created_by TEXT DEFAULT '',
    severity   TEXT NOT NULL,
    title      TEXT NOT NULL,
    message    TEXT NOT NULL,
    area       TEXT,                       -- JSON {lat, lon, radius_km, label} or NULL = everywhere
    channels   TEXT DEFAULT '[]',
    delivered  INTEGER NOT NULL DEFAULT 0
);
"""

# Columns added after the first release: (table, column, definition)
MIGRATIONS = [
    ("shelters", "occupancy", "INTEGER NOT NULL DEFAULT 0"),
    ("shelters", "facilities", "TEXT NOT NULL DEFAULT '[]'"),
    ("shelters", "updated_at", "REAL"),
]

HISTORY_RETENTION_DAYS = 120


def iso(ts):
    """Unix time -> ISO-8601 UTC string (None stays None)."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._write_lock = threading.Lock()
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            for table, column, definition in MIGRATIONS:
                existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                if column not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _write(self, sql: str, params=()):
        with self._write_lock, self._conn() as conn:
            cur = conn.execute(sql, params)
            return cur.lastrowid, cur.rowcount

    # ---- locations ---------------------------------------------------------
    @staticmethod
    def _location(row) -> dict | None:
        if row is None:
            return None
        loc = dict(row)
        loc["created_at"] = iso(loc["created_at"])
        loc["last_checked"] = iso(loc["last_checked"])
        return loc

    def list_locations(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM locations ORDER BY name COLLATE NOCASE").fetchall()
        return [self._location(r) for r in rows]

    def get_location(self, location_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM locations WHERE id = ?", (location_id,)).fetchone()
        return self._location(row)

    def add_location(self, name: str, lat: float, lon: float, admin1: str = "", country: str = "") -> tuple[dict, bool]:
        """Add a place; returns (location, created). Places within ~100 m count as the same."""
        with self._write_lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM locations WHERE ABS(lat - ?) < 0.001 AND ABS(lon - ?) < 0.001",
                (lat, lon),
            ).fetchone()
            if row:
                return self._location(row), False
            cur = conn.execute(
                "INSERT INTO locations (name, admin1, country, lat, lon, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (name, admin1, country, lat, lon, time.time()),
            )
            row = conn.execute("SELECT * FROM locations WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._location(row), True

    def delete_location(self, location_id: int) -> bool:
        with self._write_lock, self._conn() as conn:
            conn.execute("DELETE FROM snapshots WHERE location_id = ?", (location_id,))
            conn.execute("DELETE FROM alerts WHERE location_id = ?", (location_id,))
            cur = conn.execute("DELETE FROM locations WHERE id = ?", (location_id,))
            return cur.rowcount > 0

    def update_status(self, location_id: int, score: int, level: str) -> None:
        self._write(
            "UPDATE locations SET last_score = ?, last_level = ?, last_checked = ? WHERE id = ?",
            (score, level, time.time(), location_id),
        )

    # ---- risk history ------------------------------------------------------
    def last_snapshot_time(self, location_id: int) -> float | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(created_at) AS t FROM snapshots WHERE location_id = ?", (location_id,)
            ).fetchone()
        return row["t"] if row else None

    def add_snapshot(self, location_id, score, level, rain_24h, rain_72h, river_ratio) -> None:
        self._write(
            "INSERT INTO snapshots (location_id, created_at, score, level, rain_24h, rain_72h, river_ratio)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (location_id, time.time(), score, level, rain_24h, rain_72h, river_ratio),
        )

    def history(self, location_id: int, days: int = 30) -> list[dict]:
        since = time.time() - days * 86400
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT created_at, score, level, rain_24h, rain_72h, river_ratio FROM snapshots"
                " WHERE location_id = ? AND created_at >= ? ORDER BY created_at",
                (location_id, since),
            ).fetchall()
        return [{**dict(r), "created_at": iso(r["created_at"])} for r in rows]

    def prune(self) -> None:
        cutoff = time.time() - HISTORY_RETENTION_DAYS * 86400
        self._write("DELETE FROM snapshots WHERE created_at < ?", (cutoff,))

    # ---- alerts ------------------------------------------------------------
    def add_alert(self, location_id, kind, level, score, title, message) -> dict:
        alert_id, _ = self._write(
            "INSERT INTO alerts (location_id, created_at, kind, level, score, title, message)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (location_id, time.time(), kind, level, score, title, message),
        )
        return self.get_alert(alert_id)

    def get_alert(self, alert_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT a.*, l.name AS location_name FROM alerts a"
                " LEFT JOIN locations l ON l.id = a.location_id WHERE a.id = ?",
                (alert_id,),
            ).fetchone()
        return self._alert(row)

    @staticmethod
    def _alert(row) -> dict | None:
        if row is None:
            return None
        alert = dict(row)
        alert["created_ts"] = alert["created_at"]
        alert["created_at"] = iso(alert["created_at"])
        alert["acknowledged"] = bool(alert["acknowledged"])
        return alert

    def last_alert(self, location_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT a.*, l.name AS location_name FROM alerts a LEFT JOIN locations l ON l.id = a.location_id"
                " WHERE a.location_id = ? ORDER BY a.created_at DESC LIMIT 1",
                (location_id,),
            ).fetchone()
        return self._alert(row)

    def list_alerts(self, limit: int = 100, location_id: int | None = None) -> list[dict]:
        sql = "SELECT a.*, l.name AS location_name FROM alerts a LEFT JOIN locations l ON l.id = a.location_id"
        params: list = []
        if location_id is not None:
            sql += " WHERE a.location_id = ?"
            params.append(location_id)
        sql += " ORDER BY a.created_at DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._alert(r) for r in rows]

    def acknowledge(self, alert_id: int | None = None) -> int:
        """Acknowledge one alert, or all of them when alert_id is None."""
        if alert_id is None:
            _, count = self._write("UPDATE alerts SET acknowledged = 1 WHERE acknowledged = 0")
        else:
            _, count = self._write("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
        return count

    def unacknowledged_count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0").fetchone()[0]

    # ---- Telegram subscribers ---------------------------------------------
    def add_subscriber(self, chat_id: int, name: str = "") -> bool:
        with self._write_lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO subscribers (chat_id, name, created_at) VALUES (?, ?, ?)",
                (chat_id, name, time.time()),
            )
            return cur.rowcount > 0

    def remove_subscriber(self, chat_id: int) -> bool:
        _, count = self._write("DELETE FROM subscribers WHERE chat_id = ?", (chat_id,))
        return count > 0

    def subscribers(self) -> list[int]:
        with self._conn() as conn:
            return [r[0] for r in conn.execute("SELECT chat_id FROM subscribers").fetchall()]

    # ---- users -------------------------------------------------------------
    @staticmethod
    def _user(row) -> dict | None:
        if row is None:
            return None
        user = dict(row)
        user["active"] = bool(user["active"])
        user["created_at"] = iso(user["created_at"])
        user["last_login"] = iso(user["last_login"])
        return user

    def count_users(self, role: str | None = None, active_only: bool = False) -> int:
        sql, params = "SELECT COUNT(*) FROM users WHERE 1=1", []
        if role:
            sql += " AND role = ?"
            params.append(role)
        if active_only:
            sql += " AND active = 1"
        with self._conn() as conn:
            return conn.execute(sql, params).fetchone()[0]

    def list_users(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY username COLLATE NOCASE").fetchall()
        return [self._user(r) for r in rows]

    def get_user(self, user_id: int) -> dict | None:
        with self._conn() as conn:
            return self._user(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())

    def get_user_by_name(self, username: str) -> dict | None:
        with self._conn() as conn:
            return self._user(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())

    def add_user(self, username: str, password_hash: str, role: str) -> dict:
        user_id, _ = self._write(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, password_hash, role, time.time()),
        )
        return self.get_user(user_id)

    def update_user(self, user_id: int, **fields) -> None:
        allowed = {"password_hash", "role", "active", "last_login"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if fields.get("bump_epoch"):
            sets["session_epoch"] = None  # marker, handled below
        if not sets:
            return
        clauses, params = [], []
        for key, value in sets.items():
            if key == "session_epoch":
                clauses.append("session_epoch = session_epoch + 1")
            else:
                clauses.append(f"{key} = ?")
                params.append(value)
        params.append(user_id)
        self._write(f"UPDATE users SET {', '.join(clauses)} WHERE id = ?", params)

    def delete_user(self, user_id: int) -> bool:
        _, count = self._write("DELETE FROM users WHERE id = ?", (user_id,))
        return count > 0

    # ---- audit log ---------------------------------------------------------
    def add_audit(self, username: str | None, action: str, detail: str = "", ip: str = "") -> None:
        self._write(
            "INSERT INTO audit_log (ts, username, action, detail, ip) VALUES (?, ?, ?, ?, ?)",
            (time.time(), username, action, detail[:500], ip[:64]),
        )

    def list_audit(self, limit: int = 200, username: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM audit_log", []
        if username:
            sql += " WHERE username = ?"
            params.append(username)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [{**dict(r), "ts": iso(r["ts"])} for r in rows]

    # ---- flood zones -------------------------------------------------------
    @staticmethod
    def _zone(row) -> dict | None:
        if row is None:
            return None
        zone = dict(row)
        zone["polygon"] = json.loads(zone["polygon"])
        zone["created_at"] = iso(zone["created_at"])
        zone["updated_at"] = iso(zone["updated_at"])
        return zone

    def list_zones(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM zones ORDER BY name COLLATE NOCASE").fetchall()
        return [self._zone(r) for r in rows]

    def get_zone(self, zone_id: int) -> dict | None:
        with self._conn() as conn:
            return self._zone(conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone())

    def add_zone(self, name, kind, polygon, notes="", created_by="") -> dict:
        now = time.time()
        zone_id, _ = self._write(
            "INSERT INTO zones (name, kind, polygon, notes, created_by, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (name, kind, json.dumps(polygon), notes, created_by, now, now),
        )
        return self.get_zone(zone_id)

    def update_zone(self, zone_id, name, kind, polygon, notes) -> dict | None:
        self._write(
            "UPDATE zones SET name = ?, kind = ?, polygon = ?, notes = ?, updated_at = ? WHERE id = ?",
            (name, kind, json.dumps(polygon), notes, time.time(), zone_id),
        )
        return self.get_zone(zone_id)

    def delete_zone(self, zone_id: int) -> bool:
        _, count = self._write("DELETE FROM zones WHERE id = ?", (zone_id,))
        return count > 0

    # ---- shelters ----------------------------------------------------------
    @staticmethod
    def _shelter(row) -> dict | None:
        if row is None:
            return None
        shelter = dict(row)
        shelter["active"] = bool(shelter["active"])
        shelter["created_at"] = iso(shelter["created_at"])
        shelter["updated_at"] = iso(shelter.get("updated_at"))
        shelter["facilities"] = json.loads(shelter.get("facilities") or "[]")
        return shelter

    def list_shelters(self, active_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM shelters" + (" WHERE active = 1" if active_only else "") + " ORDER BY name COLLATE NOCASE"
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._shelter(r) for r in rows]

    def get_shelter(self, shelter_id: int) -> dict | None:
        with self._conn() as conn:
            return self._shelter(conn.execute("SELECT * FROM shelters WHERE id = ?", (shelter_id,)).fetchone())

    def add_shelter(self, data: dict) -> dict:
        shelter_id, _ = self._write(
            "INSERT INTO shelters (name, lat, lon, capacity, contact, address, notes, active, created_at,"
            " occupancy, facilities, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (data["name"], data["lat"], data["lon"], data.get("capacity", 0), data.get("contact", ""),
             data.get("address", ""), data.get("notes", ""), int(data.get("active", True)), time.time(),
             data.get("occupancy", 0), json.dumps(data.get("facilities", [])), time.time()),
        )
        return self.get_shelter(shelter_id)

    def update_shelter(self, shelter_id: int, data: dict) -> dict | None:
        self._write(
            "UPDATE shelters SET name = ?, lat = ?, lon = ?, capacity = ?, contact = ?, address = ?,"
            " notes = ?, active = ?, facilities = ?, updated_at = ? WHERE id = ?",
            (data["name"], data["lat"], data["lon"], data.get("capacity", 0), data.get("contact", ""),
             data.get("address", ""), data.get("notes", ""), int(data.get("active", True)),
             json.dumps(data.get("facilities", [])), time.time(), shelter_id),
        )
        return self.get_shelter(shelter_id)

    def delete_shelter(self, shelter_id: int) -> bool:
        with self._write_lock, self._conn() as conn:
            conn.execute("DELETE FROM resources WHERE shelter_id = ?", (shelter_id,))
            count = conn.execute("DELETE FROM shelters WHERE id = ?", (shelter_id,)).rowcount
        return count > 0

    def set_occupancy(self, shelter_id: int, occupancy: int) -> dict | None:
        self._write("UPDATE shelters SET occupancy = ?, updated_at = ? WHERE id = ?",
                    (occupancy, time.time(), shelter_id))
        return self.get_shelter(shelter_id)

    # ---- camp resources ----------------------------------------------------
    @staticmethod
    def _resource(row) -> dict | None:
        if row is None:
            return None
        res = dict(row)
        res["updated_at"] = iso(res["updated_at"])
        return res

    def list_resources(self, shelter_id: int | None = None) -> list[dict]:
        sql, params = "SELECT * FROM resources", ()
        if shelter_id is not None:
            sql, params = sql + " WHERE shelter_id = ?", (shelter_id,)
        with self._conn() as conn:
            rows = conn.execute(sql + " ORDER BY category, item COLLATE NOCASE", params).fetchall()
        return [self._resource(r) for r in rows]

    def resources_by_shelter(self) -> dict:
        grouped: dict[int, list] = {}
        for r in self.list_resources():
            grouped.setdefault(r["shelter_id"], []).append(r)
        return grouped

    def get_resource(self, resource_id: int) -> dict | None:
        with self._conn() as conn:
            return self._resource(conn.execute("SELECT * FROM resources WHERE id = ?", (resource_id,)).fetchone())

    def add_resource(self, shelter_id: int, data: dict, by: str = "") -> dict:
        resource_id, _ = self._write(
            "INSERT INTO resources (shelter_id, item, category, quantity, unit, min_level, notes, updated_at, updated_by)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (shelter_id, data["item"], data["category"], data["quantity"], data["unit"], data["min_level"],
             data.get("notes", ""), time.time(), by),
        )
        return self.get_resource(resource_id)

    def update_resource(self, resource_id: int, data: dict, by: str = "") -> dict | None:
        self._write(
            "UPDATE resources SET item = ?, category = ?, quantity = ?, unit = ?, min_level = ?, notes = ?,"
            " updated_at = ?, updated_by = ? WHERE id = ?",
            (data["item"], data["category"], data["quantity"], data["unit"], data["min_level"],
             data.get("notes", ""), time.time(), by, resource_id),
        )
        return self.get_resource(resource_id)

    def adjust_resource(self, resource_id: int, delta: float, by: str = "") -> dict | None:
        """Add or remove stock atomically (never below zero)."""
        self._write("UPDATE resources SET quantity = MAX(0, quantity + ?), updated_at = ?, updated_by = ? WHERE id = ?",
                    (delta, time.time(), by, resource_id))
        return self.get_resource(resource_id)

    def delete_resource(self, resource_id: int) -> bool:
        _, count = self._write("DELETE FROM resources WHERE id = ?", (resource_id,))
        return count > 0

    # ---- SOS requests ------------------------------------------------------
    @staticmethod
    def _sos(row) -> dict | None:
        if row is None:
            return None
        sos = dict(row)
        sos["needs"] = json.loads(sos["needs"])
        sos["vulnerable"] = bool(sos["vulnerable"])
        sos["created_ts"] = sos["created_at"]
        sos["created_at"] = iso(sos["created_at"])
        sos["updated_at"] = iso(sos["updated_at"])
        sos["reference"] = f"SOS-{sos['id']:05d}"
        return sos

    def add_sos(self, data: dict, token: str, source: str = "public", ip: str = "") -> dict:
        now = time.time()
        sos_id, _ = self._write(
            "INSERT INTO sos_requests (token, created_at, updated_at, name, phone, lat, lon, accuracy_m, people,"
            " needs, vulnerable, message, source, ip) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (token, now, now, data["name"], data["phone"], data["lat"], data["lon"], data.get("accuracy_m"),
             data["people"], json.dumps(data["needs"]), int(data["vulnerable"]), data["message"], source, ip),
        )
        return self.get_sos(sos_id)

    def get_sos(self, sos_id: int) -> dict | None:
        with self._conn() as conn:
            return self._sos(conn.execute("SELECT * FROM sos_requests WHERE id = ?", (sos_id,)).fetchone())

    def get_sos_by_token(self, token: str) -> dict | None:
        with self._conn() as conn:
            return self._sos(conn.execute("SELECT * FROM sos_requests WHERE token = ?", (token,)).fetchone())

    def list_sos(self, statuses=None, limit: int = 500) -> list[dict]:
        sql, params = "SELECT * FROM sos_requests", []
        if statuses:
            sql += " WHERE status IN (%s)" % ",".join("?" * len(statuses))
            params.extend(statuses)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as conn:
            return [self._sos(r) for r in conn.execute(sql, params).fetchall()]

    def count_sos(self, statuses=("open",)) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM sos_requests WHERE status IN (%s)" % ",".join("?" * len(statuses)),
                                tuple(statuses)).fetchone()[0]

    def update_sos(self, sos_id: int, **fields) -> dict | None:
        allowed = {"status", "assigned_to", "notes", "public_note"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if fields:
            sets = ", ".join(f"{k} = ?" for k in fields)
            self._write(f"UPDATE sos_requests SET {sets}, updated_at = ? WHERE id = ?",
                        (*fields.values(), time.time(), sos_id))
        return self.get_sos(sos_id)

    # ---- emergency alerts --------------------------------------------------
    @staticmethod
    def _emergency(row) -> dict | None:
        if row is None:
            return None
        alert = dict(row)
        alert["area"] = json.loads(alert["area"]) if alert["area"] else None
        alert["channels"] = json.loads(alert["channels"] or "[]")
        alert["active"] = alert["ended_at"] is None and alert["expires_at"] > time.time()
        for key in ("created_at", "expires_at", "ended_at"):
            alert[key] = iso(alert[key])
        return alert

    def add_emergency(self, data: dict, created_by: str = "") -> dict:
        now = time.time()
        alert_id, _ = self._write(
            "INSERT INTO emergency_alerts (created_at, expires_at, created_by, severity, title, message, area, channels)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now, now + data["expires_hours"] * 3600, created_by, data["severity"], data["title"], data["message"],
             json.dumps(data["area"]) if data.get("area") else None, json.dumps(data.get("channels", []))),
        )
        return self.get_emergency(alert_id)

    def get_emergency(self, alert_id: int) -> dict | None:
        with self._conn() as conn:
            return self._emergency(conn.execute("SELECT * FROM emergency_alerts WHERE id = ?", (alert_id,)).fetchone())

    def list_emergencies(self, active_only: bool = False, limit: int = 100) -> list[dict]:
        sql, params = "SELECT * FROM emergency_alerts", []
        if active_only:
            sql += " WHERE ended_at IS NULL AND expires_at > ?"
            params.append(time.time())
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with self._conn() as conn:
            return [self._emergency(r) for r in conn.execute(sql, params).fetchall()]

    def end_emergency(self, alert_id: int) -> dict | None:
        self._write("UPDATE emergency_alerts SET ended_at = ? WHERE id = ? AND ended_at IS NULL", (time.time(), alert_id))
        return self.get_emergency(alert_id)

    def set_emergency_delivered(self, alert_id: int, count: int) -> None:
        self._write("UPDATE emergency_alerts SET delivered = ? WHERE id = ?", (count, alert_id))

    # ---- maintenance -------------------------------------------------------
    def table_counts(self) -> dict:
        tables = ("locations", "snapshots", "alerts", "subscribers", "users", "audit_log", "zones", "shelters",
                  "resources", "sos_requests", "emergency_alerts")
        with self._conn() as conn:
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

    def backup_to(self, target_path: str) -> None:
        """Consistent copy of the live database (safe while the app is running)."""
        with self._conn() as source:
            target = sqlite3.connect(target_path)
            try:
                source.backup(target)
            finally:
                target.close()
