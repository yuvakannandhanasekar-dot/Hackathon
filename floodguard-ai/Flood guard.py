"""FloodGuard AI 2.1.0 - flood-risk monitoring with live rain, soil and river data.

Single-file version: the whole app (backend, ML model, dashboard) is in this file.

    pip install flask waitress
    python "Flood guard.py"            then open http://localhost:8077
    python "Flood guard.py" --test     runs the built-in test suite (offline)

Features: explained 0-100 flood-risk score from Open-Meteo rain/soil + GloFAS river data,
7-day outlook, what-if simulator, user accounts with roles (viewer / operator / admin),
flood zones and evacuation shelters on the map, a per-river machine-learning forecast
(gradient boosting, trained locally), Telegram / email / SMS alerts, PDF reports,
relief camps with occupancy and supply tracking, a public SOS page (/sos) with GPS camp finder,
an SOS triage queue for coordinators, area emergency alerts, English / Hindi / Tamil interface,
audit log, system health and backups.

Data (users, watchlist, alerts, zones, models, settings) is stored in the
"floodguard_data" folder next to this file.
FloodGuard AI is a decision-support tool, not an official warning service.
"""

from __future__ import annotations

import base64
import copy
import csv
import functools
import io
import json
import math
import os
import platform
import queue
import random
import re
import secrets
import shutil
import smtplib
import sqlite3
import ssl
import statistics
import sys
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_file, session
from werkzeug.security import check_password_hash, generate_password_hash

__version__ = "2.1.0"

# ============================================================================
# SETTINGS
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FLOODGUARD_DATA_DIR") or (BASE_DIR / "floodguard_data")).expanduser()
DB_PATH = DATA_DIR / "floodguard.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
SECRET_PATH = DATA_DIR / "secret.key"
MODELS_DIR = DATA_DIR / "models"

LEVEL_KEYS = ("low", "moderate", "high", "severe")

DEFAULT_SETTINGS = {
    # monitoring
    "refresh_minutes": 30,          # background re-check interval for the watchlist
    "alert_min_level": "high",      # lowest level that raises an alert
    "alert_cooldown_hours": 6,      # repeat an unchanged alert at most this often
    "use_zones": True,              # let mapped flood zones adjust the risk score
    "use_ml_forecast": True,        # show the trained river model next to GloFAS
    # relief operations
    "public_sos_enabled": True,     # the public /sos page: locate camps and send SOS without an account
    # Telegram
    "telegram_bot_token": "",
    # email (SMTP)
    "email_enabled": False,
    "smtp_host": "",
    "smtp_port": 587,
    "smtp_security": "starttls",    # starttls, ssl or none
    "smtp_user": "",
    "smtp_password": "",
    "smtp_from": "",
    "smtp_to": "",                  # comma-separated addresses
    # SMS (Twilio)
    "sms_enabled": False,
    "twilio_sid": "",
    "twilio_token": "",
    "twilio_from": "",
    "sms_to": "",                   # comma-separated numbers in +country format
    # AI briefing
    "ollama_url": "http://localhost:11434",
    "ollama_model": "qwen2.5:3b",
    "use_ai_briefing": True,
}

# Never sent to the browser; the UI only learns whether each one is set.
SECRET_KEYS = ("telegram_bot_token", "smtp_password", "twilio_token")
ENV_OVERRIDES = {
    "telegram_bot_token": "FLOODGUARD_TELEGRAM_TOKEN",
    "smtp_password": "FLOODGUARD_SMTP_PASSWORD",
    "twilio_token": "FLOODGUARD_TWILIO_TOKEN",
}

_TOKEN_RE = re.compile(r"^\d{5,15}:[A-Za-z0-9_-]{30,}$")
_EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+$")
_PHONE_RE = re.compile(r"^\+\d{7,15}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9.-]{1,253}$")


class SettingsError(ValueError):
    pass


def _int(value, low, high, message):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise SettingsError(message)
    if not low <= number <= high:
        raise SettingsError(message)
    return number


def _list(value, pattern, message, limit=20):
    items = [p.strip() for p in str(value or "").replace(";", ",").split(",") if p.strip()]
    if len(items) > limit:
        raise SettingsError(f"At most {limit} recipients.")
    for item in items:
        if not pattern.match(item):
            raise SettingsError(message.format(item=item))
    return ", ".join(items)


class Settings:
    """Thread-safe settings with validation and atomic saves."""

    def __init__(self, path: Path = SETTINGS_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data = dict(DEFAULT_SETTINGS)
        self._load()

    def _load(self) -> None:
        try:
            stored = json.loads(self.path.read_text("utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            print(f"[settings] could not read {self.path.name}, using defaults: {exc}")
            return
        if not isinstance(stored, dict):
            return
        for key, value in stored.items():
            if key not in DEFAULT_SETTINGS:
                continue
            try:
                self._data.update(self._validate({key: value}))
            except SettingsError as exc:
                print(f"[settings] ignoring invalid '{key}': {exc}")

    def get(self, key: str):
        env_name = ENV_OVERRIDES.get(key)
        if env_name:
            env = os.environ.get(env_name, "").strip()
            if env:
                return env
        with self._lock:
            return self._data.get(key, DEFAULT_SETTINGS.get(key))

    def public(self) -> dict:
        """Settings safe to send to the browser (secrets are never included)."""
        with self._lock:
            data = {k: v for k, v in self._data.items() if k not in SECRET_KEYS}
        for key in SECRET_KEYS:
            data[f"{key}_set"] = bool(self.get(key))
            data[f"{key}_from_env"] = bool(os.environ.get(ENV_OVERRIDES[key], "").strip())
        # kept for older front-ends
        data["telegram_configured"] = data["telegram_bot_token_set"]
        data["telegram_from_env"] = data["telegram_bot_token_from_env"]
        return data

    def safe_export(self) -> dict:
        """Settings for backups: secrets removed."""
        with self._lock:
            return {k: ("" if k in SECRET_KEYS else v) for k, v in self._data.items()}

    @staticmethod
    def _validate(changes: dict) -> dict:
        clean = {}
        for key, value in changes.items():
            if key == "refresh_minutes":
                value = _int(value, 5, 1440, "Refresh interval must be between 5 and 1440 minutes.")
            elif key == "alert_cooldown_hours":
                value = _int(value, 1, 72, "Alert cooldown must be between 1 and 72 hours.")
            elif key == "alert_min_level":
                if value not in LEVEL_KEYS[1:]:
                    raise SettingsError("Alert level must be moderate, high or severe.")
            elif key == "telegram_bot_token":
                value = str(value or "").strip()
                if value and not _TOKEN_RE.match(value):
                    raise SettingsError("That does not look like a Telegram bot token (123456:ABC...).")
            elif key == "smtp_host":
                value = str(value or "").strip()
                if value and not _HOST_RE.match(value):
                    raise SettingsError("Enter a valid SMTP server name, e.g. smtp.gmail.com.")
            elif key == "smtp_port":
                value = _int(value, 1, 65535, "SMTP port must be between 1 and 65535.")
            elif key == "smtp_security":
                if value not in ("starttls", "ssl", "none"):
                    raise SettingsError("SMTP security must be STARTTLS, SSL or none.")
            elif key in ("smtp_user", "smtp_password", "twilio_token"):
                value = str(value or "").strip()[:200]
            elif key == "smtp_from":
                value = str(value or "").strip()
                if value and not _EMAIL_RE.match(value):
                    raise SettingsError("The sender must be an email address.")
            elif key == "smtp_to":
                value = _list(value, _EMAIL_RE, "'{item}' is not a valid email address.")
            elif key == "twilio_sid":
                value = str(value or "").strip()
                if value and not re.match(r"^AC[0-9a-fA-F]{32}$", value):
                    raise SettingsError("A Twilio Account SID starts with AC followed by 32 characters.")
            elif key == "twilio_from":
                value = str(value or "").strip().replace(" ", "")
                if value and not _PHONE_RE.match(value):
                    raise SettingsError("The SMS sender must be a phone number like +14155550100.")
            elif key == "sms_to":
                value = _list(str(value or "").replace(" ", ""), _PHONE_RE,
                              "'{item}' is not a phone number in +country format.")
            elif key == "ollama_url":
                value = str(value or "").strip().rstrip("/")
                if not value.startswith(("http://", "https://")):
                    raise SettingsError("Ollama URL must start with http:// or https://.")
            elif key == "ollama_model":
                value = str(value or "").strip()
                if not value or len(value) > 100:
                    raise SettingsError("Enter an Ollama model name, e.g. qwen2.5:3b.")
            elif key in ("use_ai_briefing", "email_enabled", "sms_enabled", "use_zones", "use_ml_forecast",
                         "public_sos_enabled"):
                value = bool(value)
            else:
                continue
            clean[key] = value
        return clean

    def update(self, changes: dict) -> dict:
        changes = dict(changes or {})
        for key in SECRET_KEYS:
            # An empty secret field in the form means "keep the current value".
            if changes.get(key, None) in ("", None):
                changes.pop(key, None)
            if changes.pop(f"clear_{key}", False):
                changes[key] = ""
        if changes.pop("clear_telegram_token", False):  # older front-ends
            changes["telegram_bot_token"] = ""
        clean = self._validate(changes)
        with self._lock:
            new_data = {**self._data, **clean}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(new_data, indent=2), "utf-8")
            os.replace(tmp, self.path)
            self._data = new_data
        return self.public()


# ============================================================================
# STORAGE (SQLite)
# ============================================================================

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


# ============================================================================
# LIVE DATA (Open-Meteo forecast, flood, archive, geocoding, elevation APIs)
# ============================================================================

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "FloodGuardAI/1.0"

CLIMATOLOGY_YEARS = 10


class DataSourceError(RuntimeError):
    pass


# ---- HTTP + cache -----------------------------------------------------------
class TTLCache:
    def __init__(self):
        self._items: dict = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._items.get(key)
            if item and item[0] > time.time():
                return item[1]
            self._items.pop(key, None)
            return None

    def put(self, key, value, ttl: float):
        with self._lock:
            self._items[key] = (time.time() + ttl, value)
            if len(self._items) > 500:  # drop expired entries now and then
                now = time.time()
                for k in [k for k, (exp, _) in self._items.items() if exp <= now]:
                    del self._items[k]


_cache = TTLCache()


def get_json(url: str, params: dict, timeout: float = 20, retries: int = 2) -> dict:
    full_url = f"{url}?{urlencode(params)}"
    last_error = None
    for attempt in range(retries + 1):
        try:
            request = Request(full_url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                reason = json.loads(exc.read().decode("utf-8")).get("reason")
            except (ValueError, OSError, AttributeError):
                reason = None
            if 400 <= exc.code < 500 and exc.code != 429:
                raise DataSourceError(reason or f"HTTP {exc.code} from {url}") from exc
            last_error = exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise DataSourceError(f"Could not reach {url.split('/')[2]}: {last_error}")


def cached(key, ttl: float, fetch):
    value = _cache.get(key)
    if value is None:
        value = fetch()
        _cache.put(key, value, ttl)
    return value


def _key(lat: float, lon: float) -> tuple:
    return round(lat, 3), round(lon, 3)


# ---- Geocoding + elevation ---------------------------------------------------
def geocode(query: str, count: int = 8) -> list[dict]:
    query = (query or "").strip()
    if len(query) < 2:
        return []

    def fetch():
        data = get_json(GEOCODE_URL, {"name": query, "count": count, "language": "en", "format": "json"})
        results = []
        for r in data.get("results") or []:
            results.append({
                "name": r.get("name", ""),
                "admin1": r.get("admin1", "") or "",
                "country": r.get("country", "") or "",
                "country_code": r.get("country_code", "") or "",
                "lat": r.get("latitude"),
                "lon": r.get("longitude"),
                "elevation": r.get("elevation"),
                "population": r.get("population"),
                "feature": r.get("feature_code", ""),
            })
        return results

    return cached(("geo", query.lower(), count), 3600, fetch)


def elevation(lat: float, lon: float) -> float | None:
    def fetch():
        data = get_json(ELEVATION_URL, {"latitude": lat, "longitude": lon})
        values = data.get("elevation") or []
        value = values[0] if values else None
        return value if isinstance(value, (int, float)) and not math.isnan(value) else None

    try:
        return cached(("elev",) + _key(lat, lon), 30 * 86400, fetch)
    except DataSourceError:
        return None


# ---- Weather ------------------------------------------------------------------
def weather(lat: float, lon: float) -> dict:
    def fetch():
        data = get_json(FORECAST_URL, {
            "latitude": lat,
            "longitude": lon,
            "hourly": "precipitation,precipitation_probability,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm",
            "daily": "precipitation_sum,precipitation_probability_max,weather_code,"
                     "temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "past_days": 7,
            "forecast_days": 7,
            "timezone": "auto",
        })
        offset = int(data.get("utc_offset_seconds") or 0)
        local_now = datetime.now(timezone.utc) + timedelta(seconds=offset)
        hourly = data.get("hourly") or {}
        times = hourly.get("time") or []
        now_key = local_now.strftime("%Y-%m-%dT%H:00")
        now_index = next((i for i, t in enumerate(times) if t >= now_key), max(len(times) - 1, 0))
        return {
            "timezone": data.get("timezone", "UTC"),
            "timezone_abbr": data.get("timezone_abbreviation", ""),
            "utc_offset_seconds": offset,
            "today": local_now.strftime("%Y-%m-%d"),
            "now_index": now_index,
            "current": data.get("current") or {},
            "hourly": hourly,
            "daily": data.get("daily") or {},
            "model_elevation": data.get("elevation"),
        }

    return cached(("wx",) + _key(lat, lon), 15 * 60, fetch)


# ---- Rivers -------------------------------------------------------------------
def river_forecast(lat: float, lon: float) -> dict | None:
    def fetch():
        data = get_json(FLOOD_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "river_discharge,river_discharge_mean,river_discharge_median,"
                     "river_discharge_max,river_discharge_min,river_discharge_p25,river_discharge_p75",
            "past_days": 7,
            "forecast_days": 16,
        })
        return data.get("daily") or None

    try:
        return cached(("river",) + _key(lat, lon), 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] river forecast unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def river_series(lat: float, lon: float) -> dict | None:
    """Raw daily river discharge for the last 10 years: {"dates": [...], "q": [...]}."""
    def fetch():
        end = date.today() - timedelta(days=1)
        start = date(end.year - CLIMATOLOGY_YEARS, end.month, 1)
        data = get_json(FLOOD_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "river_discharge",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }, timeout=40)
        daily = data.get("daily") or {}
        dates = daily.get("time") or []
        values = daily.get("river_discharge") or []
        if sum(isinstance(v, (int, float)) for v in values) < 365:
            return None
        return {"dates": dates, "q": [v if isinstance(v, (int, float)) else None for v in values]}

    try:
        return cached(("rseries",) + _key(lat, lon), 24 * 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] river history unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def river_climatology(lat: float, lon: float) -> dict | None:
    """Percentiles and yearly peaks of the last 10 years of river discharge."""
    def compute():
        series = river_series(lat, lon)
        if not series:
            return None
        pairs = [(t, v) for t, v in zip(series["dates"], series["q"]) if v is not None]
        values = [v for _, v in pairs]
        by_year: dict[str, list[float]] = {}
        for t, v in pairs:
            by_year.setdefault(t[:4], []).append(v)
        annual_max = [max(vs) for vs in by_year.values() if len(vs) >= 300]
        return {
            "p50": percentile(values, 50),
            "p90": percentile(values, 90),
            "p99": percentile(values, 99),
            "max": max(values),
            "mean": statistics.fmean(values),
            "annual_max": annual_max,
            "years": len(annual_max),
            "start": pairs[0][0],
            "end": pairs[-1][0],
        }

    return cached(("clim",) + _key(lat, lon), 24 * 3600, compute)


def rain_history(lat: float, lon: float, years: int = CLIMATOLOGY_YEARS) -> dict | None:
    """Daily rainfall (ERA5 reanalysis) for the last `years` years: {"dates": [...], "rain": [...]}.
    The archive runs about 5 days behind real time; recent days come from the forecast API."""
    def fetch():
        end = date.today() - timedelta(days=2)
        start = date(end.year - years, end.month, 1)
        data = get_json(ARCHIVE_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "timezone": "auto",
        }, timeout=60)
        daily = data.get("daily") or {}
        values = daily.get("precipitation_sum") or []
        return {"dates": daily.get("time") or [],
                "rain": [v if isinstance(v, (int, float)) else None for v in values]}

    try:
        return cached(("rainhist",) + _key(lat, lon) + (years,), 24 * 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] rain history unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def ping(name: str) -> dict:
    """Health check for one upstream API: {ok, ms, error}."""
    urls = {
        "forecast": (FORECAST_URL, {"latitude": 0, "longitude": 0, "daily": "precipitation_sum", "forecast_days": 1}),
        "flood": (FLOOD_URL, {"latitude": 25.6, "longitude": 85.2, "daily": "river_discharge", "forecast_days": 1}),
        "geocoding": (GEOCODE_URL, {"name": "Delhi", "count": 1}),
        "archive": (ARCHIVE_URL, {"latitude": 0, "longitude": 0, "daily": "precipitation_sum",
                                  "start_date": (date.today() - timedelta(days=30)).isoformat(),
                                  "end_date": (date.today() - timedelta(days=29)).isoformat()}),
    }
    url, params = urls[name]
    started = time.perf_counter()
    try:
        get_json(url, params, timeout=10, retries=0)
        return {"ok": True, "ms": round((time.perf_counter() - started) * 1000), "error": None}
    except DataSourceError as exc:
        return {"ok": False, "ms": round((time.perf_counter() - started) * 1000), "error": str(exc)}


def cache_stats() -> dict:
    with _cache._lock:
        now = time.time()
        live = sum(1 for exp, _ in _cache._items.values() if exp > now)
        return {"entries": live, "total": len(_cache._items)}


SNAP_OFFSET = 0.05  # degrees (~5 km): one GloFAS grid cell


def nearest_major_river(lat: float, lon: float) -> tuple[float, float]:
    """River snapping: the GloFAS grid is ~5 km, so a town's own cell often holds only a
    small stream while the main river runs through the next cell. Check the 3x3 block
    of cells around the point and return the one with the largest average flow."""
    def fetch():
        points = [(round(lat + dy, 4), round(lon + dx, 4))
                  for dy in (-SNAP_OFFSET, 0, SNAP_OFFSET) for dx in (-SNAP_OFFSET, 0, SNAP_OFFSET)]
        end = date.today() - timedelta(days=1)
        data = get_json(FLOOD_URL, {
            "latitude": ",".join(str(p[0]) for p in points),
            "longitude": ",".join(str(p[1]) for p in points),
            "daily": "river_discharge",
            "start_date": (end - timedelta(days=365)).isoformat(),
            "end_date": end.isoformat(),
        }, timeout=40)
        results = data if isinstance(data, list) else [data]
        best, best_mean = (lat, lon), -1.0
        for point, result in zip(points, results):
            values = [v for v in ((result.get("daily") or {}).get("river_discharge") or [])
                      if isinstance(v, (int, float))]
            mean = statistics.fmean(values) if values else -1.0
            if mean > best_mean:
                best, best_mean = point, mean
        return best

    try:
        return cached(("snap",) + _key(lat, lon), 30 * 86400, fetch)
    except DataSourceError as exc:
        print(f"[data] river snapping failed at {lat:.3f},{lon:.3f}: {exc}")
        return lat, lon


def fetch_bundle(lat: float, lon: float) -> dict:
    """Fetch everything for one place in parallel. Only the weather is mandatory."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        wx = pool.submit(weather, lat, lon)
        elev = pool.submit(elevation, lat, lon)
        river_lat, river_lon = nearest_major_river(lat, lon)
        river = pool.submit(river_forecast, river_lat, river_lon)
        clim = pool.submit(river_climatology, river_lat, river_lon)
        bundle = {
            "lat": lat,
            "lon": lon,
            "river_point": {"lat": river_lat, "lon": river_lon},
            "weather": wx.result(),
            "river": river.result(),
            "climatology": clim.result(),
            "elevation": elev.result(),
        }
    if bundle["elevation"] is None:
        bundle["elevation"] = bundle["weather"].get("model_elevation")
    return bundle


# ============================================================================
# RISK ENGINE
# ============================================================================

LEVELS = [
    # key, minimum score, label, colour (status palette)
    ("low", 0, "Low", "#0aac23"),
    ("moderate", 25, "Moderate", "#fbb315"),
    ("high", 50, "High", "#f18a59"),
    ("severe", 75, "Severe", "#dc3c3d"),
]
LEVEL_RANK = {key: i for i, (key, *_rest) in enumerate(LEVELS)}

WEIGHTS = {
    "rain_intensity": 0.24,
    "rain_accum": 0.16,
    "antecedent": 0.10,
    "soil": 0.14,
    "river": 0.26,
    "terrain": 0.10,
}
FACTOR_LABELS = {
    "rain_intensity": "Peak daily rainfall",
    "rain_accum": "72-hour rainfall",
    "antecedent": "Rain in past 7 days",
    "soil": "Soil saturation",
    "river": "River level",
    "terrain": "Low-lying terrain",
    "compound": "Rain on saturated ground",
}

RAIN_DAY_POINTS = [(0, 0), (15, 0.1), (35, 0.3), (64.5, 0.55), (115.6, 0.8), (204.5, 1.0)]
RAIN_72H_POINTS = [(0, 0), (30, 0.15), (75, 0.4), (150, 0.7), (250, 1.0)]
ANTECEDENT_POINTS = [(0, 0), (25, 0.2), (75, 0.5), (150, 0.8), (250, 1.0)]
SOIL_POINTS = [(0.10, 0), (0.25, 0.3), (0.35, 0.6), (0.45, 1.0)]
TERRAIN_POINTS = [(0, 1.0), (5, 0.8), (20, 0.5), (100, 0.2), (500, 0)]
RIVER_RATIO_POINTS = [(0.5, 0), (1.0, 0.45), (1.5, 0.7), (2.5, 0.9), (4.0, 1.0)]
RETURN_PERIOD_POINTS = [(1, 0), (1.5, 0.3), (2, 0.5), (5, 0.75), (10, 0.9), (25, 1.0)]
MIN_RIVER_DISCHARGE = 1.0  # m3/s; below this the grid cell has no real river

ACTIONS = {
    "low": [
        "No flood action needed. Keep an eye on the forecast during the monsoon.",
        "Check that drains and gutters around your home are clear.",
        "Save local emergency numbers (India: 112, NDMA helpline 1078).",
    ],
    "moderate": [
        "Stay alert and check FloodGuard again in a few hours.",
        "Clear drains, and move valuables and documents off the floor.",
        "Charge phones and power banks, and keep a torch ready.",
        "Avoid parking vehicles in low-lying spots or underpasses.",
    ],
    "high": [
        "Prepare an emergency kit: water, food, medicines, documents in a waterproof bag.",
        "Move vehicles, livestock and valuables to higher ground now.",
        "Know your evacuation route and the nearest relief shelter.",
        "Never walk or drive through flowing water. 15 cm can knock you over, 60 cm can float a car.",
        "Follow official advisories from the district administration and IMD.",
    ],
    "severe": [
        "Follow evacuation orders immediately. Do not wait for water to rise.",
        "Switch off electricity and gas at the mains if water may enter your home.",
        "Move to the highest floor if you cannot leave, and signal for help.",
        "Stay away from rivers, streams, drains and flooded roads.",
        "Call 112 in an emergency. Check on elderly neighbours if it is safe.",
    ],
}


def level_for(score: float) -> tuple[str, str, str]:
    key, label, colour = LEVELS[0][0], LEVELS[0][2], LEVELS[0][3]
    for k, minimum, lbl, col in LEVELS:
        if score >= minimum:
            key, label, colour = k, lbl, col
    return key, label, colour


def ramp(x, points):
    """Piecewise-linear interpolation through (x, y) points; clamps at both ends."""
    if x is None:
        return None
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def _num(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not math.isnan(value) else 0.0


def gumbel_return_period(x: float, annual_maxima: list[float]) -> float | None:
    """Return period (years) of a flow x using a Gumbel (EV1) fit to yearly peaks."""
    if not annual_maxima or len(annual_maxima) < 5 or x is None:
        return None
    mu = statistics.fmean(annual_maxima)
    sd = statistics.stdev(annual_maxima)
    if sd <= 0:
        return None
    beta = sd * math.sqrt(6) / math.pi
    u = mu - 0.5772 * beta
    cdf = math.exp(-math.exp(-(x - u) / beta))
    if cdf >= 0.999:
        return 1000.0
    return max(1.0, 1.0 / (1.0 - cdf))


def combine(subs: dict) -> tuple[int, float, dict]:
    """Weighted blend + compound term + extreme-driver floor. Returns (score, compound, shares)."""
    available = {k: v for k, v in subs.items() if v is not None}
    total_weight = sum(WEIGHTS[k] for k in available) or 1.0
    shares = {k: WEIGHTS[k] * v / total_weight for k, v in available.items()}
    base = sum(shares.values())
    wetness = max(available.get("soil", 0.0), available.get("antecedent", 0.0))
    compound = 0.25 * wetness * available.get("rain_intensity", 0.0)
    floor = max(0.85 * available.get("river", 0.0), 0.8 * available.get("rain_intensity", 0.0))
    score = min(1.0, max(base + compound, floor))
    return int(round(score * 100)), compound, shares


# ---- data extraction -----------------------------------------------------------
def _today_index(dates: list[str], today: str) -> int:
    for i, d in enumerate(dates):
        if d >= today:
            return i
    return len(dates)


def _soil_now(hourly: dict, idx: int) -> float | None:
    values = []
    for key in ("soil_moisture_3_to_9cm", "soil_moisture_9_to_27cm"):
        series = hourly.get(key) or []
        # use the most recent valid value at or before now
        for j in range(min(idx, len(series) - 1), -1, -1):
            if isinstance(series[j], (int, float)):
                values.append(series[j])
                break
    return statistics.fmean(values) if values else None


def _river_view(river: dict | None, clim: dict | None, today: str, boost: float) -> dict | None:
    if not river:
        return None
    dates = river.get("time") or []
    flows = river.get("river_discharge") or []
    by_date = {d: v for d, v in zip(dates, flows) if isinstance(v, (int, float))}
    future = [(d, by_date[d] * boost) for d in dates if d >= today and d in by_date][:7]
    if not future:
        return None
    peak_date, peak = max(future, key=lambda item: item[1])
    current = by_date.get(today, future[0][1] / boost)
    reference = max(clim["max"] if clim else 0.0, peak, current)
    if reference < MIN_RIVER_DISCHARGE:
        return {"significant": False, "peak": peak, "current": current}
    view = {
        "significant": True,
        "current": current,
        "peak": peak,
        "peak_date": peak_date,
        "daily": by_date,
        "p50": clim["p50"] if clim else None,
        "p90": clim["p90"] if clim else None,
        "p99": clim["p99"] if clim else None,
        "record": clim["max"] if clim else None,
        "years": clim["years"] if clim else 0,
        "return_period": gumbel_return_period(peak, clim["annual_max"]) if clim else None,
    }
    view["ratio"] = peak / view["p90"] if view["p90"] else None
    return view


def _river_sub(flow: float, view: dict | None, clim: dict | None) -> float | None:
    if not view or not view.get("significant") or flow is None:
        return None
    if clim and clim.get("p90"):
        by_ratio = ramp(flow / clim["p90"], RIVER_RATIO_POINTS)
        period = gumbel_return_period(flow, clim["annual_max"])
        by_period = ramp(period, RETURN_PERIOD_POINTS) if period else 0.0
        return max(by_ratio, by_period)
    # No history: judge the rise against today's flow instead.
    base = view["current"] or 0.0
    if base <= 0:
        return 0.0
    return ramp(flow / base, [(1, 0), (2, 0.4), (4, 0.8), (6, 1.0)])


# ---- main entry -----------------------------------------------------------------
def analyze(bundle: dict, extra_rain_mm: float = 0.0) -> dict:
    """Turn a data bundle into a full, explained risk assessment."""
    wx = bundle["weather"]
    clim = bundle.get("climatology")
    elevation = bundle.get("elevation")
    today = wx["today"]
    extra = max(0.0, float(extra_rain_mm or 0.0))

    daily = wx["daily"]
    d_dates = daily.get("time") or []
    d_rain = [_num(v) for v in daily.get("precipitation_sum") or []]
    d_prob = daily.get("precipitation_probability_max") or []
    ti = _today_index(d_dates, today)
    if extra and ti < len(d_rain):
        d_rain = list(d_rain)
        d_rain[ti] += extra

    hourly = wx["hourly"]
    h_rain = [_num(v) for v in hourly.get("precipitation") or []]
    h_prob = hourly.get("precipitation_probability") or []
    now = wx["now_index"]
    rain_24h = sum(h_rain[now:now + 24]) + extra
    rain_72h = sum(h_rain[now:now + 72]) + extra
    past_7d = sum(d_rain[max(0, ti - 7):ti])
    max_prob_72h = max([p for p in h_prob[now:now + 72] if isinstance(p, (int, float))], default=None)

    forecast_days = list(range(ti, len(d_dates)))
    if forecast_days:
        peak_i = max(forecast_days, key=lambda i: d_rain[i])
        max_daily, max_daily_date = d_rain[peak_i], d_dates[peak_i]
    else:
        max_daily, max_daily_date = 0.0, None

    soil = _soil_now(hourly, now)
    boost = 1.0 + extra / 150.0  # rough what-if: extra rain raises river flow
    river = _river_view(bundle.get("river"), clim, today, boost)
    river_ok = bool(river and river.get("significant"))

    subs = {
        "rain_intensity": ramp(max_daily, RAIN_DAY_POINTS),
        "rain_accum": ramp(rain_72h, RAIN_72H_POINTS),
        "antecedent": ramp(past_7d, ANTECEDENT_POINTS),
        "soil": ramp(soil, SOIL_POINTS),
        "river": _river_sub(river["peak"], river, clim) if river_ok else None,
        "terrain": ramp(elevation, TERRAIN_POINTS),
    }
    score, compound, shares = combine(subs)
    level, label, colour = level_for(score)

    # ---- explanation of each driver ----
    details = {
        "rain_intensity": (f"{max_daily:.0f} mm", _rain_day_text(max_daily, max_daily_date)),
        "rain_accum": (f"{rain_72h:.0f} mm", "Rain expected over the next 3 days."),
        "antecedent": (f"{past_7d:.0f} mm", "Recent rain leaves the catchment wet and rivers high."),
        "soil": (f"{soil * 100:.0f}%" if soil is not None else "n/a",
                 "Volumetric water in the top 27 cm of soil. Above about 40% the ground is saturated."),
        "river": _river_text(river),
        "terrain": (f"{elevation:.0f} m" if elevation is not None else "n/a",
                    "Height above sea level. Low-lying land and coasts flood first."),
    }
    factors = []
    for key, weight in WEIGHTS.items():
        value_text, detail = details[key]
        sub = subs[key]
        factors.append({
            "key": key,
            "label": FACTOR_LABELS[key],
            "value_text": value_text,
            "detail": detail,
            "sub": None if sub is None else round(sub, 3),
            "weight": weight,
            "contribution": round(shares.get(key, 0.0) * 100, 1),
            "available": sub is not None,
        })
    if compound > 0.005:
        factors.append({
            "key": "compound", "label": FACTOR_LABELS["compound"], "value_text": "amplifier",
            "detail": "Heavy rain on already-wet ground runs off instead of soaking in.",
            "sub": round(min(1.0, compound / 0.25), 3), "weight": 0.25,
            "contribution": round(compound * 100, 1), "available": True,
        })

    timeline = _timeline(d_dates, d_rain, d_prob, daily, ti, soil, elevation, river, clim)
    metrics = {
        "rain_24h": round(rain_24h, 1),
        "rain_72h": round(rain_72h, 1),
        "rain_past_7d": round(past_7d, 1),
        "max_daily": round(max_daily, 1),
        "max_daily_date": max_daily_date,
        "max_prob_72h": max_prob_72h,
        "soil_moisture": None if soil is None else round(soil, 3),
        "elevation": elevation,
        "river_significant": river_ok,
        "river_current": round(river["current"], 2) if river_ok else None,
        "river_peak": round(river["peak"], 2) if river_ok else None,
        "river_peak_date": river.get("peak_date") if river_ok else None,
        "river_p90": round(river["p90"], 2) if river_ok and river.get("p90") else None,
        "return_period": round(river["return_period"], 1) if river_ok and river.get("return_period") else None,
        "river_ratio": round(river["ratio"], 2) if river_ok and river.get("ratio") else None,
    }

    peak_day = max(timeline, key=lambda d: d["score"]) if timeline else None
    return {
        "score": score,
        "level": level,
        "level_label": label,
        "color": colour,
        "confidence": _confidence(subs, rain_72h, max_prob_72h),
        "headline": _headline(level, label, factors, metrics, river),
        "factors": factors,
        "metrics": metrics,
        "timeline": timeline,
        "peak_day": peak_day,
        "actions": ACTIONS[level],
        "current": wx.get("current", {}),
        "river_point": bundle.get("river_point"),
        "series": _series(wx, bundle.get("river"), clim, ti, extra),
        "timezone": wx.get("timezone"),
        "timezone_abbr": wx.get("timezone_abbr"),
        "simulated_extra_mm": extra,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _rain_day_text(mm: float, day: str | None) -> str:
    when = f" on {_pretty_date(day)}" if day else ""
    if mm >= 204.5:
        return f"Extremely heavy rain{when} (IMD: 204.5 mm or more)."
    if mm >= 115.6:
        return f"Very heavy rain{when} (IMD: 115.6 to 204.4 mm)."
    if mm >= 64.5:
        return f"Heavy rain{when} (IMD: 64.5 to 115.5 mm)."
    if mm >= 15.6:
        return f"Moderate rain{when}."
    return "No heavy rain in the 7-day forecast."


def _river_text(river: dict | None) -> tuple[str, str]:
    if not river:
        return "n/a", "No river forecast is available for this location."
    if not river.get("significant"):
        return "no river", "No major river in this 5 km grid cell, so river flooding is unlikely here."
    value = f"{river['peak']:.0f} m³/s"
    if river.get("return_period"):
        rp = river["return_period"]
        rp_text = "over 100-year" if rp >= 100 else f"about {rp:.0f}-year" if rp >= 2 else "below a 2-year"
        return value, (f"Forecast peak on {_pretty_date(river['peak_date'])}: {rp_text} flood level, "
                       f"based on {river['years']} years of river history.")
    if river.get("p90"):
        return value, f"Forecast peak is {river['ratio']:.1f}× the usual high-water level."
    return value, "Compared with today's flow (no long-term history available)."


def _pretty_date(day: str | None) -> str:
    if not day:
        return ""
    try:
        return datetime.strptime(day, "%Y-%m-%d").strftime("%a %d %b")
    except ValueError:
        return day


def _confidence(subs: dict, rain_72h: float, max_prob) -> str:
    points = 0
    points += subs.get("river") is not None
    points += subs.get("soil") is not None
    if rain_72h >= 20:
        points += (max_prob or 0) >= 60
    else:
        points += 1
    return {3: "High", 2: "Medium"}.get(points, "Low")


def _headline(level: str, label: str, factors: list, metrics: dict, river) -> str:
    drivers = sorted((f for f in factors if f["available"]), key=lambda f: f["contribution"], reverse=True)
    top = drivers[0]["key"] if drivers else None
    if level == "low":
        if metrics["rain_72h"] < 5:
            return "Low flood risk: dry conditions expected over the next 3 days."
        return f"Low flood risk: {metrics['rain_72h']:.0f} mm of rain expected over 3 days, which the ground can absorb."
    reason = {
        "rain_intensity": f"up to {metrics['max_daily']:.0f} mm of rain in a day",
        "rain_accum": f"{metrics['rain_72h']:.0f} mm of rain over the next 72 hours",
        "antecedent": f"{metrics['rain_past_7d']:.0f} mm of rain in the past week",
        "soil": "saturated ground",
        "river": "a rising river"
                 + (f" (about {metrics['return_period']:.0f}-year flood level)" if metrics.get("return_period")
                    and metrics["return_period"] >= 2 else ""),
        "terrain": "low-lying terrain",
        "compound": "heavy rain on saturated ground",
    }.get(top, "current conditions")
    return f"{label} flood risk, driven by {reason}."


def _timeline(dates, rain, probs, daily, ti, soil, elevation, river, clim) -> list[dict]:
    codes = daily.get("weather_code") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    river_daily = river.get("daily", {}) if river and river.get("significant") else {}
    days = []
    for i in range(ti, len(dates)):
        day_rain = rain[i]
        window = sum(rain[max(0, i - 1):i + 2])
        before = sum(rain[max(0, i - 7):i])
        flow = river_daily.get(dates[i])
        subs = {
            "rain_intensity": ramp(day_rain, RAIN_DAY_POINTS),
            "rain_accum": ramp(window, RAIN_72H_POINTS),
            "antecedent": ramp(before, ANTECEDENT_POINTS),
            "soil": ramp(soil, SOIL_POINTS),
            "river": _river_sub(flow, river, clim) if flow is not None else None,
            "terrain": ramp(elevation, TERRAIN_POINTS),
        }
        score, _, _ = combine(subs)
        key, label, colour = level_for(score)
        days.append({
            "date": dates[i],
            "score": score,
            "level": key,
            "level_label": label,
            "color": colour,
            "rain": round(day_rain, 1),
            "prob": probs[i] if i < len(probs) else None,
            "code": codes[i] if i < len(codes) else None,
            "tmax": tmax[i] if i < len(tmax) else None,
            "tmin": tmin[i] if i < len(tmin) else None,
            "discharge": round(flow, 1) if flow is not None else None,
        })
    return days


def _series(wx, river, clim, ti, extra) -> dict:
    daily = wx["daily"]
    rain = [_num(v) for v in daily.get("precipitation_sum") or []]
    if extra and ti < len(rain):
        rain[ti] += extra
    hourly = wx["hourly"]
    now = wx["now_index"]
    out = {
        "daily": {
            "dates": daily.get("time") or [],
            "rain": [round(v, 1) for v in rain],
            "prob": daily.get("precipitation_probability_max") or [],
            "today_index": ti,
        },
        "hourly": {
            "times": (hourly.get("time") or [])[now:now + 72],
            "rain": [round(_num(v), 2) for v in (hourly.get("precipitation") or [])[now:now + 72]],
            "prob": (hourly.get("precipitation_probability") or [])[now:now + 72],
        },
        "river": None,
    }
    if river and river.get("time"):
        out["river"] = {
            "dates": river["time"],
            "discharge": river.get("river_discharge") or [],
            "p25": river.get("river_discharge_p25") or [],
            "p75": river.get("river_discharge_p75") or [],
            "max": river.get("river_discharge_max") or [],
            "clim_p50": clim["p50"] if clim else None,
            "clim_p90": clim["p90"] if clim else None,
            "clim_p99": clim["p99"] if clim else None,
            "today": wx["today"],
        }
    return out


# ---- translations of the safety advice (Hindi, Tamil) ------------------------------------
ACTIONS_I18N = {
    "hi": {
        "low": [
            "बाढ़ से जुड़ी कोई कार्रवाई ज़रूरी नहीं। मानसून के दौरान पूर्वानुमान पर नज़र रखें।",
            "जाँच लें कि आपके घर के आसपास की नालियाँ और परनाले साफ़ हैं।",
            "स्थानीय आपातकालीन नंबर सेव करें (भारत: 112, NDMA हेल्पलाइन 1078)।",
        ],
        "moderate": [
            "सतर्क रहें और कुछ घंटों में FloodGuard फिर से देखें।",
            "नालियाँ साफ़ करें, और कीमती सामान व दस्तावेज़ फ़र्श से ऊपर रखें।",
            "फ़ोन और पावर बैंक चार्ज रखें, और टॉर्च तैयार रखें।",
            "वाहन निचले इलाकों या अंडरपास में खड़े न करें।",
        ],
        "high": [
            "आपातकालीन किट तैयार करें: पानी, भोजन, दवाइयाँ, और वॉटरप्रूफ़ थैले में दस्तावेज़।",
            "वाहन, पशु और कीमती सामान अभी ऊँची जगह पर ले जाएँ।",
            "अपना निकासी मार्ग और सबसे नज़दीकी राहत शिविर जान लें।",
            "बहते पानी में कभी न चलें और न ही गाड़ी चलाएँ। 15 सेमी पानी आपको गिरा सकता है, 60 सेमी पानी कार को बहा सकता है।",
            "ज़िला प्रशासन और IMD की आधिकारिक सलाह का पालन करें।",
        ],
        "severe": [
            "निकासी के आदेश का तुरंत पालन करें। पानी बढ़ने का इंतज़ार न करें।",
            "अगर घर में पानी आ सकता है तो बिजली और गैस का मुख्य स्विच बंद कर दें।",
            "अगर निकल नहीं सकते तो सबसे ऊँची मंज़िल पर जाएँ और मदद के लिए संकेत दें।",
            "नदियों, नालों और जलमग्न सड़कों से दूर रहें।",
            "आपात स्थिति में 112 पर कॉल करें। सुरक्षित हो तो बुज़ुर्ग पड़ोसियों की ख़बर लें।",
        ],
    },
    "ta": {
        "low": [
            "வெள்ளத்திற்கான நடவடிக்கை எதுவும் தேவையில்லை. பருவமழைக் காலத்தில் முன்னறிவிப்பைக் கவனித்து வாருங்கள்.",
            "உங்கள் வீட்டைச் சுற்றியுள்ள வடிகால்கள் சுத்தமாக உள்ளனவா எனச் சரிபாருங்கள்.",
            "உள்ளூர் அவசர எண்களைச் சேமித்து வையுங்கள் (இந்தியா: 112, NDMA உதவி எண் 1078).",
        ],
        "moderate": [
            "விழிப்புடன் இருங்கள், சில மணி நேரத்தில் FloodGuard-ஐ மீண்டும் பாருங்கள்.",
            "வடிகால்களைச் சுத்தம் செய்யுங்கள், மதிப்புமிக்க பொருட்களையும் ஆவணங்களையும் தரையிலிருந்து உயர்த்தி வையுங்கள்.",
            "கைபேசி மற்றும் பவர் பேங்கை சார்ஜ் செய்து வையுங்கள், டார்ச் தயாராக வையுங்கள்.",
            "தாழ்வான இடங்களிலோ சுரங்கப்பாதைகளிலோ வாகனங்களை நிறுத்த வேண்டாம்.",
        ],
        "high": [
            "அவசரகாலப் பெட்டியைத் தயார் செய்யுங்கள்: தண்ணீர், உணவு, மருந்துகள், நீர்புகா பையில் ஆவணங்கள்.",
            "வாகனங்கள், கால்நடைகள், மதிப்புமிக்க பொருட்களை இப்போதே மேடான இடத்திற்கு மாற்றுங்கள்.",
            "உங்கள் வெளியேறும் வழியையும் அருகிலுள்ள நிவாரண முகாமையும் தெரிந்து கொள்ளுங்கள்.",
            "ஓடும் நீரில் ஒருபோதும் நடக்கவோ வாகனம் ஓட்டவோ வேண்டாம். 15 செ.மீ நீர் உங்களை வீழ்த்தும், 60 செ.மீ நீர் காரை அடித்துச் செல்லும்.",
            "மாவட்ட நிர்வாகம் மற்றும் IMD-யின் அதிகாரப்பூர்வ அறிவுரைகளைப் பின்பற்றுங்கள்.",
        ],
        "severe": [
            "வெளியேற்ற உத்தரவுகளை உடனே பின்பற்றுங்கள். நீர் உயரும் வரை காத்திருக்க வேண்டாம்.",
            "வீட்டுக்குள் நீர் வரக்கூடும் என்றால் மின்சாரம் மற்றும் எரிவாயுவை மெயினில் அணைத்து விடுங்கள்.",
            "வெளியேற முடியாவிட்டால் மேல் தளத்திற்குச் சென்று உதவிக்கு சைகை காட்டுங்கள்.",
            "ஆறுகள், ஓடைகள், வடிகால்கள், வெள்ளம் சூழ்ந்த சாலைகளிலிருந்து விலகி இருங்கள்.",
            "அவசரத்தில் 112-ஐ அழையுங்கள். பாதுகாப்பாக இருந்தால் வயதான அண்டை வீட்டாரைப் பாருங்கள்.",
        ],
    },
}
LANGUAGES = ("en", "hi", "ta")


def localized_actions(level: str, lang: str = "en") -> list[str]:
    """Safety advice for a risk level in English, Hindi or Tamil."""
    return ACTIONS_I18N.get(lang, {}).get(level, ACTIONS[level])


# ============================================================================
# FLOOD ZONES & EVACUATION SHELTERS
# ============================================================================

EARTH_RADIUS_KM = 6371.0088
MAX_POLYGON_POINTS = 500

# kind -> (label, risk points added when a watched place lies inside, map colour)
ZONE_KINDS = {
    "high_risk": ("High-risk area (floods often)", 18, "#dc3c3d"),
    "flood_prone": ("Flood-prone area", 10, "#f18a59"),
    "restricted": ("Restricted / no-go area", 0, "#8a919d"),
    "safe": ("Safe, elevated area", -8, "#0aac23"),
}


class ZoneError(ValueError):
    pass


# ---- geometry -------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def compass(bearing: float) -> str:
    points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return points[int((bearing + 22.5) // 45) % 8]


def point_in_polygon(lat: float, lon: float, polygon: list) -> bool:
    """Ray casting. polygon is [[lat, lon], ...] (ring need not be closed)."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def polygon_area_km2(polygon: list) -> float:
    """Approximate area on the sphere (good to well under 1% for city-sized zones)."""
    if len(polygon) < 3:
        return 0.0
    total = 0.0
    for i in range(len(polygon)):
        lat1, lon1 = polygon[i]
        lat2, lon2 = polygon[(i + 1) % len(polygon)]
        total += math.radians(lon2 - lon1) * (2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2)))
    return abs(total * EARTH_RADIUS_KM ** 2 / 2)


def polygon_centroid(polygon: list) -> tuple[float, float]:
    lat = sum(p[0] for p in polygon) / len(polygon)
    lon = sum(p[1] for p in polygon) / len(polygon)
    return lat, lon


# ---- validation -------------------------------------------------------------------
def _coord(value, low, high, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ZoneError(f"Invalid {name}.")
    if math.isnan(number) or not low <= number <= high:
        raise ZoneError(f"{name.capitalize()} must be between {low} and {high}.")
    return round(number, 6)


def validate_polygon(points) -> list:
    if not isinstance(points, list) or len(points) < 3:
        raise ZoneError("A zone needs at least 3 corner points.")
    if len(points) > MAX_POLYGON_POINTS:
        raise ZoneError(f"A zone can have at most {MAX_POLYGON_POINTS} points.")
    clean = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ZoneError("Each point must be [latitude, longitude].")
        clean.append([_coord(p[0], -90, 90, "latitude"), _coord(p[1], -180, 180, "longitude")])
    if len(clean) > 3 and clean[0] == clean[-1]:
        clean.pop()  # drop a closing duplicate
    if polygon_area_km2(clean) < 1e-6:
        raise ZoneError("The zone has no area. Spread the points out.")
    return clean


def validate_zone(data: dict) -> dict:
    name = str(data.get("name") or "").strip()[:80]
    if not name:
        raise ZoneError("Give the zone a name.")
    kind = data.get("kind")
    if kind not in ZONE_KINDS:
        raise ZoneError("Unknown zone type.")
    return {
        "name": name,
        "kind": kind,
        "polygon": validate_polygon(data.get("polygon")),
        "notes": str(data.get("notes") or "").strip()[:500],
    }


def validate_shelter(data: dict) -> dict:
    name = str(data.get("name") or "").strip()[:80]
    if not name:
        raise ZoneError("Give the shelter a name.")
    try:
        capacity = int(data.get("capacity") or 0)
    except (TypeError, ValueError):
        raise ZoneError("Capacity must be a whole number.")
    if not 0 <= capacity <= 1_000_000:
        raise ZoneError("Capacity must be between 0 and 1,000,000.")
    return {
        "name": name,
        "lat": _coord(data.get("lat"), -90, 90, "latitude"),
        "lon": _coord(data.get("lon"), -180, 180, "longitude"),
        "capacity": capacity,
        "contact": str(data.get("contact") or "").strip()[:80],
        "address": str(data.get("address") or "").strip()[:200],
        "notes": str(data.get("notes") or "").strip()[:500],
        "active": bool(data.get("active", True)),
    }


def describe_zone(zone: dict) -> dict:
    label, points, colour = ZONE_KINDS.get(zone["kind"], (zone["kind"], 0, "#8a919d"))
    lat, lon = polygon_centroid(zone["polygon"])
    return {**zone, "kind_label": label, "risk_points": points, "color": colour,
            "area_km2": round(polygon_area_km2(zone["polygon"]), 3), "centroid": [lat, lon]}


# ---- risk adjustment -------------------------------------------------------------
def zones_containing(lat: float, lon: float, zones: list) -> list:
    return [z for z in zones if point_in_polygon(lat, lon, z["polygon"])]


def apply_zones(result: dict, lat: float, lon: float, zones: list) -> dict:
    """Return a copy of an analysis adjusted for any mapped zones covering the place.

    The strongest raising zone and the strongest lowering zone are applied (zones do not
    stack, so overlapping drawings cannot inflate the score)."""
    hits = zones_containing(lat, lon, zones)
    if not hits:
        return result
    out = copy.deepcopy(result)
    raising = max((z for z in hits if ZONE_KINDS[z["kind"]][1] > 0), key=lambda z: ZONE_KINDS[z["kind"]][1], default=None)
    lowering = min((z for z in hits if ZONE_KINDS[z["kind"]][1] < 0), key=lambda z: ZONE_KINDS[z["kind"]][1], default=None)
    delta = 0
    for zone in (raising, lowering):
        if zone is None:
            continue
        label, points, _ = ZONE_KINDS[zone["kind"]]
        delta += points
        out["factors"].append({
            "key": "zone", "label": f"Mapped zone: {zone['name']}", "value_text": label.lower(),
            "detail": f"This place lies inside a zone your team marked as '{label}'. "
                      f"{'Raises' if points > 0 else 'Lowers'} the score by {abs(points)} points.",
            "sub": min(1.0, abs(points) / 20), "weight": 0, "contribution": float(points), "available": True,
        })
    if delta:
        out["score_before_zones"] = out["score"]
        out["score"] = int(max(0, min(100, out["score"] + delta)))
        out["level"], out["level_label"], out["color"] = level_for(out["score"])
        if out["level"] != result["level"]:
            names = ", ".join(z["name"] for z in (raising, lowering) if z)
            out["headline"] = (f"{out['level_label']} flood risk once your mapped zone ({names}) is included. "
                               f"Weather and river alone: {result['level_label'].lower()}.")
        out["actions"] = ACTIONS[out["level"]]
    out["zones"] = [{"id": z["id"], "name": z["name"], "kind": z["kind"], "kind_label": ZONE_KINDS[z["kind"]][0]}
                    for z in hits]
    return out


# ---- shelters --------------------------------------------------------------------
def nearest_shelters(lat: float, lon: float, shelters: list, limit: int = 3, max_km: float = 50.0) -> list:
    found = []
    for s in shelters:
        if not s.get("active", True):
            continue
        d = haversine_km(lat, lon, s["lat"], s["lon"])
        if d > max_km:
            continue
        b = bearing_deg(lat, lon, s["lat"], s["lon"])
        found.append({
            **s,
            "distance_km": round(d, 2),
            "bearing": round(b),
            "compass": compass(b),
            "walk_minutes": round(d / 4.5 * 60),          # ~4.5 km/h on foot
            "directions_url": ("https://www.openstreetmap.org/directions?engine=fossgis_osrm_foot"
                               f"&route={lat:.5f}%2C{lon:.5f}%3B{s['lat']:.5f}%2C{s['lon']:.5f}"),
        })
    found.sort(key=lambda s: s["distance_km"])
    return found[:limit]


# ---- GeoJSON ----------------------------------------------------------------------
def to_geojson(zones: list, shelters: list) -> dict:
    features = []
    for z in zones:
        ring = [[p[1], p[0]] for p in z["polygon"]]
        ring.append(ring[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"floodguard": "zone", "name": z["name"], "kind": z["kind"], "notes": z.get("notes", "")},
        })
    for s in shelters:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
            "properties": {"floodguard": "shelter", **{k: s.get(k) for k in
                           ("name", "capacity", "contact", "address", "notes", "active")}},
        })
    return {"type": "FeatureCollection", "features": features}


def from_geojson(data: dict, default_kind: str = "flood_prone") -> tuple[list, list, list]:
    """Parse a FeatureCollection into (zones, shelters, problems). Polygons and
    MultiPolygons become zones; Points become shelters."""
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise ZoneError("The file must be a GeoJSON FeatureCollection.")
    zones, shelters, problems = [], [], []
    for i, feature in enumerate(data.get("features") or [], start=1):
        try:
            geom = (feature or {}).get("geometry") or {}
            props = (feature or {}).get("properties") or {}
            gtype = geom.get("type")
            name = str(props.get("name") or props.get("NAME") or f"Imported {i}")
            if gtype in ("Polygon", "MultiPolygon"):
                rings = [geom["coordinates"][0]] if gtype == "Polygon" else [poly[0] for poly in geom["coordinates"]]
                for k, ring in enumerate(rings):
                    kind = props.get("kind") if props.get("kind") in ZONE_KINDS else default_kind
                    zones.append(validate_zone({
                        "name": name if len(rings) == 1 else f"{name} ({k + 1})",
                        "kind": kind,
                        "polygon": [[c[1], c[0]] for c in ring],
                        "notes": props.get("notes", ""),
                    }))
            elif gtype == "Point":
                lon, lat = geom["coordinates"][:2]
                shelters.append(validate_shelter({**props, "name": name, "lat": lat, "lon": lon}))
            else:
                problems.append(f"Feature {i}: geometry type {gtype!r} is not supported.")
        except (ZoneError, KeyError, IndexError, TypeError) as exc:
            problems.append(f"Feature {i}: {exc}")
    return zones, shelters, problems


# ============================================================================
# MACHINE LEARNING: per-river gradient-boosting forecast
# ============================================================================

HORIZONS = (1, 3, 5, 7)
TEST_DAYS = 730
MODEL_VERSION = 1

FEATURES = [
    ("log_q", "Today's river flow"),
    ("dq_1", "Change since yesterday"),
    ("dq_3", "Change over 3 days"),
    ("dq_7", "Change over 7 days"),
    ("q_rel", "Flow compared with normal"),
    ("rain_1", "Rain today"),
    ("rain_3", "Rain, past 3 days"),
    ("rain_7", "Rain, past 7 days"),
    ("rain_14", "Rain, past 14 days"),
    ("rain_30", "Rain, past 30 days"),
    ("rain_next", "Forecast rain ahead"),
    ("doy_sin", "Season (sine)"),
    ("doy_cos", "Season (cosine)"),
]


class ModelError(RuntimeError):
    pass


# =====================================================================================
# Gradient boosting
# =====================================================================================
class HistGradientBoosting:
    """Least-squares gradient boosting with depth-limited trees on binned features."""

    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.1, max_depth: int = 3,
                 min_leaf: int = 25, n_bins: int = 32, subsample: float = 0.7, l2: float = 1.0, seed: int = 7):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.subsample = subsample
        self.l2 = l2
        self.seed = seed
        self.edges: list[list[float]] = []
        self.trees: list = []
        self.base = 0.0
        self.importance: list[float] = []

    # ---- binning -------------------------------------------------------------
    def _fit_bins(self, X: list[list[float]]) -> None:
        self.edges = []
        for f in range(len(X[0])):
            values = sorted(row[f] for row in X)
            cuts = []
            for k in range(1, self.n_bins):
                v = values[int(k * (len(values) - 1) / self.n_bins)]
                if not cuts or v > cuts[-1]:
                    cuts.append(v)
            self.edges.append(cuts)

    def _bin_columns(self, X: list[list[float]]) -> list[list[int]]:
        return [[bisect_right(edges, row[f]) for row in X] for f, edges in enumerate(self.edges)]

    # ---- training ------------------------------------------------------------
    def fit(self, X: list[list[float]], y: list[float], progress=None) -> "HistGradientBoosting":
        if len(X) < 4 * self.min_leaf:
            raise ModelError("Not enough data to train.")
        self._fit_bins(X)
        cols = self._bin_columns(X)
        n = len(y)
        self.base = statistics.fmean(y)
        self.importance = [0.0] * len(self.edges)
        self.trees = []
        pred = [self.base] * n
        rng = random.Random(self.seed)
        sample_size = max(2 * self.min_leaf, int(n * self.subsample))
        for m in range(self.n_estimators):
            resid = [y[i] - pred[i] for i in range(n)]
            idx = rng.sample(range(n), sample_size)
            tree = self._grow(idx, resid, cols, 0)
            self.trees.append(tree)
            for i in range(n):
                pred[i] += self._value_binned(tree, cols, i)
            if progress and (m % 10 == 9 or m == self.n_estimators - 1):
                progress((m + 1) / self.n_estimators)
        return self

    def _grow(self, idx: list[int], resid: list[float], cols: list[list[int]], depth: int):
        n = len(idx)
        total = 0.0
        for i in idx:
            total += resid[i]
        leaf = self.learning_rate * total / (n + self.l2)
        if depth >= self.max_depth or n < 2 * self.min_leaf:
            return leaf
        parent = total * total / (n + self.l2)
        best_gain, best_f, best_b = 1e-12, -1, -1
        for f, col in enumerate(cols):
            nb = len(self.edges[f]) + 1
            if nb < 2:
                continue
            sums = [0.0] * nb
            counts = [0] * nb
            for i in idx:
                b = col[i]
                sums[b] += resid[i]
                counts[b] += 1
            s_left, c_left = 0.0, 0
            for b in range(nb - 1):
                s_left += sums[b]
                c_left += counts[b]
                if c_left < self.min_leaf:
                    continue
                c_right = n - c_left
                if c_right < self.min_leaf:
                    break
                s_right = total - s_left
                gain = s_left * s_left / (c_left + self.l2) + s_right * s_right / (c_right + self.l2) - parent
                if gain > best_gain:
                    best_gain, best_f, best_b = gain, f, b
        if best_f < 0:
            return leaf
        self.importance[best_f] += best_gain
        col = cols[best_f]
        left = [i for i in idx if col[i] <= best_b]
        right = [i for i in idx if col[i] > best_b]
        return [best_f, best_b, self._grow(left, resid, cols, depth + 1), self._grow(right, resid, cols, depth + 1)]

    @staticmethod
    def _value_binned(node, cols, i) -> float:
        while isinstance(node, list):
            node = node[2] if cols[node[0]][i] <= node[1] else node[3]
        return node

    # ---- prediction ------------------------------------------------------------
    def predict_one(self, row: list[float]) -> float:
        bins = [bisect_right(edges, row[f]) for f, edges in enumerate(self.edges)]
        out = self.base
        for tree in self.trees:
            node = tree
            while isinstance(node, list):
                node = node[2] if bins[node[0]] <= node[1] else node[3]
            out += node
        return out

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self.predict_one(row) for row in X]

    # ---- persistence -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {"base": self.base, "edges": self.edges, "trees": self.trees, "importance": self.importance,
                "params": {"n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
                           "max_depth": self.max_depth, "min_leaf": self.min_leaf, "n_bins": self.n_bins,
                           "subsample": self.subsample, "l2": self.l2, "seed": self.seed}}

    @classmethod
    def from_dict(cls, data: dict) -> "HistGradientBoosting":
        model = cls(**data["params"])
        model.base = data["base"]
        model.edges = data["edges"]
        model.trees = data["trees"]
        model.importance = data.get("importance", [])
        return model


# =====================================================================================
# Features
# =====================================================================================
class Series:
    """Daily values aligned to a list of dates, with fast window sums."""

    def __init__(self, dates: list[str], values_by_date: dict):
        self.dates = dates
        self.values = [values_by_date.get(d) for d in dates]
        self._sum = [0.0]
        self._missing = [0]
        for v in self.values:
            self._sum.append(self._sum[-1] + (v or 0.0))
            self._missing.append(self._missing[-1] + (v is None))

    def window(self, start: int, end: int) -> float | None:
        """Sum of values[start:end]; None if any value is missing or out of range."""
        if start < 0 or end > len(self.values) or start >= end:
            return None
        if self._missing[end] - self._missing[start]:
            return None
        return self._sum[end] - self._sum[start]


def daterange(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def feature_row(dates: list[str], q: list, rain: Series, t: int, horizon: int, log_median: float) -> list[float] | None:
    """Features at day index t for a forecast `horizon` days ahead, or None if data is missing."""
    if t < 30:
        return None
    qt = q[t]
    needed = (q[t - 1], q[t - 3], q[t - 7])
    if qt is None or any(v is None for v in needed):
        return None
    lq = math.log1p(max(qt, 0.0))
    windows = [rain.window(t - k + 1, t + 1) for k in (1, 3, 7, 14, 30)]
    ahead = rain.window(t + 1, t + 1 + horizon)
    if any(w is None for w in windows) or ahead is None:
        return None
    doy = date.fromisoformat(dates[t]).timetuple().tm_yday
    angle = 2 * math.pi * doy / 365.25
    return [
        lq,
        lq - math.log1p(max(q[t - 1], 0.0)),
        lq - math.log1p(max(q[t - 3], 0.0)),
        lq - math.log1p(max(q[t - 7], 0.0)),
        lq - log_median,
        *windows,
        ahead,
        math.sin(angle),
        math.cos(angle),
    ]


def build_dataset(dates, q, rain: Series, horizon: int, log_median: float):
    X, y, target_dates, base_q = [], [], [], []
    for t in range(30, len(dates) - horizon):
        future = q[t + horizon]
        if future is None:
            continue
        row = feature_row(dates, q, rain, t, horizon, log_median)
        if row is None:
            continue
        X.append(row)
        y.append(math.log1p(max(future, 0.0)) - row[0])
        target_dates.append(dates[t + horizon])
        base_q.append(q[t])
    return X, y, target_dates, base_q


# =====================================================================================
# Evaluation
# =====================================================================================
def nse(observed: list[float], predicted: list[float]) -> float | None:
    """Nash–Sutcliffe efficiency: 1 is perfect, 0 is no better than the average flow."""
    if len(observed) < 2:
        return None
    mean = statistics.fmean(observed)
    denom = sum((o - mean) ** 2 for o in observed)
    if denom <= 0:
        return None
    return 1 - sum((o - p) ** 2 for o, p in zip(observed, predicted)) / denom


def evaluate(observed, predicted, persistence, threshold) -> dict:
    mse_model = statistics.fmean((o - p) ** 2 for o, p in zip(observed, predicted))
    mse_persist = statistics.fmean((o - p) ** 2 for o, p in zip(observed, persistence))
    high = [i for i, o in enumerate(observed) if o >= threshold]
    hits = sum(1 for i in high if predicted[i] >= threshold)
    alarms = [i for i, p in enumerate(predicted) if p >= threshold]
    false_alarms = sum(1 for i in alarms if observed[i] < threshold)
    return {
        "nse": round(nse(observed, predicted) or 0, 3),
        "nse_persistence": round(nse(observed, persistence) or 0, 3),
        "mae": round(statistics.fmean(abs(o - p) for o, p in zip(observed, predicted)), 2),
        "mae_persistence": round(statistics.fmean(abs(o - p) for o, p in zip(observed, persistence)), 2),
        "skill": round(1 - mse_model / mse_persist, 3) if mse_persist > 0 else None,
        "high_flow_days": len(high),
        "detection_rate": round(hits / len(high), 3) if high else None,
        "false_alarm_ratio": round(false_alarms / len(alarms), 3) if alarms else None,
        "test_samples": len(observed),
    }


# =====================================================================================
# Model manager
# =====================================================================================
class ModelManager:
    """Trains, stores and applies one river model per river location."""

    def __init__(self, models_dir: Path, river_series_fn, rain_history_fn, n_estimators: int = 80):
        self.dir = Path(models_dir)
        self.river_series_fn = river_series_fn
        self.rain_history_fn = rain_history_fn
        self.n_estimators = n_estimators
        self._jobs: dict[str, dict] = {}
        self._loaded: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(lat: float, lon: float) -> str:
        return f"{lat:.3f}_{lon:.3f}".replace("-", "m")

    def path(self, key: str) -> Path:
        return self.dir / f"river_{key}.json"

    # ---- storage --------------------------------------------------------------
    def load(self, key: str) -> dict | None:
        path = self.path(key)
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return None
        with self._lock:
            hit = self._loaded.get(key)
            if hit and hit[0] == mtime:
                return hit[1]
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        if data.get("version") != MODEL_VERSION:
            return None
        data["_models"] = {int(h): HistGradientBoosting.from_dict(m) for h, m in data["models"].items()}
        with self._lock:
            self._loaded[key] = (mtime, data)
        return data

    def info(self, key: str) -> dict | None:
        data = self.load(key)
        if not data:
            return None
        return {k: v for k, v in data.items() if k not in ("models", "_models")}

    def delete(self, key: str) -> bool:
        try:
            self.path(key).unlink()
        except FileNotFoundError:
            return False
        with self._lock:
            self._loaded.pop(key, None)
        return True

    def list_models(self) -> list[dict]:
        out = []
        for path in sorted(self.dir.glob("river_*.json")):
            info = self.info(path.stem[len("river_"):])
            if info:
                out.append({k: info[k] for k in ("key", "lat", "lon", "trained_at", "duration_s", "n_samples")})
        return out

    # ---- training -------------------------------------------------------------
    def status(self, key: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(key)
            return dict(job) if job else None

    def _set_job(self, key: str, **fields) -> None:
        with self._lock:
            self._jobs.setdefault(key, {}).update(fields)

    def train_async(self, lat: float, lon: float, place: str = "") -> dict:
        key = self.key(lat, lon)
        with self._lock:
            job = self._jobs.get(key)
            if job and job.get("state") == "training":
                return dict(job)
            self._jobs[key] = {"state": "training", "progress": 0.0, "message": "Downloading 10 years of data…",
                               "started": time.time(), "place": place}
        threading.Thread(target=self._train_safe, args=(key, lat, lon), name=f"train-{key}", daemon=True).start()
        return self.status(key)

    def _train_safe(self, key: str, lat: float, lon: float) -> None:
        try:
            self.train(key, lat, lon)
            self._set_job(key, state="done", progress=1.0, message="Model ready.")
        except Exception as exc:  # report every failure to the UI
            self._set_job(key, state="error", message=str(exc))
            print(f"[ml] training failed for {key}: {exc}")

    def train(self, key: str, lat: float, lon: float) -> dict:
        started = time.time()
        river = self.river_series_fn(lat, lon)
        rain_hist = self.rain_history_fn(lat, lon)
        if not river:
            raise ModelError("No river history is available for this place.")
        if not rain_hist:
            raise ModelError("No rainfall history is available for this place.")
        dates = daterange(river["dates"][0], river["dates"][-1])
        q_by_date = dict(zip(river["dates"], river["q"]))
        q = [q_by_date.get(d) for d in dates]
        valid_q = [v for v in q if v is not None]
        if len(valid_q) < 3 * 365:
            raise ModelError("Less than 3 years of river data, too little to learn from.")
        median_q = statistics.median(valid_q)
        if max(valid_q) < 1.0:
            raise ModelError("There is no significant river here to model.")
        sorted_q = sorted(valid_q)
        p90 = sorted_q[int(0.9 * (len(sorted_q) - 1))]
        log_median = math.log1p(median_q)
        rain = Series(dates, dict(zip(rain_hist["dates"], rain_hist["rain"])))
        split_date = (date.fromisoformat(dates[-1]) - timedelta(days=TEST_DAYS)).isoformat()

        models, metrics, backtest = {}, {}, None
        importance = [0.0] * len(FEATURES)
        steps = len(HORIZONS) * 2
        for step_i, h in enumerate(HORIZONS):
            X, y, tdates, base_q = build_dataset(dates, q, rain, h, log_median)
            train_idx = [i for i, d in enumerate(tdates) if d < split_date]
            test_idx = [i for i, d in enumerate(tdates) if d >= split_date]
            if len(train_idx) < 365 or len(test_idx) < 60:
                raise ModelError("Not enough overlapping rain and river data.")

            def report(fraction, step=step_i * 2, h=h, phase="Backtesting"):
                self._set_job(key, progress=round((step + fraction) / steps, 3),
                              message=f"{phase} the {h}-day model…")

            # 1) backtest: train on older years, test on the last two
            model = HistGradientBoosting(n_estimators=self.n_estimators).fit(
                [X[i] for i in train_idx], [y[i] for i in train_idx], progress=report)
            pred_change = model.predict([X[i] for i in test_idx])
            observed = [math.expm1(X[i][0] + y[i]) for i in test_idx]
            predicted = [max(0.0, math.expm1(X[i][0] + p)) for i, p in zip(test_idx, pred_change)]
            persistence = [base_q[i] for i in test_idx]
            metrics[str(h)] = evaluate(observed, predicted, persistence, p90)
            if h == 3:
                tail = slice(-365, None)
                backtest = {
                    "horizon": 3,
                    "dates": [tdates[i] for i in test_idx][tail],
                    "observed": [round(v, 2) for v in observed][tail],
                    "predicted": [round(v, 2) for v in predicted][tail],
                }

            # 2) final model: all years, so the newest behaviour is learned too
            final = HistGradientBoosting(n_estimators=self.n_estimators).fit(
                X, y, progress=lambda f, s=step_i * 2 + 1, h=h: report(f, s, h, "Training"))
            models[str(h)] = final.to_dict()
            total_gain = sum(final.importance) or 1.0
            for f, g in enumerate(final.importance):
                importance[f] += g / total_gain / len(HORIZONS)

        result = {
            "version": MODEL_VERSION,
            "key": key,
            "lat": lat,
            "lon": lon,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(time.time() - started, 1),
            "data_start": dates[0],
            "data_end": dates[-1],
            "test_start": split_date,
            "n_samples": len(build_dataset(dates, q, rain, 1, log_median)[0]),
            "median_q": median_q,
            "p90": p90,
            "log_median": log_median,
            "horizons": list(HORIZONS),
            "metrics": metrics,
            "importance": sorted(
                [{"feature": FEATURES[f][0], "label": FEATURES[f][1], "share": round(v, 4)}
                 for f, v in enumerate(importance)], key=lambda r: -r["share"]),
            "backtest": backtest,
            "models": models,
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":")), "utf-8")
        os.replace(tmp, self.path(key))
        print(f"[ml] trained river model {key} in {result['duration_s']} s "
              f"(3-day NSE {metrics['3']['nse']}, skill {metrics['3']['skill']})")
        return result

    # ---- forecasting ------------------------------------------------------------
    def forecast(self, key: str, river_daily: dict | None, weather: dict) -> dict | None:
        """7-day flow forecast from the trained model and the current weather forecast."""
        data = self.load(key)
        if not data or not river_daily:
            return None
        today = weather["today"]
        series = self.river_series_fn(data["lat"], data["lon"]) or {"dates": [], "q": []}
        rain_hist = self.rain_history_fn(data["lat"], data["lon"]) or {"dates": [], "rain": []}

        q_by_date = dict(zip(series["dates"], series["q"]))
        for d, v in zip(river_daily.get("time") or [], river_daily.get("river_discharge") or []):
            if d <= today and isinstance(v, (int, float)):
                q_by_date[d] = v
        rain_by_date = dict(zip(rain_hist["dates"], rain_hist["rain"]))
        daily = weather["daily"]
        for d, v in zip(daily.get("time") or [], daily.get("precipitation_sum") or []):
            rain_by_date[d] = v if isinstance(v, (int, float)) else 0.0

        last_day = (date.fromisoformat(today) + timedelta(days=max(HORIZONS))).isoformat()
        start_day = (date.fromisoformat(today) - timedelta(days=40)).isoformat()
        dates = daterange(start_day, last_day)
        q = [q_by_date.get(d) for d in dates]
        # small gaps in recent history: carry the last known flow forward
        for i in range(1, len(q)):
            if q[i] is None and dates[i] <= today:
                q[i] = q[i - 1]
        rain = Series(dates, {d: (rain_by_date.get(d) if rain_by_date.get(d) is not None else 0.0) for d in dates})
        t = dates.index(today)
        if q[t] is None:
            return None

        log_points = {0: math.log1p(max(q[t], 0.0))}
        for h in HORIZONS:
            row = feature_row(dates, q, rain, t, h, data["log_median"])
            if row is None:
                return None
            log_points[h] = row[0] + data["_models"][h].predict_one(row)
        # linear interpolation in log space for the days between horizons
        values = []
        known = sorted(log_points)
        for day in range(1, max(HORIZONS) + 1):
            if day in log_points:
                lv = log_points[day]
            else:
                lo = max(k for k in known if k < day)
                hi = min(k for k in known if k > day)
                lv = log_points[lo] + (log_points[hi] - log_points[lo]) * (day - lo) / (hi - lo)
            values.append(round(max(0.0, math.expm1(lv)), 2))
        return {
            "dates": dates[t + 1:t + 1 + max(HORIZONS)],
            "q": values,
            "today_q": round(q[t], 2),
            "trained_at": data["trained_at"],
            "skill_3d": data["metrics"]["3"]["skill"],
            "nse_3d": data["metrics"]["3"]["nse"],
        }


# ============================================================================
# RELIEF OPERATIONS: camps, supplies, SOS triage, emergency alerts
# ============================================================================

class ReliefError(ZoneError):
    """Bad input for a relief record (shown to the user as a 400 error)."""


# ---- camps -------------------------------------------------------------------------
FACILITIES = {
    "medical": "Medical aid",
    "food": "Cooked food",
    "water": "Drinking water",
    "power": "Electricity / phone charging",
    "toilets": "Toilets",
    "women_children": "Safe space for women & children",
    "accessible": "Wheelchair accessible",
    "pets": "Pets & livestock allowed",
}

RESOURCE_CATEGORIES = {
    "water": "Water",
    "food": "Food",
    "medical": "Medical",
    "shelter": "Shelter & bedding",
    "hygiene": "Hygiene",
    "rescue": "Rescue equipment",
    "other": "Other",
}

# Quick-add list for a new camp: (item, category, unit, suggested minimum per 100 people)
RESOURCE_PRESETS = [
    ("Drinking water", "water", "litres", 300),
    ("Food packets", "food", "packets", 300),
    ("Rice", "food", "kg", 50),
    ("Baby food", "food", "packets", 20),
    ("First-aid kits", "medical", "kits", 5),
    ("ORS packets", "medical", "packets", 100),
    ("Essential medicines", "medical", "boxes", 5),
    ("Blankets", "shelter", "pieces", 100),
    ("Tarpaulins", "shelter", "pieces", 20),
    ("Sleeping mats", "shelter", "pieces", 100),
    ("Soap", "hygiene", "bars", 100),
    ("Sanitary pads", "hygiene", "packs", 50),
    ("Torches", "rescue", "pieces", 10),
    ("Life jackets", "rescue", "pieces", 10),
    ("Rescue boats", "rescue", "boats", 1),
]


def _text(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _number(value, low, high, what, integer=False):
    try:
        number = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise ReliefError(f"{what} must be a number.")
    if number != number or not low <= number <= high:      # NaN or out of range
        raise ReliefError(f"{what} must be between {low:,} and {high:,}.")
    return number


def validate_facilities(values) -> list:
    if values is None:
        return []
    if isinstance(values, str):
        values = [v for v in values.split(",") if v]
    if not isinstance(values, (list, tuple)):
        raise ReliefError("Facilities must be a list.")
    return [f for f in FACILITIES if f in set(values)]


def validate_occupancy(value, capacity: int) -> int:
    occupancy = _number(value, 0, 1_000_000, "Occupancy", integer=True)
    if capacity and occupancy > capacity * 2:
        raise ReliefError("Occupancy is more than twice the capacity. Check the number.")
    return occupancy


def validate_resource(data: dict) -> dict:
    item = _text(data.get("item"), 60)
    if not item:
        raise ReliefError("Name the resource, e.g. Drinking water.")
    category = data.get("category") or "other"
    if category not in RESOURCE_CATEGORIES:
        raise ReliefError("Unknown resource category.")
    quantity = _number(data.get("quantity", 0), 0, 1e9, "Quantity")
    min_level = _number(data.get("min_level", 0) or 0, 0, 1e9, "Minimum level")
    return {
        "item": item,
        "category": category,
        "quantity": round(quantity, 2),
        "unit": _text(data.get("unit"), 20) or "units",
        "min_level": round(min_level, 2),
        "notes": _text(data.get("notes"), 200),
    }


def resource_status(resource: dict) -> str:
    if resource["quantity"] <= 0:
        return "out"
    if resource["min_level"] and resource["quantity"] < resource["min_level"]:
        return "low"
    return "ok"


def describe_resource(resource: dict) -> dict:
    return {**resource, "status": resource_status(resource),
            "category_label": RESOURCE_CATEGORIES.get(resource["category"], resource["category"])}


def camp_summary(shelter: dict, resources: list) -> dict:
    """Shelter + live numbers: free places, how full it is, which supplies are short."""
    capacity = shelter.get("capacity") or 0
    occupancy = shelter.get("occupancy") or 0
    described = [describe_resource(r) for r in resources]
    short = [r for r in described if r["status"] != "ok"]
    if not shelter.get("active", True):
        state = "closed"
    elif capacity and occupancy >= capacity:
        state = "full"
    elif capacity and occupancy >= 0.85 * capacity:
        state = "nearly_full"
    else:
        state = "open"
    categories = {}
    for r in described:
        worst = categories.get(r["category"], "ok")
        rank = {"ok": 0, "low": 1, "out": 2}
        categories[r["category"]] = r["status"] if rank[r["status"]] > rank[worst] else worst
    return {
        **shelter,
        "free_places": max(capacity - occupancy, 0) if capacity else None,
        "occupancy_pct": round(100 * occupancy / capacity) if capacity else None,
        "state": state,
        "resources": described,
        "short_items": [r["item"] for r in short],
        "supply_status": categories,
    }


def locate_camps(lat: float, lon: float, shelters: list, resources_by_shelter: dict,
                 limit: int = 5, max_km: float = 100.0, include_full: bool = True) -> list:
    """Nearest open camps, with free places and supplies. Full camps sink below camps with room."""
    found = nearest_shelters(lat, lon, shelters, limit=50, max_km=max_km)
    camps = [camp_summary(s, resources_by_shelter.get(s["id"], [])) for s in found]
    if not include_full:
        camps = [c for c in camps if c["state"] != "full"]
    camps.sort(key=lambda c: (c["state"] == "full", c["distance_km"]))
    return camps[:limit]


# ---- SOS -----------------------------------------------------------------------------
SOS_NEEDS = {
    "rescue": "Trapped / needs rescue",
    "medical": "Medical emergency",
    "evacuation": "Help to evacuate",
    "food": "Food",
    "water": "Drinking water",
    "shelter": "Shelter",
    "other": "Other help",
}
SOS_STATUSES = ("open", "acknowledged", "dispatched", "resolved", "cancelled")
ACTIVE_SOS = ("open", "acknowledged", "dispatched")
_SOS_FLOW = {
    "open": {"acknowledged", "dispatched", "resolved", "cancelled"},
    "acknowledged": {"dispatched", "resolved", "cancelled", "open"},
    "dispatched": {"resolved", "acknowledged", "cancelled"},
    "resolved": {"open"},
    "cancelled": {"open"},
}
_PHONE_RE = re.compile(r"^\+?[0-9][0-9 \-]{5,18}[0-9]$")


def validate_sos(data: dict) -> dict:
    try:
        lat = float(data.get("lat"))
        lon = float(data.get("lon"))
    except (TypeError, ValueError):
        raise ReliefError("Your location is missing. Allow location access or tap your position on the map.")
    if lat != lat or lon != lon or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ReliefError("That location is not valid.")
    phone = _text(data.get("phone"), 24)
    if phone and not _PHONE_RE.match(phone):
        raise ReliefError("Enter a phone number with digits only, e.g. +91 98765 43210.")
    needs = data.get("needs") or []
    if isinstance(needs, str):
        needs = needs.split(",")
    if not isinstance(needs, (list, tuple)):
        raise ReliefError("Needs must be a list.")
    needs = [n for n in SOS_NEEDS if n in set(needs)]
    if not needs:
        raise ReliefError("Choose at least one kind of help you need.")
    message = _text(data.get("message"), 500)
    if not phone and not message:
        raise ReliefError("Give a phone number or describe where you are, so rescuers can reach you.")
    accuracy = data.get("accuracy_m")
    try:
        accuracy = None if accuracy in (None, "") else max(0, min(int(float(accuracy)), 100_000))
    except (TypeError, ValueError):
        accuracy = None
    return {
        "name": _text(data.get("name"), 60),
        "phone": phone,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "accuracy_m": accuracy,
        "people": _number(1 if data.get("people") in (None, "") else data.get("people"), 1, 500,
                          "Number of people", integer=True),
        "needs": needs,
        "vulnerable": bool(data.get("vulnerable")),
        "message": message,
    }


def triage(sos: dict, zones: list | None = None, now: float | None = None) -> dict:
    """Priority score 0-100 for ordering the rescue queue. Transparent on purpose:
    each reason is listed so coordinators can see why a request is on top."""
    now = now or time.time()
    reasons, score = [], 0
    weights = {"rescue": 45, "medical": 30, "evacuation": 18, "water": 8, "food": 5, "shelter": 6, "other": 3}
    need_points = max((weights[n] for n in sos["needs"]), default=0)
    if need_points:
        score += need_points
        top = max(sos["needs"], key=lambda n: weights[n])
        reasons.append(f"{SOS_NEEDS[top]} (+{need_points})")
    if len(sos["needs"]) > 1:
        score += 5
        reasons.append("Several needs (+5)")
    if sos.get("vulnerable"):
        score += 15
        reasons.append("Elderly, children, disabled or pregnant people (+15)")
    people = sos.get("people") or 1
    people_points = min(15, round(5 * (people ** 0.5 - 1)))
    if people_points > 0:
        score += people_points
        reasons.append(f"{people} people (+{people_points})")
    if zones:
        inside = [z for z in zones_containing(sos["lat"], sos["lon"], zones) if z["kind"] in ("high_risk", "flood_prone")]
        if inside:
            points = 12 if any(z["kind"] == "high_risk" for z in inside) else 7
            score += points
            reasons.append(f"Inside {inside[0]['name']} (+{points})")
    created = sos.get("created_ts") or now
    waited_h = max(0.0, (now - created) / 3600)
    wait_points = min(10, int(waited_h * 4))           # +1 every 15 minutes, up to +10
    if wait_points:
        score += wait_points
        reasons.append(f"Waiting {waited_h:.1f} h (+{wait_points})")
    score = min(100, score)
    priority = "critical" if score >= 45 else "high" if score >= 25 else "normal"
    return {"score": score, "priority": priority, "reasons": reasons}


def check_transition(current: str, new: str) -> None:
    if new not in SOS_STATUSES:
        raise ReliefError("Unknown status.")
    if new != current and new not in _SOS_FLOW[current]:
        raise ReliefError(f"A request that is {current} cannot be marked {new}.")


def sos_text(sos: dict, camp: dict | None = None) -> str:
    """Message for coordinators (email / SMS). Contains the reporter's contact details."""
    needs = ", ".join(SOS_NEEDS[n] for n in sos["needs"])
    lines = [
        f"SOS {sos['reference']} [{sos['triage']['priority'].upper()}]",
        f"{sos['people']} people · {needs}" + (" · vulnerable people" if sos.get("vulnerable") else ""),
        f"Location: {sos['lat']:.5f}, {sos['lon']:.5f}  https://www.openstreetmap.org/?mlat={sos['lat']}&mlon={sos['lon']}#map=17/{sos['lat']}/{sos['lon']}",
    ]
    if sos.get("name") or sos.get("phone"):
        lines.append("Contact: " + " ".join(x for x in (sos.get("name"), sos.get("phone")) if x))
    if sos.get("message"):
        lines.append(f"Message: {sos['message']}")
    if camp:
        lines.append(f"Nearest camp: {camp['name']} ({camp['distance_km']} km)")
    return "\n".join(lines)


# ---- emergency alerts ------------------------------------------------------------------
EMERGENCY_LEVELS = {
    "advisory": ("Advisory", "#338ced"),
    "warning": ("Warning", "#f18a59"),
    "evacuate": ("Evacuate now", "#dc3c3d"),
    "all_clear": ("All clear", "#0aac23"),
}


def validate_emergency(data: dict) -> dict:
    severity = data.get("severity")
    if severity not in EMERGENCY_LEVELS:
        raise ReliefError("Choose a severity.")
    title = _text(data.get("title"), 100)
    if not title:
        raise ReliefError("Give the alert a short title.")
    message = str(data.get("message") or "").strip()[:1000]
    if not message:
        raise ReliefError("Write what people should do.")
    hours = _number(data.get("expires_hours", 24) or 24, 1, 168, "Expiry (hours)")
    area = None
    if data.get("lat") not in (None, "") and data.get("lon") not in (None, ""):
        lat = _number(data.get("lat"), -90, 90, "Latitude")
        lon = _number(data.get("lon"), -180, 180, "Longitude")
        radius = _number(data.get("radius_km", 10) or 10, 0.5, 500, "Radius (km)")
        area = {"lat": round(lat, 5), "lon": round(lon, 5), "radius_km": round(radius, 1),
                "label": _text(data.get("area_label"), 80)}
    channels = data.get("channels")
    if channels is None:
        channels = ["telegram", "email", "sms"]
    if not isinstance(channels, (list, tuple)):
        raise ReliefError("Channels must be a list.")
    return {"severity": severity, "title": title, "message": message, "area": area,
            "expires_hours": hours, "channels": [c for c in ("telegram", "email", "sms") if c in channels]}


def alert_applies(alert: dict, lat: float | None, lon: float | None) -> bool:
    area = alert.get("area")
    if not area or lat is None or lon is None:
        return True
    return haversine_km(lat, lon, area["lat"], area["lon"]) <= area["radius_km"]


def emergency_text(alert: dict) -> str:
    label = EMERGENCY_LEVELS[alert["severity"]][0].upper()
    where = ""
    if alert.get("area"):
        a = alert["area"]
        place = a.get("label") or "{}, {}".format(a["lat"], a["lon"])
        where = "\nArea: within {:g} km of {}".format(a["radius_km"], place)
    return f"{label}: {alert['title']}\n{alert['message']}{where}\nEmergency: 112 · NDMA helpline 1078"


# ============================================================================
# PDF REPORTS
# ============================================================================

PAGE_W, PAGE_H = 595.28, 841.89          # A4 in points
MARGIN = 48

# Helvetica advance widths (1/1000 em) for ASCII 32..126, from the standard AFM file.
_HELVETICA = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
]


def hex_rgb(colour: str) -> tuple[float, float, float]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4))


def text_width(text: str, size: float, bold: bool = False) -> float:
    total = 0
    for ch in text:
        code = ord(ch)
        total += _HELVETICA[code - 32] if 32 <= code <= 126 else 556
    return total * size / 1000 * (1.05 if bold else 1.0)


def wrap(text: str, size: float, width: float, bold: bool = False) -> list[str]:
    lines, line = [], ""
    for word in str(text).split():
        candidate = f"{line} {word}".strip()
        if text_width(candidate, size, bold) <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines or [""]


def _escape(text: str) -> bytes:
    replacements = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "≈": "~",
                    "▲": "+", "▼": "-", "•": "-", "→": "->"}
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    raw = text.encode("cp1252", "replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


class PDF:
    def __init__(self, title: str = "FloodGuard AI report"):
        self.title = title
        self.pages: list[list[bytes]] = []
        self.current = 0
        self.new_page()

    def new_page(self) -> None:
        self.pages.append([])
        self.current = len(self.pages) - 1

    @property
    def ops(self) -> list[bytes]:
        return self.pages[self.current]

    # ---- drawing (origin at top-left, y grows downward) -------------------------
    def text(self, x, y, text, size=10, bold=False, colour="#191919", align="left") -> None:
        if align != "left":
            w = text_width(text, size, bold)
            x = x - w if align == "right" else x - w / 2
        r, g, b = hex_rgb(colour)
        self.ops.append(b"BT /%s %.1f Tf %.3f %.3f %.3f rg %.2f %.2f Td (" % (
            b"F2" if bold else b"F1", size, r, g, b, x, PAGE_H - y) + _escape(text) + b") Tj ET")

    def rect(self, x, y, w, h, fill="#000000", stroke=None, line_width=0.8) -> None:
        r, g, b = hex_rgb(fill) if fill else (0, 0, 0)
        cmd = b"%.3f %.3f %.3f rg " % (r, g, b) if fill else b""
        if stroke:
            sr, sg, sb = hex_rgb(stroke)
            cmd += b"%.3f %.3f %.3f RG %.2f w " % (sr, sg, sb, line_width)
        op = b"B" if fill and stroke else (b"f" if fill else b"S")
        self.ops.append(cmd + b"%.2f %.2f %.2f %.2f re %s" % (x, PAGE_H - y - h, w, h, op))

    def line(self, x1, y1, x2, y2, colour="#cccccc", width=0.8, dash=None) -> None:
        r, g, b = hex_rgb(colour)
        dash_cmd = (b"[%d %d] 0 d " % dash) if dash else b"[] 0 d "
        self.ops.append(b"%.3f %.3f %.3f RG %.2f w %s%.2f %.2f m %.2f %.2f l S" % (
            r, g, b, width, dash_cmd, x1, PAGE_H - y1, x2, PAGE_H - y2))

    def paragraph(self, x, y, text, width, size=10, bold=False, colour="#191919", leading=1.35) -> float:
        """Draw wrapped text; returns the y below the last line."""
        for line in wrap(text, size, width, bold):
            self.text(x, y + size, line, size, bold, colour)
            y += size * leading
        return y

    # ---- output -------------------------------------------------------------------
    def build(self) -> bytes:
        objects: list[bytes] = []

        def add(obj: bytes) -> int:
            objects.append(obj)
            return len(objects)

        catalog = add(b"")   # filled in below
        pages = add(b"")
        font1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        font2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        page_ids = []
        for ops in self.pages:
            stream = zlib.compress(b"\n".join(ops))
            content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream) + stream + b"\nendstream")
            page_ids.append(add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R "
                b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> >>" % (
                    pages, PAGE_W, PAGE_H, content, font1, font2)))
        objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages
        objects[pages - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
            b" ".join(b"%d 0 R" % p for p in page_ids), len(page_ids))
        info = add(b"<< /Title (" + _escape(self.title) + b") /Producer (FloodGuard AI) /CreationDate (D:"
                   + time.strftime("%Y%m%d%H%M%S").encode() + b") >>")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for number, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        for offset in offsets:
            out += b"%010d 00000 n \n" % offset
        out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
            len(objects) + 1, catalog, info, xref)
        return bytes(out)


# =====================================================================================
# The FloodGuard report
# =====================================================================================
GREY, MUTED, INK, LINE = "#f2f4f7", "#5d6573", "#191919", "#e1e5eb"
ACCENT = "#257de0"
LEVEL_COLOURS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#f18a59", "severe": "#dc3c3d"}


class _Cursor:
    def __init__(self, pdf: PDF):
        self.pdf = pdf
        self.y = MARGIN

    def need(self, height: float) -> None:
        if self.y + height > PAGE_H - MARGIN - 20:
            self.pdf.new_page()
            self.y = MARGIN

    def heading(self, text: str) -> None:
        self.need(40)
        self.y += 10
        self.pdf.text(MARGIN, self.y + 12, text, 13, bold=True, colour=INK)
        self.y += 20
        self.pdf.line(MARGIN, self.y, PAGE_W - MARGIN, self.y, LINE)
        self.y += 10


def _day(d: str) -> str:
    try:
        return datetime.strptime(d, "%Y-%m-%d").strftime("%a %d %b")
    except ValueError:
        return d


def build_report(location: dict, analysis: dict, shelters: list | None = None,
                 generated_by: str | None = None, ml_forecast: dict | None = None) -> bytes:
    a, m = analysis, analysis["metrics"]
    pdf = PDF(f"FloodGuard AI report - {location['name']}")
    c = _Cursor(pdf)
    content_w = PAGE_W - 2 * MARGIN

    # ---- header band ----
    pdf.rect(0, 0, PAGE_W, 86, fill="#0e1015")
    pdf.text(MARGIN, 36, "FloodGuard AI", 18, bold=True, colour="#ffffff")
    pdf.text(MARGIN, 56, "Flood risk report", 11, colour="#9aa3b2")
    place = ", ".join(p for p in (location.get("name"), location.get("admin1"), location.get("country")) if p)
    pdf.text(PAGE_W - MARGIN, 36, place, 12, bold=True, colour="#ffffff", align="right")
    stamp = datetime.now().strftime("%d %b %Y, %H:%M")
    pdf.text(PAGE_W - MARGIN, 56, f"Generated {stamp}" + (f" by {generated_by}" if generated_by else ""),
             9, colour="#9aa3b2", align="right")
    c.y = 108

    # ---- risk summary ----
    colour = LEVEL_COLOURS.get(a["level"], ACCENT)
    pdf.rect(MARGIN, c.y, 120, 96, fill=GREY)
    pdf.text(MARGIN + 60, c.y + 50, str(a["score"]), 40, bold=True, colour=INK, align="center")
    pdf.text(MARGIN + 60, c.y + 68, "risk score / 100", 8, colour=MUTED, align="center")
    pdf.rect(MARGIN + 22, c.y + 76, 76, 14, fill=colour)
    pdf.text(MARGIN + 60, c.y + 86.5, f"{a['level_label'].upper()} RISK", 8, bold=True, colour="#10131a", align="center")
    x = MARGIN + 138
    y = pdf.paragraph(x, c.y + 4, a["headline"], content_w - 138, 12, bold=True)
    y = pdf.paragraph(x, y + 4, f"Confidence: {a['confidence']}. Coordinates {location['lat']:.4f}, "
                      f"{location['lon']:.4f}" + (f", elevation {m['elevation']:.0f} m." if m.get("elevation") is not None else "."),
                      content_w - 138, 9, colour=MUTED)
    if a.get("zones"):
        names = ", ".join(f"{z['name']} ({z['kind_label']})" for z in a["zones"])
        pdf.paragraph(x, y + 2, f"Inside mapped zone(s): {names}.", content_w - 138, 9, colour=MUTED)
    c.y += 110

    # ---- key numbers ----
    c.heading("Key numbers")
    rp = m.get("return_period")
    tiles = [
        ("Rain next 24 h", f"{m['rain_24h']:.1f} mm"),
        ("Rain next 72 h", f"{m['rain_72h']:.1f} mm"),
        ("Rain past 7 days", f"{m['rain_past_7d']:.1f} mm"),
        ("Soil moisture", "n/a" if m.get("soil_moisture") is None else f"{m['soil_moisture'] * 100:.0f}%"),
        ("River peak (7 d)", "no major river" if not m.get("river_significant") else f"{m['river_peak']:,.0f} m3/s"),
        ("Return period", "n/a" if rp is None else ("<2 years" if rp < 2 else f"~{rp:.0f} years")),
    ]
    tile_w = (content_w - 5 * 8) / 6
    for i, (label, value) in enumerate(tiles):
        tx = MARGIN + i * (tile_w + 8)
        pdf.rect(tx, c.y, tile_w, 44, fill=GREY)
        pdf.text(tx + 8, c.y + 15, label, 7.5, colour=MUTED)
        pdf.text(tx + 8, c.y + 33, value, 11 if len(value) < 12 else 8.5, bold=True)
    c.y += 56

    # ---- drivers ----
    c.heading("Why this score")
    for f in a["factors"]:
        c.need(26)
        pdf.text(MARGIN, c.y + 10, f["label"], 9.5, bold=True)
        pdf.text(MARGIN + 170, c.y + 10, f["value_text"], 9, colour=MUTED)
        pdf.text(PAGE_W - MARGIN, c.y + 10,
                 "n/a" if not f["available"] else f"{f['contribution']:+.1f} pts", 9.5, bold=True, align="right")
        bar_x, bar_w = MARGIN + 250, content_w - 250 - 60
        pdf.rect(bar_x, c.y + 3, bar_w, 6, fill="#e8ebf0")
        if f["available"] and f.get("sub"):
            pdf.rect(bar_x, c.y + 3, max(1.5, bar_w * min(1.0, f["sub"])), 6, fill=ACCENT)
        c.y += 15
        c.y = pdf.paragraph(MARGIN, c.y - 2, f["detail"], content_w, 8, colour=MUTED, leading=1.25) + 4

    # ---- outlook table + rain chart ----
    c.heading("7-day outlook")
    cols = [("Day", 0), ("Risk", 90), ("Level", 130), ("Rain (mm)", 210), ("Chance", 280), ("River (m3/s)", 340),
            ("Temp (C)", 430)]
    c.need(20 + 16 * len(a["timeline"]))
    for label, dx in cols:
        pdf.text(MARGIN + dx, c.y + 10, label, 8.5, bold=True, colour=MUTED)
    c.y += 16
    for d in a["timeline"]:
        pdf.line(MARGIN, c.y, PAGE_W - MARGIN, c.y, LINE, 0.5)
        values = [_day(d["date"]), str(d["score"]), d["level_label"], f"{d['rain']:.1f}",
                  "-" if d.get("prob") is None else f"{d['prob']}%",
                  "-" if d.get("discharge") is None else f"{d['discharge']:,.0f}",
                  "-" if d.get("tmax") is None else f"{d['tmax']:.0f} / {d['tmin']:.0f}"]
        for (label, dx), value in zip(cols, values):
            if label == "Level":
                pdf.rect(MARGIN + dx, c.y + 4, 7, 7, fill=LEVEL_COLOURS.get(d["level"], ACCENT))
                pdf.text(MARGIN + dx + 11, c.y + 11, value, 9)
            else:
                pdf.text(MARGIN + dx, c.y + 11, value, 9)
        c.y += 16
    c.y += 8

    daily = a["series"]["daily"]
    rains = daily["rain"]
    if rains:
        c.need(150)
        pdf.text(MARGIN, c.y + 10, "Daily rainfall (mm): grey = measured, blue = forecast", 9, bold=True)
        c.y += 18
        chart_h, chart_w = 100, content_w
        top = max(max(rains), 10)
        pdf.line(MARGIN, c.y + chart_h, MARGIN + chart_w, c.y + chart_h, "#9aa3b2")
        for frac in (0.5, 1.0):
            gy = c.y + chart_h - chart_h * frac
            pdf.line(MARGIN, gy, MARGIN + chart_w, gy, LINE, 0.5, dash=(2, 2))
            pdf.text(MARGIN + chart_w, gy - 2, f"{top * frac:.0f}", 7, colour=MUTED, align="right")
        slot = chart_w / len(rains)
        for i, value in enumerate(rains):
            h = chart_h * value / top
            fill = "#b9c1cc" if i < daily["today_index"] else ACCENT
            if h > 0:
                pdf.rect(MARGIN + i * slot + slot * 0.15, c.y + chart_h - h, slot * 0.7, h, fill=fill)
            if i % 2 == 0:
                pdf.text(MARGIN + i * slot + slot / 2, c.y + chart_h + 11, _day(daily["dates"][i])[:6], 6.5,
                         colour=MUTED, align="center")
        c.y += chart_h + 24

    # ---- ML forecast ----
    if ml_forecast:
        c.heading("FloodGuard river model (machine learning)")
        values = ", ".join(f"{_day(d)[:6]}: {q:,.0f}" for d, q in zip(ml_forecast["dates"], ml_forecast["q"]))
        c.y = pdf.paragraph(MARGIN, c.y, f"Forecast river flow (m3/s): {values}.", content_w, 9)
        skill = ml_forecast.get("skill_3d")
        if skill is not None:
            c.y = pdf.paragraph(MARGIN, c.y + 2, f"In backtesting on the last two years, the 3-day forecast was "
                                f"{skill * 100:.0f}% more accurate than assuming the river stays the same.",
                                content_w, 8.5, colour=MUTED)
        c.y += 6

    # ---- actions ----
    c.heading("What to do now")
    for i, action in enumerate(a["actions"], start=1):
        c.need(30)
        pdf.rect(MARGIN, c.y + 1, 14, 14, fill="#e3eefc")
        pdf.text(MARGIN + 7, c.y + 11, str(i), 8, bold=True, colour=ACCENT, align="center")
        c.y = pdf.paragraph(MARGIN + 22, c.y, action, content_w - 22, 9.5) + 4

    # ---- shelters ----
    if shelters:
        c.heading("Nearest evacuation shelters")
        for s in shelters:
            c.need(34)
            pdf.text(MARGIN, c.y + 11, s["name"], 10, bold=True)
            pdf.text(PAGE_W - MARGIN, c.y + 11, f"{s['distance_km']:.1f} km {s['compass']}  (~{s['walk_minutes']} min walk)",
                     9, align="right")
            extra = " | ".join(p for p in (s.get("address"), f"capacity {s['capacity']}" if s.get("capacity") else "",
                                           s.get("contact")) if p)
            if extra:
                pdf.text(MARGIN, c.y + 24, extra, 8.5, colour=MUTED)
            c.y += 32

    # ---- footer on every page ----
    total = len(pdf.pages)
    for n in range(total):
        pdf.current = n
        pdf.line(MARGIN, PAGE_H - 34, PAGE_W - MARGIN, PAGE_H - 34, LINE, 0.5)
        pdf.text(MARGIN, PAGE_H - 22, "Data: Open-Meteo, GloFAS (Copernicus), ERA5. FloodGuard AI is a decision-support "
                 "tool, not an official warning. Follow IMD / NDMA advisories.", 7, colour=MUTED)
        pdf.text(PAGE_W - MARGIN, PAGE_H - 22, f"Page {n + 1} of {total}", 7, colour=MUTED, align="right")
    return pdf.build()


# ============================================================================
# ACCOUNTS, ROLES & SESSIONS
# ============================================================================

ROLES = ("viewer", "operator", "admin")
ROLE_RANK = {role: i for i, role in enumerate(ROLES)}
ROLE_LABELS = {"viewer": "Viewer", "operator": "Operator", "admin": "Administrator"}
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
SESSION_HOURS = 12
CSRF_HEADER = "X-Requested-With"
CSRF_VALUE = "FloodGuard"


class AuthError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 128:
        raise AuthError("Password is too long (maximum 128 characters).")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise AuthError("Password must contain at least one letter and one number.")


def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("User name must be 3–32 characters: letters, numbers, dot, dash or underscore.")
    return username


class LoginLimiter:
    """Allow `limit` failed attempts per key in `window` seconds, then lock the key out."""

    def __init__(self, limit: int = 5, window: float = 300.0):
        self.limit = limit
        self.window = window
        self._fails: dict[str, deque] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str) -> deque:
        q = self._fails.setdefault(key, deque())
        cutoff = time.time() - self.window
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def retry_after(self, *keys: str) -> int:
        """Seconds until the caller may try again (0 = allowed now)."""
        with self._lock:
            wait = 0.0
            for key in keys:
                q = self._recent(key)
                if len(q) >= self.limit:
                    wait = max(wait, q[0] + self.window - time.time())
            return int(wait + 0.999)

    def fail(self, *keys: str) -> None:
        with self._lock:
            for key in keys:
                self._recent(key).append(time.time())

    def reset(self, *keys: str) -> None:
        with self._lock:
            for key in keys:
                self._fails.pop(key, None)


def load_secret_key(path: Path) -> bytes:
    """Persistent random key used to sign session cookies."""
    env = os.environ.get("FLOODGUARD_SECRET_KEY", "").strip()
    if env:
        return env.encode("utf-8")
    path = Path(path)
    try:
        data = path.read_bytes().strip()
        if len(data) >= 32:
            return data
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    data = secrets.token_hex(32).encode("ascii")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return data


class AuthManager:
    def __init__(self, store):
        self.store = store
        self.limiter = LoginLimiter()

    # ---- flask wiring ------------------------------------------------------
    def init_app(self, app, secret_path: Path) -> None:
        app.secret_key = load_secret_key(secret_path)
        app.config.update(
            SESSION_COOKIE_HTTPONLY=True,
            SESSION_COOKIE_SAMESITE="Lax",
            SESSION_COOKIE_NAME="floodguard_session",
            PERMANENT_SESSION_LIFETIME=timedelta(hours=SESSION_HOURS),
        )

        @app.before_request
        def csrf_guard():
            # Browsers never add custom headers to cross-site form posts, so requiring one
            # on every state-changing API call blocks CSRF without tokens.
            if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.path.startswith("/api/"):
                if request.headers.get(CSRF_HEADER) != CSRF_VALUE:
                    return jsonify({"error": "Missing request header. Reload the page and try again."}), 403
            return None

    # ---- users -------------------------------------------------------------
    def needs_setup(self) -> bool:
        return self.store.count_users() == 0

    @staticmethod
    def public_user(user: dict | None) -> dict | None:
        if not user:
            return None
        return {k: user[k] for k in ("id", "username", "role", "active", "created_at", "last_login")} | {
            "role_label": ROLE_LABELS.get(user["role"], user["role"])}

    def create_user(self, username: str, password: str, role: str) -> dict:
        username = validate_username(username)
        if role not in ROLES:
            raise AuthError("Unknown role.")
        validate_password(password)
        if self.store.get_user_by_name(username):
            raise AuthError("That user name is already taken.")
        return self.store.add_user(username, generate_password_hash(password), role)

    def authenticate(self, username: str, password: str, ip: str) -> dict:
        username = (username or "").strip()
        keys = (f"user:{username.lower()}", f"ip:{ip}")
        wait = self.limiter.retry_after(*keys)
        if wait:
            raise AuthError(f"Too many failed attempts. Try again in {max(1, wait // 60 or 1)} minute(s).", 429)
        user = self.store.get_user_by_name(username) if username else None
        # check a hash even for unknown users so timing does not reveal valid names
        stored = user["password_hash"] if user else generate_password_hash("dummy-password-1")
        ok = check_password_hash(stored, password or "")
        if not user or not ok:
            self.limiter.fail(*keys)
            self.store.add_audit(username or None, "login_failed", "wrong user name or password", ip)
            raise AuthError("Wrong user name or password.", 401)
        if not user["active"]:
            self.store.add_audit(username, "login_failed", "account disabled", ip)
            raise AuthError("This account is disabled. Ask an administrator.", 403)
        self.limiter.reset(keys[0])
        self.store.update_user(user["id"], last_login=time.time())
        return self.store.get_user(user["id"])

    def _admin_guard(self, user_id: int, new_role: str | None = None, deactivate: bool = False, delete: bool = False):
        """Never leave the system without an active administrator."""
        user = self.store.get_user(user_id)
        if user is None:
            raise AuthError("User not found.", 404)
        losing_admin = user["role"] == "admin" and user["active"] and (
            delete or deactivate or (new_role is not None and new_role != "admin"))
        if losing_admin and self.store.count_users(role="admin", active_only=True) <= 1:
            raise AuthError("This is the last active administrator. Make someone else an administrator first.")
        return user

    def set_role(self, user_id: int, role: str) -> dict:
        if role not in ROLES:
            raise AuthError("Unknown role.")
        self._admin_guard(user_id, new_role=role)
        self.store.update_user(user_id, role=role)
        return self.store.get_user(user_id)

    def set_active(self, user_id: int, active: bool) -> dict:
        self._admin_guard(user_id, deactivate=not active)
        self.store.update_user(user_id, active=int(bool(active)), bump_epoch=not active)
        return self.store.get_user(user_id)

    def reset_password(self, user_id: int, new_password: str) -> None:
        if self.store.get_user(user_id) is None:
            raise AuthError("User not found.", 404)
        validate_password(new_password)
        self.store.update_user(user_id, password_hash=generate_password_hash(new_password), bump_epoch=True)

    def change_password(self, user_id: int, old_password: str, new_password: str) -> None:
        user = self.store.get_user(user_id)
        if user is None or not check_password_hash(user["password_hash"], old_password or ""):
            raise AuthError("Your current password is not correct.")
        if old_password == new_password:
            raise AuthError("The new password must be different.")
        self.reset_password(user_id, new_password)

    def delete_user(self, user_id: int) -> None:
        self._admin_guard(user_id, delete=True)
        self.store.delete_user(user_id)

    # ---- sessions ----------------------------------------------------------
    def login(self, user: dict) -> None:
        session.clear()
        session.permanent = True
        session["uid"] = user["id"]
        session["epoch"] = user["session_epoch"]

    @staticmethod
    def logout() -> None:
        session.clear()

    def current_user(self) -> dict | None:
        uid = session.get("uid")
        if uid is None:
            return None
        user = self.store.get_user(uid)
        if not user or not user["active"] or user["session_epoch"] != session.get("epoch"):
            session.clear()
            return None
        return user

    def refresh_session(self) -> None:
        """After the user changes their own password, keep this browser signed in."""
        user = self.current_user() or (self.store.get_user(session.get("uid")) if session.get("uid") else None)
        if user:
            session["epoch"] = user["session_epoch"]

    # ---- audit -------------------------------------------------------------
    def audit(self, action: str, detail: str = "", username: str | None = None) -> None:
        if username is None:
            user = self.current_user()
            username = user["username"] if user else None
        self.store.add_audit(username, action, detail, request.remote_addr or "")

    # ---- decorators --------------------------------------------------------
    def require(self, role: str = "viewer"):
        """Protect an API route: 401 when signed out, 403 when the role is too low."""
        needed = ROLE_RANK[role]

        def decorator(view):
            @functools.wraps(view)
            def wrapper(*args, **kwargs):
                user = self.current_user()
                if user is None:
                    return jsonify({"error": "Please sign in.", "login": True}), 401
                if ROLE_RANK.get(user["role"], -1) < needed:
                    return jsonify({"error": f"This needs the {ROLE_LABELS[role]} role."}), 403
                return view(*args, **kwargs)
            return wrapper
        return decorator

    def page(self, view):
        """Protect an HTML page: send signed-out visitors to the login (or first-run) page."""
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            if self.needs_setup():
                return redirect("/setup")
            if self.current_user() is None:
                return redirect("/login")
            return view(*args, **kwargs)
        return wrapper


# ============================================================================
# AI BRIEFING (Ollama, with rule-based fallback)
# ============================================================================

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (Devanagari script)", "ta": "Tamil (Tamil script)"}

PROMPT = """You are FloodGuard AI, a flood-safety assistant. Write a short briefing for residents of {place}.

Facts (use only these numbers, do not invent any):
{facts}

Write 4 to 6 short sentences in plain {language}:
1. The overall flood risk and the main reason.
2. When the worst day is expected.
3. Two or three specific things people should do now.
No headings, no bullet points, no markdown."""


def _facts(analysis: dict) -> dict:
    m = analysis["metrics"]
    peak = analysis.get("peak_day") or {}
    return {
        "risk_level": analysis["level_label"],
        "risk_score_out_of_100": analysis["score"],
        "headline": analysis["headline"],
        "rain_next_24h_mm": m["rain_24h"],
        "rain_next_72h_mm": m["rain_72h"],
        "rain_past_7_days_mm": m["rain_past_7d"],
        "heaviest_day": m["max_daily_date"],
        "heaviest_day_rain_mm": m["max_daily"],
        "soil_moisture_percent": None if m["soil_moisture"] is None else round(m["soil_moisture"] * 100),
        "river_peak_m3s": m["river_peak"],
        "river_return_period_years": m["return_period"],
        "elevation_m": m["elevation"],
        "worst_day_in_7_day_outlook": peak.get("date"),
        "worst_day_level": peak.get("level_label"),
        "recommended_actions": analysis["actions"],
    }


def rule_based(place: str, analysis: dict, lang: str = "en") -> str:
    m = analysis["metrics"]
    peak = analysis.get("peak_day") or {}
    parts = [f"{place}: {analysis['headline']}"]
    if m["rain_72h"] >= 1:
        parts.append(f"About {m['rain_72h']:.0f} mm of rain is forecast over the next 72 hours, "
                     f"after {m['rain_past_7d']:.0f} mm in the past week.")
    else:
        parts.append(f"Little or no rain is forecast for the next 72 hours (past week: {m['rain_past_7d']:.0f} mm).")
    if m.get("river_peak") is not None and m.get("return_period"):
        parts.append(f"The nearby river is forecast to peak at {m['river_peak']:.0f} m³/s, "
                     f"roughly a {m['return_period']:.0f}-year flood level.")
    if peak and peak.get("level") not in (None, "low"):
        parts.append(f"The riskiest day in the outlook is {peak['date']} ({peak['level_label'].lower()} risk).")
    actions = localized_actions(analysis["level"], lang)[:2]
    label = {"hi": "क्या करें:", "ta": "என்ன செய்ய வேண்டும்:"}.get(lang, "What to do:")
    parts.append(label + " " + " ".join(actions))
    return " ".join(parts)


def make_briefing(place: str, analysis: dict, settings, lang: str = "en") -> dict:
    if settings.get("use_ai_briefing"):
        url = settings.get("ollama_url").rstrip("/") + "/api/generate"
        body = json.dumps({
            "model": settings.get("ollama_model"),
            "prompt": PROMPT.format(place=place, facts=json.dumps(_facts(analysis), indent=1, ensure_ascii=False),
                                   language=LANGUAGE_NAMES.get(lang, "English")),
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 300},
        }).encode("utf-8")
        try:
            request = Request(url, data=body, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=60) as response:
                text = (json.loads(response.read().decode("utf-8")).get("response") or "").strip()
            if text:
                return {"text": text, "source": f"AI ({settings.get('ollama_model')} via Ollama)"}
        except (URLError, OSError, ValueError):
            pass  # Ollama not running or model missing: fall back quietly
    return {"text": rule_based(place, analysis, lang), "source": "FloodGuard rules"}


# ============================================================================
# TELEGRAM BOT
# ============================================================================

API = "https://api.telegram.org/bot{token}/{method}"
MAX_MESSAGE = 4000


class TelegramNotifier:
    def __init__(self, settings, store, status_provider=None):
        self.settings = settings
        self.store = store
        self.status_provider = status_provider  # callable -> str for /status
        self.username = None
        self.last_error = None
        self._token_seen = None
        self._outbox: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        for target, name in ((self._poll_loop, "tg-poll"), (self._send_loop, "tg-send")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()

    @property
    def token(self) -> str:
        return self.settings.get("telegram_bot_token") or ""

    def status(self) -> dict:
        return {
            "enabled": bool(self.token),
            "connected": bool(self.token and self.username),
            "username": self.username,
            "link": f"https://t.me/{self.username}" if self.username else None,
            "subscribers": len(self.store.subscribers()),
            "error": self.last_error,
        }

    # ---- API ---------------------------------------------------------------
    def _api(self, method: str, params: dict | None = None, timeout: float = 15):
        token = self.token
        if not token:
            raise RuntimeError("Telegram is not configured")
        data = urlencode(params or {}).encode("utf-8")
        request = Request(API.format(token=token, method=method), data=data)
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode("utf-8"))
            except (ValueError, OSError):
                raise RuntimeError(f"Telegram HTTP {exc.code}") from exc
        if not payload.get("ok"):
            raise RuntimeError(payload.get("description") or "Telegram request failed")
        return payload.get("result")

    # ---- receiving ---------------------------------------------------------
    def _poll_loop(self) -> None:
        offset = None
        while not self._stop.is_set():
            token = self.token
            if not token:
                self.username, self._token_seen = None, None
                self._stop.wait(5)
                continue
            if token != self._token_seen:
                try:
                    self.username = self._api("getMe")["username"]
                    self._token_seen, self.last_error, offset = token, None, None
                    print(f"[telegram] connected as @{self.username}")
                except (RuntimeError, URLError, OSError, KeyError, TypeError) as exc:
                    self.username, self.last_error = None, str(exc)
                    self._stop.wait(30)
                    continue
            try:
                params = {"timeout": 25, "allowed_updates": json.dumps(["message"])}
                if offset is not None:
                    params["offset"] = offset
                updates = self._api("getUpdates", params, timeout=35) or []
                self.last_error = None
            except (RuntimeError, URLError, OSError) as exc:
                self.last_error = str(exc)
                self._stop.wait(10)
                continue
            for update in updates:
                offset = update["update_id"] + 1
                try:
                    self._handle(update.get("message") or {})
                except Exception as exc:  # one bad message must not stop polling
                    print(f"[telegram] could not handle update: {exc}")

    def _handle(self, message: dict) -> None:
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        text = (message.get("text") or "").strip().split("@")[0].lower()
        if chat_id is None or chat.get("type") not in ("private", "group", "supergroup"):
            return
        name = chat.get("first_name") or chat.get("title") or ""
        if text.startswith("/start"):
            new = self.store.add_subscriber(chat_id, name)
            self.send(chat_id, ("You are now subscribed to FloodGuard AI flood warnings." if new
                                else "You are already subscribed.")
                      + "\n\n/status - current flood risk\n/stop - unsubscribe")
        elif text.startswith("/stop"):
            self.store.remove_subscriber(chat_id)
            self.send(chat_id, "Unsubscribed. Send /start to subscribe again.")
        elif text.startswith("/status"):
            summary = self.status_provider() if self.status_provider else "No data yet."
            self.send(chat_id, summary)
        else:
            self.send(chat_id, "Commands: /status, /start, /stop")

    # ---- sending -----------------------------------------------------------
    def send(self, chat_id: int, text: str) -> None:
        try:
            self._outbox.put_nowait((chat_id, text[:MAX_MESSAGE]))
        except queue.Full:
            print("[telegram] outbox full, message dropped")

    def broadcast(self, text: str) -> int:
        if not self.token:
            return 0
        chats = self.store.subscribers()
        for chat_id in chats:
            self.send(chat_id, text)
        return len(chats)

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            try:
                chat_id, text = self._outbox.get(timeout=1)
            except queue.Empty:
                continue
            for attempt in range(3):
                try:
                    self._api("sendMessage", {"chat_id": chat_id, "text": text,
                                              "disable_web_page_preview": "true"})
                    break
                except RuntimeError as exc:
                    if "blocked" in str(exc).lower() or "chat not found" in str(exc).lower():
                        self.store.remove_subscriber(chat_id)
                        break
                    self.last_error = str(exc)
                except (URLError, OSError) as exc:
                    self.last_error = str(exc)
                time.sleep(2 * (attempt + 1))
            time.sleep(0.05)  # stay well under Telegram's 30 msg/s limit


# ============================================================================
# ALERT CHANNELS (Telegram, email, SMS)
# ============================================================================

TWILIO_URL = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
SMS_LIMIT = 600  # characters; Twilio splits long texts into several billed segments


def split_list(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").replace(";", ",").split(",") if part.strip()]


class Channel:
    name = "channel"

    def __init__(self, settings):
        self.settings = settings
        self.sent = 0
        self.last_error = None
        self.last_sent = None

    def enabled(self) -> bool:
        raise NotImplementedError

    def send(self, title: str, text: str) -> None:
        raise NotImplementedError

    def status(self) -> dict:
        return {"enabled": self.enabled(), "sent": self.sent, "last_error": self.last_error,
                "last_sent": self.last_sent}


class EmailChannel(Channel):
    name = "email"

    def enabled(self) -> bool:
        s = self.settings
        return bool(s.get("email_enabled") and s.get("smtp_host") and split_list(s.get("smtp_to")))

    def send(self, title: str, text: str) -> None:
        s = self.settings
        msg = EmailMessage()
        msg["Subject"] = f"[FloodGuard AI] {title}"
        msg["From"] = s.get("smtp_from") or s.get("smtp_user") or "floodguard@localhost"
        msg["To"] = ", ".join(split_list(s.get("smtp_to")))
        msg.set_content(text + "\n\n--\nSent by FloodGuard AI. This is not an official warning service.")
        host, port = s.get("smtp_host"), int(s.get("smtp_port") or 587)
        security = s.get("smtp_security") or "starttls"
        context = ssl.create_default_context()
        if security == "ssl":
            server = smtplib.SMTP_SSL(host, port, timeout=20, context=context)
        else:
            server = smtplib.SMTP(host, port, timeout=20)
        try:
            if security == "starttls":
                server.starttls(context=context)
            if s.get("smtp_user"):
                server.login(s.get("smtp_user"), s.get("smtp_password") or "")
            server.send_message(msg)
        finally:
            try:
                server.quit()
            except (smtplib.SMTPException, OSError):
                pass


class SmsChannel(Channel):
    name = "sms"

    def enabled(self) -> bool:
        s = self.settings
        return bool(s.get("sms_enabled") and s.get("twilio_sid") and s.get("twilio_token")
                    and s.get("twilio_from") and split_list(s.get("sms_to")))

    def send(self, title: str, text: str) -> None:
        s = self.settings
        body = f"FloodGuard: {title}. {text}"
        if len(body) > SMS_LIMIT:
            body = body[:SMS_LIMIT - 1] + "…"
        auth = base64.b64encode(f"{s.get('twilio_sid')}:{s.get('twilio_token')}".encode()).decode()
        errors = []
        for number in split_list(s.get("sms_to")):
            request = Request(
                TWILIO_URL.format(sid=s.get("twilio_sid")),
                data=urlencode({"To": number, "From": s.get("twilio_from"), "Body": body}).encode(),
                headers={"Authorization": f"Basic {auth}"},
            )
            try:
                with urlopen(request, timeout=20) as response:
                    response.read()
            except HTTPError as exc:
                try:
                    detail = json.loads(exc.read().decode()).get("message")
                except (ValueError, OSError):
                    detail = None
                errors.append(f"{number}: {detail or f'HTTP {exc.code}'}")
            except (URLError, OSError) as exc:
                errors.append(f"{number}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))


class TelegramChannel(Channel):
    """Adapter so the Telegram notifier works like the other channels."""
    name = "telegram"

    def __init__(self, settings, notifier):
        super().__init__(settings)
        self.notifier = notifier

    def enabled(self) -> bool:
        return bool(self.notifier and self.notifier.token)

    def send(self, title: str, text: str) -> None:
        count = self.notifier.broadcast(text)
        if count == 0:
            raise RuntimeError("No Telegram subscribers yet.")

    def status(self) -> dict:
        return {**super().status(), **(self.notifier.status() if self.notifier else {})}


class AlertDispatcher:
    """Fans every alert out to all enabled channels on a background thread."""

    def __init__(self, channels: list[Channel]):
        self.channels = {c.name: c for c in channels}
        self._queue: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="alerts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def broadcast(self, text: str, title: str | None = None, only=None) -> int:
        """Queue an alert; returns how many channels will receive it.
        `only` limits delivery to one channel name or a list of names."""
        if isinstance(only, str):
            only = (only,)
        targets = [c for c in self.channels.values() if c.enabled() and (only is None or c.name in only)]
        for channel in targets:
            try:
                self._queue.put_nowait((channel, title or text.splitlines()[0][:80], text))
            except queue.Full:
                print("[alerts] queue full, alert dropped")
        return len(targets)

    def send_now(self, name: str, title: str, text: str) -> None:
        """Synchronous send for the 'Send test' buttons: raises on failure."""
        channel = self.channels.get(name)
        if channel is None:
            raise RuntimeError("Unknown channel.")
        if not channel.enabled():
            raise RuntimeError(f"{name.capitalize()} alerts are not set up or not switched on.")
        self._deliver(channel, title, text, raise_errors=True)

    def _deliver(self, channel: Channel, title: str, text: str, raise_errors: bool = False) -> None:
        try:
            channel.send(title, text)
            channel.sent += 1
            channel.last_sent = time.time()
            channel.last_error = None
        except Exception as exc:
            channel.last_error = str(exc)
            print(f"[alerts] {channel.name} failed: {exc}")
            if raise_errors:
                raise RuntimeError(f"{channel.name.capitalize()} failed: {exc}") from exc

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                channel, title, text = self._queue.get(timeout=1)
            except queue.Empty:
                continue
            for attempt in range(2):
                self._deliver(channel, title, text)
                if channel.last_error is None:
                    break
                time.sleep(5)

    def status(self) -> dict:
        return {name: channel.status() for name, channel in self.channels.items()}


# ============================================================================
# MONITORING SERVICE
# ============================================================================

ANALYSIS_MAX_AGE = 10 * 60    # seconds before a cached analysis is refreshed
SNAPSHOT_EVERY = 20 * 60      # minimum gap between history points per place


def place_name(loc: dict) -> str:
    return ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p)


class FloodService:
    def __init__(self, store, settings, dispatcher=None, models=None, fetcher=None):
        self.store = store
        self.settings = settings
        self.dispatcher = dispatcher
        self.models = models
        self.fetch = fetcher or fetch_bundle
        self._cache: dict[int, tuple[float, dict, dict]] = {}   # id -> (time, raw analysis, bundle)
        self._briefings: dict[tuple, dict] = {}
        self._ml_cache: dict[tuple, dict | None] = {}
        self._lock = threading.Lock()
        self._alert_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.started_at = time.time()
        self.last_cycle = None
        self.next_cycle = None
        self.cycle_running = False
        self.last_error = None
        self.cycles = 0

    # ---- zones -------------------------------------------------------------
    def _zones(self) -> list:
        return self.store.list_zones() if self.settings.get("use_zones") else []

    def _adjust(self, lat: float, lon: float, raw: dict) -> dict:
        zones = self._zones()
        return apply_zones(raw, lat, lon, zones) if zones else raw

    def shelters_near(self, lat: float, lon: float, limit: int = 3) -> list:
        """Nearest open camps with live occupancy and supply status (distance order)."""
        grouped = self.store.resources_by_shelter()
        return [camp_summary(s, grouped.get(s["id"], []))
                for s in nearest_shelters(lat, lon, self.store.list_shelters(active_only=True), limit=limit)]

    def zones_payload(self) -> list:
        return [describe_zone(z) for z in self.store.list_zones()]

    # ---- relief: camps, SOS, emergency alerts --------------------------------
    def camps_near(self, lat: float, lon: float, limit: int = 5, max_km: float = 100.0) -> list:
        return locate_camps(lat, lon, self.store.list_shelters(active_only=True),
                            self.store.resources_by_shelter(), limit=limit, max_km=max_km)

    def sos_view(self, sos: dict, zones: list | None = None, camps: list | None = None) -> dict:
        """SOS record + triage + nearest camp, for the coordinators' queue."""
        zones = self.zones_payload() if zones is None else zones
        nearest = locate_camps(sos["lat"], sos["lon"], camps if camps is not None else
                               self.store.list_shelters(active_only=True), {}, limit=1, include_full=False)
        view = {k: v for k, v in sos.items() if k not in ("token", "ip")}
        view["triage"] = triage(sos, zones)
        view["nearest_camp"] = ({"id": nearest[0]["id"], "name": nearest[0]["name"],
                                 "distance_km": nearest[0]["distance_km"], "compass": nearest[0]["compass"]}
                                if nearest else None)
        return view

    def sos_queue(self, statuses) -> list:
        zones = self.zones_payload()
        shelters = self.store.list_shelters(active_only=True)
        views = [self.sos_view(s, zones, shelters) for s in self.store.list_sos(statuses)]
        active_first = {"open": 0, "acknowledged": 1, "dispatched": 2}
        views.sort(key=lambda v: (active_first.get(v["status"], 3), -v["triage"]["score"], v["created_at"]))
        return views

    def notify_sos(self, sos_view: dict) -> int:
        """Tell coordinators about a new SOS. Email and SMS only: those go to the configured
        coordinator addresses, while Telegram reaches every public subscriber, and an SOS
        contains the reporter's phone number."""
        if not self.dispatcher:
            return 0
        try:
            return self.dispatcher.broadcast(sos_text(sos_view, sos_view.get("nearest_camp")),
                                             title=f"SOS {sos_view['reference']} ({sos_view['triage']['priority']})",
                                             only=("email", "sms"))
        except Exception as exc:
            print(f"[sos] notification failed: {exc}")
            return 0

    def send_emergency(self, alert: dict) -> int:
        if not self.dispatcher or not alert.get("channels"):
            return 0
        try:
            count = self.dispatcher.broadcast(emergency_text(alert),
                                              title=f"{EMERGENCY_LEVELS[alert['severity']][0]}: {alert['title']}",
                                              only=alert["channels"])
        except Exception as exc:
            print(f"[emergency] broadcast failed: {exc}")
            return 0
        self.store.set_emergency_delivered(alert["id"], count)
        return count

    def active_emergencies(self, lat: float | None = None, lon: float | None = None) -> list:
        return [a for a in self.store.list_emergencies(active_only=True) if alert_applies(a, lat, lon)]

    # ---- analysis ----------------------------------------------------------
    def _cached(self, location_id: int):
        with self._lock:
            return self._cache.get(location_id)

    def analyze_location(self, loc: dict, force: bool = False) -> dict:
        hit = self._cached(loc["id"])
        if hit and not force and time.time() - hit[0] < ANALYSIS_MAX_AGE:
            return self._adjust(loc["lat"], loc["lon"], hit[1])
        bundle = self.fetch(loc["lat"], loc["lon"])
        raw = analyze(bundle)
        with self._lock:
            self._cache[loc["id"]] = (time.time(), raw, bundle)
        result = self._adjust(loc["lat"], loc["lon"], raw)
        self._record(loc, result)
        return result

    def bundle_for(self, loc: dict) -> dict:
        hit = self._cached(loc["id"])
        if hit:
            return hit[2]
        self.analyze_location(loc)
        return self._cached(loc["id"])[2]

    def simulate(self, loc: dict, extra_rain_mm: float) -> dict:
        bundle = self.bundle_for(loc)
        return self._adjust(loc["lat"], loc["lon"], analyze(bundle, extra_rain_mm=extra_rain_mm))

    def analyze_point(self, lat: float, lon: float) -> dict:
        return self._adjust(lat, lon, analyze(self.fetch(lat, lon)))

    def forget(self, location_id: int) -> None:
        with self._lock:
            self._cache.pop(location_id, None)
            for key in [k for k in self._briefings if k[0] == location_id]:
                del self._briefings[key]
            for key in [k for k in self._ml_cache if k[0] == location_id]:
                del self._ml_cache[key]

    def briefing(self, loc: dict, refresh: bool = False, lang: str = "en") -> dict:
        analysis = self.analyze_location(loc)
        key = (loc["id"], analysis["generated_at"], analysis["score"], lang)
        with self._lock:
            cached = None if refresh else self._briefings.get(key)
        if cached:
            return cached
        result = make_briefing(place_name(loc), analysis, self.settings, lang=lang)
        result["generated_at"] = analysis["generated_at"]
        with self._lock:
            self._briefings[key] = result
        return result

    # ---- machine-learning river forecast ----------------------------------------
    def river_key(self, loc: dict) -> str | None:
        if not self.models:
            return None
        point = self.bundle_for(loc).get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        return self.models.key(point["lat"], point["lon"])

    def ml_forecast(self, loc: dict) -> dict | None:
        if not self.models or not self.settings.get("use_ml_forecast"):
            return None
        hit = self._cached(loc["id"])
        if not hit:
            return None
        _, raw, bundle = hit
        point = bundle.get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        key = self.models.key(point["lat"], point["lon"])
        cache_key = (loc["id"], raw["generated_at"], key)
        with self._lock:
            if cache_key in self._ml_cache:
                return self._ml_cache[cache_key]
        try:
            forecast = self.models.forecast(key, bundle.get("river"), bundle["weather"])
        except Exception as exc:  # a broken model must never break the dashboard
            print(f"[ml] forecast failed for {loc['name']}: {exc}")
            forecast = None
        with self._lock:
            self._ml_cache[cache_key] = forecast
        return forecast

    def train_model(self, loc: dict) -> dict:
        if not self.models:
            raise RuntimeError("Machine learning is not available.")
        point = self.bundle_for(loc).get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        with self._lock:
            for key in [k for k in self._ml_cache if k[0] == loc["id"]]:
                del self._ml_cache[key]
        return self.models.train_async(point["lat"], point["lon"], place=loc["name"])

    # ---- alerts + history -----------------------------------------------------
    def _record(self, loc: dict, result: dict) -> None:
        """Update status, add a history point, and raise or clear alerts."""
        with self._alert_lock:
            fresh = self.store.get_location(loc["id"])
            if fresh is None:  # deleted meanwhile
                return
            previous = fresh.get("last_level")
            self.store.update_status(loc["id"], result["score"], result["level"])
            last_snap = self.store.last_snapshot_time(loc["id"])
            if last_snap is None or time.time() - last_snap >= SNAPSHOT_EVERY:
                m = result["metrics"]
                self.store.add_snapshot(loc["id"], result["score"], result["level"],
                                        m["rain_24h"], m["rain_72h"], m["river_ratio"])
            self._check_alert(fresh, previous, result)

    def _check_alert(self, loc: dict, previous: str | None, result: dict):
        threshold = LEVEL_RANK[self.settings.get("alert_min_level")]
        rank = LEVEL_RANK[result["level"]]
        prev_rank = LEVEL_RANK.get(previous, -1)
        last = self.store.last_alert(loc["id"])
        place = place_name(loc)

        if rank >= threshold:
            cooldown = self.settings.get("alert_cooldown_hours") * 3600
            last_warning_active = last is not None and last["kind"] == "warning"
            escalated = rank > prev_rank or not last_warning_active or rank > LEVEL_RANK[last["level"]]
            cooled = last is None or time.time() - last["created_ts"] >= cooldown
            if escalated or cooled:
                title = f"{result['level_label']} flood risk: {loc['name']}"
                peak = result.get("peak_day") or {}
                message = (f"{result['headline']} Risk score {result['score']}/100. "
                           f"Rain next 24 h: {result['metrics']['rain_24h']:.0f} mm. "
                           + (f"Worst day: {peak.get('date')}. " if peak else "")
                           + result["actions"][0])
                alert = self.store.add_alert(loc["id"], "warning", result["level"], result["score"], title, message)
                shelters = self.shelters_near(loc["lat"], loc["lon"], limit=1)
                shelter_line = (f"\n\nNearest shelter: {shelters[0]['name']}, {shelters[0]['distance_km']:.1f} km "
                                f"{shelters[0]['compass']}." if shelters else "")
                self._notify(title, f"⚠️ FLOOD WARNING – {result['level_label'].upper()}\n📍 {place}\n\n{message}"
                             f"\n\nWhat to do:\n" + "\n".join(f"• {a}" for a in result["actions"][:3]) + shelter_line)
                print(f"[alert] {title} (score {result['score']})")
                return alert
        elif last is not None and last["kind"] == "warning" and prev_rank >= threshold:
            title = f"Risk eased: {loc['name']}"
            message = f"Flood risk has dropped to {result['level_label'].lower()} ({result['score']}/100)."
            self.store.add_alert(loc["id"], "all_clear", result["level"], result["score"], title, message)
            self._notify(title, f"✅ {title}\n📍 {place}\n\n{message}")
        return None

    def _notify(self, title: str, text: str) -> None:
        if self.dispatcher:
            try:
                self.dispatcher.broadcast(text, title=title)
            except Exception as exc:
                print(f"[alert] broadcast failed: {exc}")

    def status_text(self) -> str:
        locations = self.store.list_locations()
        lines = [emergency_text(a) + "\n" for a in self.active_emergencies()]
        if not locations:
            return "\n".join(lines + ["No places are being watched yet."])
        lines.append("FloodGuard AI – current flood risk")
        for loc in sorted(locations, key=lambda l: -(l["last_score"] or 0)):
            if loc["last_level"]:
                lines.append(f"• {loc['name']}: {loc['last_level'].title()} ({loc['last_score']}/100)")
            else:
                lines.append(f"• {loc['name']}: not checked yet")
        return "\n".join(lines)

    # ---- background loop -------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, name="monitor", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def trigger(self) -> None:
        self._wake.set()

    def run_cycle(self) -> dict:
        self.cycle_running = True
        checked, failed = 0, 0
        try:
            for loc in self.store.list_locations():
                if self._stop.is_set():
                    break
                try:
                    self.analyze_location(loc, force=True)
                    checked += 1
                except Exception as exc:
                    failed += 1
                    self.last_error = f"{loc['name']}: {exc}"
                    print(f"[monitor] {loc['name']} failed: {exc}")
            self.store.prune()
        finally:
            self.cycle_running = False
            self.last_cycle = time.time()
            self.cycles += 1
        if failed == 0:
            self.last_error = None
        return {"checked": checked, "failed": failed}

    def _loop(self) -> None:
        self._stop.wait(3)  # let the web server come up first
        while not self._stop.is_set():
            self.run_cycle()
            interval = self.settings.get("refresh_minutes") * 60
            self.next_cycle = time.time() + interval
            self._wake.wait(interval)
            self._wake.clear()


# ============================================================================
# SELF-TEST SUITE  (python "Flood guard.py" --test)
# ============================================================================

APP_FACTORY = None  # set by run_tests(); the API tests need the Flask app factory


# =====================================================================================
# Synthetic data
# =====================================================================================
def make_bundle(past_rain: float = 0.0, future_rain=(0, 0, 0, 0, 0, 0, 0), soil: float = 0.2,
                elevation: float = 50.0, river: bool = True, river_peak: float = 100.0, p90: float = 200.0,
                lat: float = 13.08, lon: float = 80.27) -> dict:
    today = date(2026, 6, 15)
    dates = [(today + timedelta(days=i - 7)).isoformat() for i in range(14)]
    daily_rain = [past_rain / 7] * 7 + list(future_rain)
    hourly_times, hourly_rain = [], []
    for i, d in enumerate(dates):
        for h in range(24):
            hourly_times.append(f"{d}T{h:02d}:00")
            hourly_rain.append(daily_rain[i] / 24)
    n_hours = len(hourly_times)
    weather = {
        "timezone": "Asia/Kolkata", "timezone_abbr": "IST", "utc_offset_seconds": 19800,
        "today": today.isoformat(), "now_index": 7 * 24, "current": {},
        "hourly": {
            "time": hourly_times,
            "precipitation": hourly_rain,
            "precipitation_probability": [80 if r > 0 else 5 for r in hourly_rain],
            "soil_moisture_3_to_9cm": [soil] * n_hours,
            "soil_moisture_9_to_27cm": [soil] * n_hours,
        },
        "daily": {
            "time": dates,
            "precipitation_sum": daily_rain,
            "precipitation_probability_max": [80 if r > 0 else 5 for r in daily_rain],
            "weather_code": [63 if r > 5 else 1 for r in daily_rain],
            "temperature_2m_max": [32] * 14,
            "temperature_2m_min": [25] * 14,
        },
        "model_elevation": elevation,
    }
    bundle = {"lat": lat, "lon": lon, "river_point": {"lat": lat, "lon": lon}, "weather": weather,
              "elevation": elevation, "river": None, "climatology": None}
    if river:
        rdates = [(today + timedelta(days=i - 7)).isoformat() for i in range(23)]
        flows = [river_peak * (0.6 + 0.4 * math.exp(-((i - 10) / 3) ** 2)) for i in range(23)]
        bundle["river"] = {"time": rdates, "river_discharge": flows,
                           "river_discharge_p25": [f * 0.9 for f in flows],
                           "river_discharge_p75": [f * 1.1 for f in flows],
                           "river_discharge_max": [f * 1.3 for f in flows]}
        bundle["climatology"] = {"p50": p90 / 3, "p90": p90, "p99": p90 * 2, "max": p90 * 3, "mean": p90 / 2.5,
                                 "annual_max": [p90 * k for k in (1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 1.5, 1.7, 1.9, 2.1)],
                                 "years": 10, "start": "2016-06-01", "end": "2026-06-14"}
    return bundle


class TempDirMixin:
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="floodguard-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# =====================================================================================
# Risk engine
# =====================================================================================
class RiskModelTests(unittest.TestCase):
    def test_ramp_interpolates_and_clamps(self):
        pts = [(0, 0), (10, 1)]
        self.assertEqual(ramp(-5, pts), 0)
        self.assertAlmostEqual(ramp(5, pts), 0.5)
        self.assertEqual(ramp(50, pts), 1)
        self.assertIsNone(ramp(None, pts))

    def test_level_boundaries(self):
        self.assertEqual(level_for(0)[0], "low")
        self.assertEqual(level_for(24)[0], "low")
        self.assertEqual(level_for(25)[0], "moderate")
        self.assertEqual(level_for(50)[0], "high")
        self.assertEqual(level_for(75)[0], "severe")
        self.assertEqual(level_for(100)[0], "severe")

    def test_dry_conditions_are_low(self):
        a = analyze(make_bundle())
        self.assertEqual(a["level"], "low")
        self.assertEqual(len(a["timeline"]), 7)
        self.assertIn("dry", a["headline"].lower())

    def test_extreme_rain_cannot_be_averaged_away(self):
        a = analyze(make_bundle(future_rain=(250, 0, 0, 0, 0, 0, 0), soil=0.15, elevation=400))
        self.assertGreaterEqual(a["score"], 75, "a 250 mm day must be at least severe")

    def test_wet_ground_amplifies_rain(self):
        dry = analyze(make_bundle(future_rain=(90, 20, 0, 0, 0, 0, 0), soil=0.12))
        wet = analyze(make_bundle(future_rain=(90, 20, 0, 0, 0, 0, 0), soil=0.45, past_rain=160))
        self.assertGreater(wet["score"], dry["score"] + 10)
        self.assertTrue(any(f["key"] == "compound" for f in wet["factors"]))

    def test_rare_river_peak_raises_risk(self):
        normal = analyze(make_bundle(river_peak=100, p90=200))
        flood = analyze(make_bundle(river_peak=900, p90=200))
        self.assertGreater(flood["score"], normal["score"])
        self.assertGreaterEqual(flood["metrics"]["return_period"], 2)

    def test_missing_river_redistributes_weight(self):
        a = analyze(make_bundle(river=False, future_rain=(70, 0, 0, 0, 0, 0, 0)))
        river = next(f for f in a["factors"] if f["key"] == "river")
        self.assertFalse(river["available"])
        self.assertGreater(a["score"], 0)

    def test_combine_floor(self):
        score, _, _ = combine({"rain_intensity": 0, "rain_accum": 0, "antecedent": 0, "soil": 0,
                               "river": 1.0, "terrain": 0})
        self.assertGreaterEqual(score, 85)

    def test_gumbel_return_period_is_monotonic(self):
        peaks = [100, 120, 140, 160, 180, 200, 130, 150, 170, 190]
        values = [gumbel_return_period(x, peaks) for x in (100, 150, 200, 300)]
        self.assertEqual(values, sorted(values))
        self.assertIsNone(gumbel_return_period(100, [1, 2]))

    def test_simulation_increases_risk(self):
        bundle = make_bundle(future_rain=(10, 5, 0, 0, 0, 0, 0))
        self.assertGreater(analyze(bundle, extra_rain_mm=150)["score"], analyze(bundle)["score"])

    def test_contributions_explain_score(self):
        a = analyze(make_bundle(future_rain=(40, 30, 10, 0, 0, 0, 0), soil=0.3))
        total = sum(f["contribution"] for f in a["factors"] if f["available"])
        self.assertLessEqual(abs(total - a["score"]), 2.5)

    def test_translated_actions(self):
        for lang in ("hi", "ta"):
            for level in LEVEL_RANK:
                self.assertTrue(localized_actions(level, lang))
        self.assertEqual(localized_actions("low", "xx"), localized_actions("low", "en"))


# =====================================================================================
# Zones + shelters
# =====================================================================================
SQUARE = [[13.0, 80.0], [13.0, 80.2], [13.2, 80.2], [13.2, 80.0]]


class ZoneTests(unittest.TestCase):
    def test_point_in_polygon(self):
        self.assertTrue(point_in_polygon(13.1, 80.1, SQUARE))
        self.assertFalse(point_in_polygon(13.3, 80.1, SQUARE))
        self.assertFalse(point_in_polygon(13.1, 80.3, SQUARE))

    def test_distances_and_compass(self):
        self.assertAlmostEqual(haversine_km(13.0827, 80.2707, 19.076, 72.8777), 1030, delta=15)
        self.assertEqual(compass(0), "N")
        self.assertEqual(compass(95), "E")
        self.assertEqual(compass(225), "SW")

    def test_area(self):
        self.assertAlmostEqual(polygon_area_km2(SQUARE), 21.6 * 22.2, delta=40)

    def test_polygon_validation(self):
        with self.assertRaises(ZoneError):
            validate_polygon([[0, 0], [1, 1]])
        with self.assertRaises(ZoneError):
            validate_polygon([[0, 0], [0, 0], [0, 0]])
        with self.assertRaises(ZoneError):
            validate_polygon([[95, 0], [1, 1], [2, 0]])
        closed = validate_polygon(SQUARE + [SQUARE[0]])
        self.assertEqual(len(closed), 4)

    def test_zones_adjust_score(self):
        base = analyze(make_bundle(lat=13.1, lon=80.1))
        zones = [{"id": 1, "name": "Old riverbed", "kind": "high_risk", "polygon": SQUARE}]
        adjusted = apply_zones(base, 13.1, 80.1, zones)
        self.assertEqual(adjusted["score"], min(100, base["score"] + 18))
        self.assertTrue(any(f["key"] == "zone" for f in adjusted["factors"]))
        self.assertEqual(base["score"], analyze(make_bundle(lat=13.1, lon=80.1))["score"], "original untouched")
        outside = apply_zones(base, 14.0, 80.1, zones)
        self.assertIs(outside, base)

    def test_safe_zone_lowers_score(self):
        base = analyze(make_bundle(future_rain=(80, 0, 0, 0, 0, 0, 0)))
        safe = apply_zones(base, 13.1, 80.1, [{"id": 2, "name": "Hill", "kind": "safe", "polygon": SQUARE}])
        self.assertEqual(safe["score"], max(0, base["score"] - 8))

    def test_nearest_shelters(self):
        shelters = [
            {"id": 1, "name": "Far", "lat": 13.3, "lon": 80.3, "active": True},
            {"id": 2, "name": "Near", "lat": 13.11, "lon": 80.11, "active": True},
            {"id": 3, "name": "Closed", "lat": 13.1, "lon": 80.1, "active": False},
        ]
        found = nearest_shelters(13.1, 80.1, shelters)
        self.assertEqual([s["name"] for s in found], ["Near", "Far"])
        self.assertIn("openstreetmap.org/directions", found[0]["directions_url"])

    def test_shelter_validation(self):
        with self.assertRaises(ZoneError):
            validate_shelter({"name": "", "lat": 1, "lon": 1})
        with self.assertRaises(ZoneError):
            validate_shelter({"name": "x", "lat": 1, "lon": 1, "capacity": -5})
        self.assertEqual(validate_shelter({"name": "School", "lat": "13.1", "lon": 80.1})["lat"], 13.1)

    def test_geojson_round_trip(self):
        zones = [{"name": "Z", "kind": "flood_prone", "polygon": SQUARE, "notes": "n"}]
        shelters = [{"name": "S", "lat": 13.05, "lon": 80.05, "capacity": 100, "active": True}]
        z2, s2, problems = from_geojson(to_geojson(zones, shelters))
        self.assertEqual(problems, [])
        self.assertEqual(z2[0]["polygon"], SQUARE)
        self.assertEqual(s2[0]["capacity"], 100)
        with self.assertRaises(ZoneError):
            from_geojson({"type": "Feature"})


# =====================================================================================
# Machine learning
# =====================================================================================
class MLTests(unittest.TestCase):
    def test_gradient_boosting_learns_a_function(self):
        rng = random.Random(1)
        X = [[rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 1)] for _ in range(1500)]
        y = [2 * a + math.sin(b) * 3 + rng.gauss(0, 0.3) for a, b, _ in X]
        model = HistGradientBoosting(n_estimators=120, learning_rate=0.15, max_depth=3, min_leaf=10).fit(X[:1200], y[:1200])
        pred = model.predict(X[1200:])
        self.assertGreater(nse(y[1200:], pred), 0.9)
        self.assertLess(model.importance[2], model.importance[0], "noise feature must matter least")

    def test_model_serialisation(self):
        X = [[i % 7, i % 3] for i in range(300)]
        y = [a * 2 + b for a, b in X]
        model = HistGradientBoosting(n_estimators=20, min_leaf=5).fit(X, y)
        clone = HistGradientBoosting.from_dict(json.loads(json.dumps(model.to_dict())))
        self.assertEqual(model.predict(X[:20]), clone.predict(X[:20]))

    def test_nse(self):
        self.assertEqual(nse([1, 2, 3], [1, 2, 3]), 1)
        self.assertAlmostEqual(nse([1, 2, 3], [2, 2, 2]), 0)
        self.assertIsNone(nse([5, 5, 5], [5, 5, 5]))

    def test_series_windows(self):
        s = Series(["a", "b", "c", "d"], {"a": 1, "b": 2, "c": None, "d": 4})
        self.assertEqual(s.window(0, 2), 3)
        self.assertIsNone(s.window(1, 3))
        self.assertIsNone(s.window(0, 10))


# =====================================================================================
# Settings, auth, storage, PDF
# =====================================================================================
class SettingsTests(TempDirMixin, unittest.TestCase):
    def test_validation_and_secrets(self):
        s = Settings(self.tmp / "settings.json")
        with self.assertRaises(SettingsError):
            s.update({"refresh_minutes": 1})
        with self.assertRaises(SettingsError):
            s.update({"smtp_to": "not-an-email"})
        with self.assertRaises(SettingsError):
            s.update({"sms_to": "98765"})
        s.update({"smtp_password": "secret-1", "smtp_to": "a@b.com; c@d.org"})
        public = s.public()
        self.assertNotIn("smtp_password", public)
        self.assertTrue(public["smtp_password_set"])
        self.assertEqual(public["smtp_to"], "a@b.com, c@d.org")
        s.update({"smtp_password": ""})  # empty keeps the old secret
        self.assertEqual(s.get("smtp_password"), "secret-1")
        s.update({"clear_smtp_password": True})
        self.assertEqual(s.get("smtp_password"), "")
        self.assertEqual(Settings(self.tmp / "settings.json").get("smtp_to"), "a@b.com, c@d.org")
        self.assertEqual(s.safe_export()["smtp_password"], "")


class AuthTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.store = Store(self.tmp / "db.sqlite")
        self.auth = AuthManager(self.store)

    def test_password_policy(self):
        for bad in ("short1", "lettersonly", "12345678", "x" * 130 + "1"):
            with self.assertRaises(AuthError):
                validate_password(bad)
        validate_password("monsoon2026")

    def test_create_and_authenticate(self):
        self.assertTrue(self.auth.needs_setup())
        self.auth.create_user("admin", "monsoon2026", "admin")
        self.assertFalse(self.auth.needs_setup())
        with self.assertRaises(AuthError):
            self.auth.create_user("ADMIN", "monsoon2026", "viewer")  # case-insensitive duplicate
        self.assertEqual(self.auth.authenticate("admin", "monsoon2026", "1.1.1.1")["username"], "admin")
        with self.assertRaises(AuthError):
            self.auth.authenticate("admin", "wrong-pass1", "1.1.1.1")

    def test_lockout(self):
        self.auth.create_user("operator1", "monsoon2026", "operator")
        for _ in range(5):
            with self.assertRaises(AuthError):
                self.auth.authenticate("operator1", "nope-nope1", "2.2.2.2")
        with self.assertRaises(AuthError) as ctx:
            self.auth.authenticate("operator1", "monsoon2026", "2.2.2.2")
        self.assertEqual(ctx.exception.status, 429)

    def test_limiter_window(self):
        limiter = LoginLimiter(limit=2, window=0.2)
        limiter.fail("k")
        limiter.fail("k")
        self.assertGreater(limiter.retry_after("k"), 0)
        time.sleep(0.25)
        self.assertEqual(limiter.retry_after("k"), 0)

    def test_last_admin_is_protected(self):
        admin = self.auth.create_user("boss", "monsoon2026", "admin")
        with self.assertRaises(AuthError):
            self.auth.set_role(admin["id"], "viewer")
        with self.assertRaises(AuthError):
            self.auth.set_active(admin["id"], False)
        second = self.auth.create_user("boss2", "monsoon2026", "admin")
        self.auth.set_role(admin["id"], "viewer")
        with self.assertRaises(AuthError):
            self.auth.delete_user(second["id"])

    def test_password_change_bumps_session(self):
        user = self.auth.create_user("viewer2", "monsoon2026", "viewer")
        self.auth.change_password(user["id"], "monsoon2026", "rainfall2027")
        self.assertEqual(self.store.get_user(user["id"])["session_epoch"], user["session_epoch"] + 1)
        with self.assertRaises(AuthError):
            self.auth.change_password(user["id"], "monsoon2026", "another2028")


# =====================================================================================
# Relief: camps, resources, SOS, emergency alerts
# =====================================================================================
class ReliefTests(TempDirMixin, unittest.TestCase):
    SOS = {"lat": 25.6, "lon": 85.1, "phone": "+91 98765 43210", "people": 4, "needs": ["food"]}

    def test_resource_validation_and_status(self):
        r = validate_resource({"item": " Drinking   water ", "category": "water", "quantity": "120", "unit": "litres",
                               "min_level": 300})
        self.assertEqual(r["item"], "Drinking water")
        self.assertEqual(resource_status(r), "low")
        self.assertEqual(resource_status({**r, "quantity": 0}), "out")
        self.assertEqual(resource_status({**r, "quantity": 500}), "ok")
        for bad in ({"item": ""}, {"item": "x", "category": "weapons"}, {"item": "x", "quantity": -1},
                    {"item": "x", "quantity": "lots"}):
            with self.assertRaises(ReliefError):
                validate_resource(bad)

    def test_camp_summary_and_locate(self):
        near = {"id": 1, "name": "Near", "lat": 25.61, "lon": 85.1, "capacity": 100, "occupancy": 100, "active": True}
        far = {"id": 2, "name": "Far", "lat": 25.7, "lon": 85.1, "capacity": 100, "occupancy": 20, "active": True}
        water = validate_resource({"item": "Water", "category": "water", "quantity": 0})
        summary = camp_summary(near, [water])
        self.assertEqual(summary["state"], "full")
        self.assertEqual(summary["free_places"], 0)
        self.assertEqual(summary["supply_status"]["water"], "out")
        camps = locate_camps(25.6, 85.1, [near, far], {1: [water]})
        self.assertEqual([c["name"] for c in camps], ["Far", "Near"], "camps with room come before full ones")
        self.assertEqual([c["name"] for c in locate_camps(25.6, 85.1, [near, far], {}, include_full=False)], ["Far"])

    def test_sos_validation(self):
        sos = validate_sos(self.SOS)
        self.assertEqual(sos["people"], 4)
        for bad in ({**self.SOS, "lat": None}, {**self.SOS, "lat": 95}, {**self.SOS, "needs": []},
                    {**self.SOS, "phone": "call me"}, {**self.SOS, "phone": "", "message": ""},
                    {**self.SOS, "people": 0}):
            with self.assertRaises(ReliefError):
                validate_sos(bad)
        self.assertEqual(validate_sos({**self.SOS, "needs": ["rescue", "nonsense"]})["needs"], ["rescue"])

    def test_triage_orders_by_danger(self):
        now = time.time()
        food = validate_sos(self.SOS)
        rescue = validate_sos({**self.SOS, "needs": ["rescue", "medical"], "vulnerable": True})
        zone = {"name": "Riverbank", "kind": "high_risk", "polygon": [[25.5, 85.0], [25.5, 85.2], [25.7, 85.2], [25.7, 85.0]]}
        t_food, t_rescue = triage({**food, "created_ts": now}, now=now), triage({**rescue, "created_ts": now}, [zone], now=now)
        self.assertEqual(t_rescue["priority"], "critical")
        self.assertEqual(t_food["priority"], "normal")
        self.assertTrue(any("Riverbank" in r for r in t_rescue["reasons"]))
        waited = triage({**food, "created_ts": now - 2 * 3600}, now=now)
        self.assertGreater(waited["score"], t_food["score"], "older requests rise in the queue")

    def test_sos_status_flow(self):
        check_transition("open", "dispatched")
        check_transition("resolved", "open")
        with self.assertRaises(ReliefError):
            check_transition("resolved", "dispatched")
        with self.assertRaises(ReliefError):
            check_transition("open", "flying")

    def test_emergency_area(self):
        alert = validate_emergency({"severity": "evacuate", "title": "Leave now", "message": "Go to higher ground",
                                    "lat": 25.6, "lon": 85.1, "radius_km": 5})
        self.assertTrue(alert_applies(alert, 25.61, 85.1))
        self.assertFalse(alert_applies(alert, 26.5, 85.1))
        self.assertTrue(alert_applies({"area": None}, 1, 1), "an alert without an area applies everywhere")
        with self.assertRaises(ReliefError):
            validate_emergency({"severity": "panic", "title": "x", "message": "y"})

    def test_storage_roundtrip_and_migration(self):
        store = Store(self.tmp / "db.sqlite")
        shelter = store.add_shelter({"name": "School", "lat": 25.6, "lon": 85.1, "capacity": 50,
                                     "facilities": ["medical", "water"]})
        self.assertEqual(shelter["facilities"], ["medical", "water"])
        self.assertEqual(store.set_occupancy(shelter["id"], 30)["occupancy"], 30)
        res = store.add_resource(shelter["id"], validate_resource({"item": "Rice", "category": "food", "quantity": 10}))
        self.assertEqual(store.adjust_resource(res["id"], -25)["quantity"], 0, "stock never goes negative")
        sos = store.add_sos(validate_sos(self.SOS), "tok123")
        self.assertEqual(store.get_sos_by_token("tok123")["reference"], f"SOS-{sos['id']:05d}")
        self.assertEqual(store.update_sos(sos["id"], status="dispatched", assigned_to="Boat 2")["assigned_to"], "Boat 2")
        self.assertEqual(store.count_sos(("dispatched",)), 1)
        alert = store.add_emergency(validate_emergency({"severity": "warning", "title": "t", "message": "m"}))
        self.assertTrue(alert["active"])
        self.assertFalse(store.end_emergency(alert["id"])["active"])
        store.delete_shelter(shelter["id"])
        self.assertEqual(store.list_resources(), [], "deleting a camp removes its resources")
        Store(self.tmp / "db.sqlite")   # re-opening an existing database must not fail


class StorageTests(TempDirMixin, unittest.TestCase):
    def test_locations_alerts_audit(self):
        store = Store(self.tmp / "db.sqlite")
        loc, created = store.add_location("Patna", 25.59, 85.13)
        self.assertTrue(created)
        _, created_again = store.add_location("Patna again", 25.5901, 85.1301)
        self.assertFalse(created_again, "places within ~100 m are the same place")
        store.add_alert(loc["id"], "warning", "high", 60, "t", "m")
        self.assertEqual(store.unacknowledged_count(), 1)
        self.assertEqual(store.acknowledge(None), 1)
        store.add_audit("admin", "login", "", "127.0.0.1")
        self.assertEqual(store.list_audit()[0]["action"], "login")
        store.add_zone("Z", "flood_prone", SQUARE)
        self.assertEqual(store.list_zones()[0]["polygon"], SQUARE)
        self.assertTrue(store.delete_location(loc["id"]))
        self.assertEqual(store.list_alerts(), [])
        backup = self.tmp / "copy.db"
        store.backup_to(str(backup))
        self.assertGreater(backup.stat().st_size, 0)


class PdfTests(unittest.TestCase):
    def test_report_is_valid_pdf(self):
        a = analyze(make_bundle(future_rain=(120, 40, 10, 0, 0, 0, 0), soil=0.42))
        data = build_report({"name": "Chennai", "admin1": "Tamil Nadu", "country": "India", "lat": 13.08,
                             "lon": 80.27}, a, [], "tester")
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        self.assertTrue(data.rstrip().endswith(b"%%EOF"))
        self.assertIn(b"/Count", data)

    def test_text_layout(self):
        self.assertGreater(text_width("WWW", 10), text_width("iii", 10))
        lines = wrap("one two three four five six seven eight nine ten", 10, 60)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(text_width(line, 10) <= 60 or " " not in line for line in lines))


# =====================================================================================
# Web API (end to end through Flask's test client)
# =====================================================================================
class ApiTests(TempDirMixin, unittest.TestCase):
    HDR = {"X-Requested-With": "FloodGuard"}

    def setUp(self):
        super().setUp()
        if APP_FACTORY is None:
            self.skipTest("app factory not provided")
        self.app = APP_FACTORY(start_background=False, data_dir=self.tmp,
                               fetcher=lambda lat, lon: make_bundle(future_rain=(30, 10, 0, 0, 0, 0, 0),
                                                                     lat=lat, lon=lon))
        self.client = self.app.test_client()

    def post(self, url, data=None, method="post"):
        return getattr(self.client, method)(url, json=data or {}, headers=self.HDR)

    def setup_admin(self):
        r = self.post("/api/auth/setup", {"username": "admin", "password": "monsoon2026", "confirm": "monsoon2026"})
        self.assertEqual(r.status_code, 201, r.get_json())

    def test_first_run_flow_and_csrf(self):
        self.assertEqual(self.client.get("/").headers["Location"], "/setup")
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        r = self.client.post("/api/auth/setup", json={"username": "admin", "password": "monsoon2026",
                                                      "confirm": "monsoon2026"})
        self.assertEqual(r.status_code, 403, "requests without the CSRF header must be refused")
        self.setup_admin()
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.post("/api/auth/setup", {"username": "x", "password": "monsoon2026",
                                                       "confirm": "monsoon2026"}).status_code, 409)
        self.post("/api/auth/logout")
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        self.assertEqual(self.post("/api/auth/login", {"username": "admin", "password": "bad-pass1"}).status_code, 401)
        self.assertEqual(self.post("/api/auth/login", {"username": "admin", "password": "monsoon2026"}).status_code, 200)

    def test_roles_are_enforced(self):
        self.setup_admin()
        self.assertEqual(self.post("/api/users", {"username": "viewer1", "password": "monsoon2026",
                                                  "role": "viewer"}).status_code, 201)
        self.post("/api/auth/logout")
        self.post("/api/auth/login", {"username": "viewer1", "password": "monsoon2026"})
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        self.assertEqual(self.post("/api/locations", {"name": "X", "lat": 1, "lon": 1}).status_code, 403)
        self.assertEqual(self.client.get("/api/settings").status_code, 403)
        self.assertEqual(self.client.get("/api/admin/audit").status_code, 403)

    def test_watchlist_analysis_reports(self):
        self.setup_admin()
        r = self.post("/api/locations", {"name": "Chennai", "lat": 13.08, "lon": 80.27})
        self.assertEqual(r.status_code, 201)
        lid = r.get_json()["location"]["id"]
        a = self.client.get(f"/api/locations/{lid}/analysis?lang=ta").get_json()
        self.assertIn("score", a["analysis"])
        self.assertEqual(a["analysis"]["actions"], localized_actions(a["analysis"]["level"], "ta"))
        self.assertGreater(self.post(f"/api/locations/{lid}/simulate", {"extra_rain_mm": 200}).get_json()["score"],
                           a["analysis"]["score"])
        self.assertEqual(self.post(f"/api/locations/{lid}/simulate", {"extra_rain_mm": 900}).status_code, 400)
        pdf = self.client.get(f"/api/locations/{lid}/report.pdf")
        self.assertEqual(pdf.mimetype, "application/pdf")
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertIn(b"Chennai", self.client.get(f"/api/locations/{lid}/report.csv").data)
        self.assertEqual(self.client.get(f"/api/locations/{lid}/history").status_code, 200)
        self.assertEqual(self.client.get(f"/api/locations/{lid}/briefing").status_code, 200)

    def test_zones_change_the_score(self):
        self.setup_admin()
        lid = self.post("/api/locations", {"name": "C", "lat": 13.1, "lon": 80.1}).get_json()["location"]["id"]
        before = self.client.get(f"/api/locations/{lid}/analysis").get_json()["analysis"]["score"]
        r = self.post("/api/zones", {"name": "Riverbank", "kind": "high_risk", "polygon": SQUARE})
        self.assertEqual(r.status_code, 201)
        after = self.client.get(f"/api/locations/{lid}/analysis").get_json()["analysis"]
        self.assertEqual(after["score"], min(100, before + 18))
        self.assertEqual(after["zones"][0]["name"], "Riverbank")
        self.assertEqual(self.post("/api/zones", {"name": "bad", "kind": "flood_prone",
                                                  "polygon": [[0, 0]]}).status_code, 400)
        s = self.post("/api/shelters", {"name": "School", "lat": 13.11, "lon": 80.11, "capacity": 300})
        self.assertEqual(s.status_code, 201)
        shelters = self.client.get(f"/api/locations/{lid}/analysis").get_json()["shelters"]
        self.assertEqual(shelters[0]["name"], "School")
        geo = self.client.get("/api/zones.geojson").get_json()
        self.assertEqual(len(geo["features"]), 2)
        upload = self.client.post("/api/zones/import", headers=self.HDR, content_type="multipart/form-data",
                                  data={"file": (io.BytesIO(json.dumps(geo).encode()), "z.geojson")})
        self.assertEqual(upload.get_json()["zones"], 1)
        zid = r.get_json()["id"]
        self.assertEqual(self.post(f"/api/zones/{zid}", method="delete").status_code, 200)

    def test_admin_tools(self):
        self.setup_admin()
        health = self.client.get("/api/admin/health").get_json()
        self.assertIn("tables", health)
        backup = self.client.get("/api/admin/backup")
        names = zipfile.ZipFile(io.BytesIO(backup.data)).namelist()
        self.assertIn("floodguard.db", names)
        self.assertIn("settings.json", names)
        actions = [row["action"] for row in self.client.get("/api/admin/audit").get_json()]
        self.assertIn("setup", actions)
        self.assertIn("backup_downloaded", actions)
        r = self.post("/api/settings", {"refresh_minutes": 60, "telegram_bot_token": "bad"})
        self.assertEqual(r.status_code, 400)
        uid = self.post("/api/users", {"username": "op1", "password": "monsoon2026", "role": "operator"}).get_json()["id"]
        self.assertEqual(self.post(f"/api/users/{uid}", {"role": "viewer"}, method="patch").get_json()["role"], "viewer")
        me = self.client.get("/api/auth/me").get_json()["user"]["id"]
        self.assertEqual(self.post(f"/api/users/{me}", method="delete").status_code, 400)
        self.assertEqual(self.post(f"/api/users/{uid}", method="delete").status_code, 200)


    def test_public_sos_flow(self):
        self.setup_admin()
        shelter = self.post("/api/shelters", {"name": "Camp A", "lat": 13.09, "lon": 80.27, "capacity": 100,
                                              "facilities": ["food", "bogus"]}).get_json()
        self.assertEqual(shelter["facilities"], ["food"])
        self.assertEqual(self.post(f"/api/shelters/{shelter['id']}/resources",
                                   {"items": [{"item": "Water", "category": "water", "quantity": 50, "min_level": 100}]}
                                   ).status_code, 201)
        self.post("/api/auth/logout")
        anon = self.app.test_client()
        self.assertEqual(anon.get("/sos").status_code, 200, "the SOS page needs no account")
        camps = anon.get("/api/public/camps?lat=13.08&lon=80.27").get_json()["camps"]
        self.assertEqual(camps[0]["name"], "Camp A")
        self.assertEqual(camps[0]["supply_status"]["water"], "low")
        self.assertNotIn("notes", camps[0])
        sos = {"lat": 13.08, "lon": 80.27, "phone": "+919876543210", "people": 3, "needs": ["rescue"]}
        self.assertEqual(anon.post("/api/public/sos", json=sos).status_code, 403, "CSRF header required")
        r = anon.post("/api/public/sos", json=sos, headers=self.HDR)
        self.assertEqual(r.status_code, 201, r.get_json())
        token = r.get_json()["token"]
        self.assertNotIn("phone", r.get_json()["sos"])
        self.assertEqual(anon.get(f"/api/public/sos/{token}").get_json()["sos"]["status"], "open")
        self.assertEqual(anon.get("/api/public/sos/not-a-token").status_code, 404)
        self.assertEqual(anon.get("/api/sos").status_code, 401, "the queue is for coordinators only")
        for _ in range(2):
            anon.post("/api/public/sos", json=sos, headers=self.HDR)
        self.assertEqual(anon.post("/api/public/sos", json=sos, headers=self.HDR).status_code, 429)
        # coordinators work the queue
        self.post("/api/auth/login", {"username": "admin", "password": "monsoon2026"})
        status = self.client.get("/api/status").get_json()
        self.assertEqual(status["open_sos"], 3)
        queue_ = self.client.get("/api/sos").get_json()["sos"]
        self.assertEqual(queue_[0]["triage"]["priority"], "critical")
        self.assertEqual(queue_[0]["nearest_camp"]["name"], "Camp A")
        self.assertNotIn("token", queue_[0])
        first = queue_[-1]["id"]
        r = self.post(f"/api/sos/{first}", {"status": "dispatched", "assigned_to": "NDRF boat 3",
                                            "public_note": "Boat on the way"}, method="patch")
        self.assertEqual(r.get_json()["status"], "dispatched")
        public = anon.get(f"/api/public/sos/{token}").get_json()["sos"]
        self.assertEqual((public["team"], public["public_note"]), ("NDRF boat 3", "Boat on the way"))
        self.assertEqual(self.post(f"/api/sos/{first}", {"status": "flying"}, method="patch").status_code, 400)
        self.assertEqual(anon.post(f"/api/public/sos/{token}/safe", headers=self.HDR).get_json()["sos"]["status"],
                         "cancelled")
        self.assertIn("SOS-", self.client.get("/api/sos.csv").get_data(as_text=True))

    def test_emergency_alerts_and_resources(self):
        self.setup_admin()
        r = self.post("/api/emergency", {"severity": "evacuate", "title": "Evacuate riverbank", "message": "Move now",
                                         "lat": 13.08, "lon": 80.27, "radius_km": 5, "channels": []})
        self.assertEqual(r.status_code, 201, r.get_json())
        alert = r.get_json()
        self.assertIn("EVACUATE NOW", alert["preview"])
        self.assertEqual(len(self.client.get("/api/status").get_json()["emergencies"]), 1)
        anon = self.app.test_client()
        self.assertEqual(len(anon.get("/api/public/alerts?lat=13.08&lon=80.27").get_json()["alerts"]), 1)
        self.assertEqual(len(anon.get("/api/public/alerts?lat=20&lon=80").get_json()["alerts"]), 0)
        self.post(f"/api/emergency/{alert['id']}/end", {"all_clear": True})
        active = self.client.get("/api/status").get_json()["emergencies"]
        self.assertEqual([a["severity"] for a in active], ["all_clear"])
        shelter = self.post("/api/shelters", {"name": "Hall", "lat": 13.1, "lon": 80.3, "capacity": 10}).get_json()
        self.assertEqual(self.post(f"/api/shelters/{shelter['id']}/occupancy", {"occupancy": 50}).status_code, 400)
        camp = self.post(f"/api/shelters/{shelter['id']}/occupancy", {"occupancy": 10}).get_json()
        self.assertEqual(camp["state"], "full")
        res = self.post(f"/api/shelters/{shelter['id']}/resources",
                        {"item": "Blankets", "category": "shelter", "quantity": 5}).get_json()["resources"][0]
        self.assertEqual(self.post(f"/api/resources/{res['id']}/adjust", {"delta": 20}).get_json()["quantity"], 25)
        summary = self.client.get("/api/camps").get_json()
        self.assertEqual(summary["summary"]["occupancy"], 10)
        self.assertEqual(summary["totals"][0]["quantity"], 25)
        self.post("/api/settings", {"public_sos_enabled": False})
        self.assertEqual(anon.get("/api/public/camps?lat=13&lon=80").status_code, 403)

def run_tests(app_factory=None, verbosity: int = 2) -> bool:
    global APP_FACTORY
    APP_FACTORY = app_factory
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (RiskModelTests, ZoneTests, MLTests, SettingsTests, AuthTests, StorageTests, ReliefTests,
                 PdfTests, ApiTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    print("FloodGuard AI self-test (offline, temporary data folders)\n")
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return result.wasSuccessful()


# ============================================================================
# PAGE TEMPLATE: index.html
# ============================================================================

INDEX_HTML = r'''<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FloodGuard AI</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M16 3C11 10 7 14.5 7 19a9 9 0 0 0 18 0c0-4.5-4-9-9-16z' fill='%23338ced'/%3E%3C/svg%3E">
  <script>
    // apply the saved theme and language before first paint to avoid a flash
    document.documentElement.dataset.theme = localStorage.getItem("fg-theme") ||
      (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
    document.documentElement.lang = localStorage.getItem("fg-lang") || "en";
  </script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
  <link rel="stylesheet" href="{{ url_for('static', filename='app.css') }}?v={{ version }}">
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin="" defer></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.6/dist/chart.umd.min.js" defer></script>
  <script src="{{ url_for('static', filename='i18n.js') }}?v={{ version }}" defer></script>
  <script src="{{ url_for('static', filename='app.js') }}?v={{ version }}" defer></script>
  <script src="{{ url_for('static', filename='admin.js') }}?v={{ version }}" defer></script>
  <script src="{{ url_for('static', filename='zones.js') }}?v={{ version }}" defer></script>
  <script src="{{ url_for('static', filename='ml.js') }}?v={{ version }}" defer></script>
  <script src="{{ url_for('static', filename='relief.js') }}?v={{ version }}" defer></script>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <path d="M16 3C11 10 7 14.5 7 19a9 9 0 0 0 18 0c0-4.5-4-9-9-16z" fill="currentColor"/>
      <path d="M11.5 20.5c1.5 1.2 3 1.2 4.5 0s3-1.2 4.5 0" stroke="#fff" stroke-width="1.8" fill="none" stroke-linecap="round"/>
    </svg>
    <span>FloodGuard <b>AI</b></span>
  </div>

  <div class="search" role="search">
    <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
    <input id="search" type="search" autocomplete="off" spellcheck="false" data-role-min="operator"
           data-i18n-placeholder="search.placeholder"
           placeholder="Search a city, town or village to watch…" aria-label="Search places">
    <kbd>/</kbd>
    <ul id="search-results" class="search-results" role="listbox" hidden></ul>
  </div>

  <div class="top-actions">
    <span id="monitor-pill" class="pill" title="Background monitor">
      <span class="dot"></span><span id="monitor-text">Connecting…</span>
    </span>
    <select id="lang-select" class="lang-select" aria-label="Language" title="Language">
      <option value="en">EN</option>
      <option value="hi">हिन्दी</option>
      <option value="ta">தமிழ்</option>
    </select>
    <button id="sos-btn" class="sos-top-btn" title="SOS requests" aria-label="SOS requests">
      <span>SOS</span><span id="sos-badge" class="badge" hidden>0</span>
    </button>
    <button id="emergency-btn" class="icon-btn" data-role-min="operator" title="Emergency alerts" aria-label="Emergency alerts">
      <svg viewBox="0 0 24 24"><path d="M3 11v2a1 1 0 0 0 1 1h2l5 4V6L6 10H4a1 1 0 0 0-1 1z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.4 5.6a9 9 0 0 1 0 12.8"/></svg>
    </button>
    <button id="refresh-btn" class="icon-btn" data-role-min="operator" title="Re-check all places now" aria-label="Refresh all">
      <svg viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/></svg>
    </button>
    <button id="theme-btn" class="icon-btn" title="Toggle light / dark" aria-label="Toggle theme">
      <svg class="sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
      <svg class="moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
    </button>
    <button id="alerts-toggle" class="icon-btn" title="Alerts" aria-label="Alerts">
      <svg viewBox="0 0 24 24"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.9 1.9 0 0 0 3.4 0"/></svg>
      <span id="alert-badge" class="badge" hidden>0</span>
    </button>
    <button id="settings-btn" class="icon-btn" data-role-min="admin" title="Settings" aria-label="Settings">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>
    </button>
    <div class="user-menu">
      <button id="user-btn" class="user-btn" aria-haspopup="menu" aria-expanded="false">
        <span id="user-avatar" class="avatar">?</span>
      </button>
      <div id="user-dropdown" class="dropdown" role="menu" hidden>
        <div class="dropdown-head">
          <div id="user-name" class="u-name">–</div>
          <div id="user-role" class="muted small">–</div>
        </div>
        <button role="menuitem" data-action="password" data-i18n="menu.password">Change password</button>
        <button role="menuitem" data-action="zones" data-i18n="menu.zones">Zones &amp; shelters</button>
        <button role="menuitem" data-action="camps" data-i18n="menu.camps">Relief camps &amp; supplies</button>
        <button role="menuitem" data-action="publicSos" data-i18n="menu.publicSos">Public SOS page</button>
        <hr data-role-min="admin">
        <button role="menuitem" data-action="users" data-role-min="admin" data-i18n="menu.users">Users</button>
        <button role="menuitem" data-action="audit" data-role-min="admin" data-i18n="menu.audit">Audit log</button>
        <button role="menuitem" data-action="health" data-role-min="admin" data-i18n="menu.health">System health</button>
        <hr>
        <button role="menuitem" data-action="logout" class="danger" data-i18n="menu.logout">Sign out</button>
      </div>
    </div>
  </div>
</header>

<div class="layout">
  <!-- ============ Watchlist ============ -->
  <aside class="sidebar">
    <div class="side-head">
      <h2 data-i18n="watchlist.title">Watchlist</h2>
      <div class="seg" role="tablist" aria-label="Sort watchlist">
        <button class="on" data-sort="risk" data-i18n="watchlist.sortRisk">Risk</button><button data-sort="name">A–Z</button>
      </div>
    </div>
    <div id="watchlist" class="watchlist"></div>

    <div class="side-section">
      <h3 data-i18n="legend.title">Risk scale</h3>
      <ul class="legend">
        <li><span class="chip low" data-i18n="level.low">Low</span><span>0–24</span></li>
        <li><span class="chip moderate" data-i18n="level.moderate">Moderate</span><span>25–49</span></li>
        <li><span class="chip high" data-i18n="level.high">High</span><span>50–74</span></li>
        <li><span class="chip severe" data-i18n="level.severe">Severe</span><span>75–100</span></li>
      </ul>
    </div>
    <div class="side-foot">
      <span data-i18n="footer.data">Weather &amp; river data:</span>
      <a href="https://open-meteo.com" target="_blank" rel="noopener">Open-Meteo</a> ·
      <a href="https://www.globalfloods.eu" target="_blank" rel="noopener">GloFAS</a><br>
      FloodGuard AI v{{ version }}. <span data-i18n="footer.disclaimer">Not an official warning service.</span>
    </div>
  </aside>

  <!-- ============ Main ============ -->
  <main id="main" class="main">
    <div id="emergency-banner" class="emergency-banner" hidden></div>
    <section id="empty-state" class="empty" hidden>
      <svg viewBox="0 0 32 32" class="empty-mark" aria-hidden="true"><path d="M16 3C11 10 7 14.5 7 19a9 9 0 0 0 18 0c0-4.5-4-9-9-16z" fill="currentColor"/></svg>
      <h1 data-i18n="empty.title">Watch a place for flood risk</h1>
      <p data-i18n="empty.body">FloodGuard AI combines rain forecasts, soil moisture, river discharge and terrain into one
         explained risk score, and alerts you before it gets serious.</p>
      <p class="muted" data-i18n="empty.hint">Search for a place above, click anywhere on a map, or start with one of these:</p>
      <div id="suggestions" class="suggestions"></div>
    </section>

    <section id="dashboard" class="dashboard" hidden>
      <div class="loc-head">
        <div>
          <h1 id="loc-name">–</h1>
          <p id="loc-meta" class="muted">–</p>
        </div>
        <div class="loc-actions">
          <button id="reload-btn" class="btn ghost">
            <svg viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/></svg><span data-i18n="action.refresh">Refresh</span>
          </button>
          <div class="split">
            <a id="pdf-btn" class="btn ghost" href="#" download>
              <svg viewBox="0 0 24 24"><path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4"/><path d="M9 13h6M9 17h4"/></svg><span data-i18n="action.pdf">PDF report</span>
            </a>
            <a id="report-btn" class="btn ghost" href="#" download title="CSV data">CSV</a>
          </div>
          <a id="print-btn" class="btn ghost" href="#" target="_blank" rel="noopener">
            <svg viewBox="0 0 24 24"><path d="M6 9V3h12v6"/><rect x="4" y="9" width="16" height="8" rx="2"/><path d="M7 14h10v7H7z"/></svg><span data-i18n="action.print">Evacuation sheet</span>
          </a>
          <button id="remove-btn" class="btn ghost danger" data-role-min="operator">
            <svg viewBox="0 0 24 24"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/></svg><span data-i18n="action.remove">Remove</span>
          </button>
        </div>
      </div>

      <div class="grid hero">
        <article class="card risk-card" aria-live="polite">
          <div class="gauge-wrap">
            <svg class="gauge" viewBox="0 0 200 116" role="img" aria-labelledby="gauge-label">
              <path class="gauge-track" d="M20 100 A80 80 0 0 1 180 100" pathLength="100"/>
              <path id="gauge-value" class="gauge-value" d="M20 100 A80 80 0 0 1 180 100" pathLength="100"
                    stroke-dasharray="0 100"/>
              <text id="gauge-score" x="100" y="88" text-anchor="middle" class="gauge-score">–</text>
              <text id="gauge-cap" x="100" y="108" text-anchor="middle" class="gauge-cap">risk score / 100</text>
            </svg>
            <span id="gauge-label" class="sr-only">Risk score</span>
          </div>
          <div class="risk-text">
            <div class="risk-row">
              <span id="risk-chip" class="chip big">–</span>
              <span id="confidence" class="pill subtle" title="How much the data agree">–</span>
            </div>
            <p id="headline" class="headline">–</p>
            <p id="zone-note" class="zone-note small" hidden></p>
            <p id="updated" class="muted small">–</p>
          </div>
        </article>

        <article class="card factors-card">
          <div class="card-head">
            <h3 data-i18n="card.why">Why this score</h3>
            <span class="muted small" data-i18n="card.whyHint">Points each driver adds</span>
          </div>
          <ul id="factors" class="factors"></ul>
        </article>

        <article class="card map-card">
          <div id="map" class="map" aria-label="Map of watched places"></div>
          <div class="map-toolbar">
            <label class="map-toggle"><input type="checkbox" id="layer-zones" checked><span data-i18n="map.zones">Zones</span></label>
            <label class="map-toggle"><input type="checkbox" id="layer-shelters" checked><span data-i18n="map.shelters">Shelters</span></label>
            <button id="draw-zone-btn" class="map-btn" data-role-min="operator" data-i18n="map.drawZone">Draw zone</button>
            <button id="add-shelter-btn" class="map-btn" data-role-min="operator" data-i18n="map.addShelter">Add shelter</button>
            <label class="map-toggle"><input type="checkbox" id="layer-sos" checked><span>SOS</span></label>
            <button id="locate-camp-btn" class="map-btn primary" data-i18n="map.locateCamp">Locate camp</button>
          </div>
          <div id="draw-banner" class="draw-banner" hidden>
            <span id="draw-text" data-i18n="map.drawHint">Click the map to add corners. Finish when done.</span>
            <button id="draw-undo" class="map-btn" data-i18n="map.undo">Undo</button>
            <button id="draw-finish" class="map-btn primary" data-i18n="map.finish">Finish</button>
            <button id="draw-cancel" class="map-btn" data-i18n="map.cancel">Cancel</button>
          </div>
          <div class="map-hint" id="map-hint" data-i18n="map.hint">Click the map to check any spot</div>
        </article>
      </div>

      <div id="kpis" class="kpis"></div>

      <article class="card">
        <div class="card-head">
          <h3 data-i18n="card.outlook">7-day flood outlook</h3>
          <span class="muted small" data-i18n="card.outlookHint">Daily risk, rain and chance of rain</span>
        </div>
        <div id="timeline" class="timeline"></div>
      </article>

      <div class="grid two">
        <article class="card">
          <div class="card-head">
            <h3 id="rain-title">Daily rainfall (mm)</h3>
            <div class="seg" role="tablist" aria-label="Rainfall view">
              <button class="on" data-rain="daily" data-i18n="rain.days14">14 days</button><button data-rain="hourly" data-i18n="rain.next72">Next 72 h</button>
            </div>
          </div>
          <div class="chart-box"><canvas id="rain-chart" aria-label="Rainfall chart" role="img"></canvas></div>
          <p class="muted small" id="rain-note">Past 7 days are measured, the rest is forecast.</p>
        </article>
        <article class="card">
          <div class="card-head">
            <h3 data-i18n="card.river">River discharge (m³/s)</h3>
            <span id="river-badge" class="pill subtle" hidden></span>
          </div>
          <div class="chart-box"><canvas id="river-chart" aria-label="River discharge chart" role="img"></canvas></div>
          <p class="muted small" id="river-note"></p>
        </article>
      </div>

      <div class="grid two">
        <article class="card ml-card">
          <div class="card-head">
            <h3><svg class="spark" viewBox="0 0 24 24"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/></svg><span data-i18n="ml.title">AI river model</span></h3>
            <div class="row-tight">
              <button id="ml-delete" class="btn ghost small danger" data-role-min="admin" hidden data-i18n="ml.delete">Delete</button>
              <button id="ml-train" class="btn ghost small" data-role-min="operator" data-i18n="ml.train">Train model</button>
            </div>
          </div>
          <div id="ml-body" class="ml-body"></div>
        </article>

        <article class="card">
          <div class="card-head">
            <h3 data-i18n="shelters.title">Nearest relief camps</h3>
            <div class="row-tight">
              <button id="camps-overview" class="btn ghost small" data-i18n="camps.supplies">Supplies</button>
              <button id="shelter-manage" class="btn ghost small" data-i18n="shelters.manage">Manage</button>
            </div>
          </div>
          <ul id="shelter-list" class="shelter-list"></ul>
        </article>
      </div>

      <div class="grid three">
        <article class="card briefing-card">
          <div class="card-head">
            <h3><svg class="spark" viewBox="0 0 24 24"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/></svg><span data-i18n="card.briefing">AI briefing</span></h3>
            <button id="briefing-btn" class="btn ghost small" data-i18n="action.regenerate">Regenerate</button>
          </div>
          <p id="briefing" class="briefing">–</p>
          <p id="briefing-source" class="muted small"></p>
        </article>

        <article class="card">
          <div class="card-head">
            <h3 data-i18n="card.whatif">What-if simulator</h3>
            <span class="muted small" data-i18n="card.whatifHint">Add rain on top of today's forecast</span>
          </div>
          <label class="slider-label" for="sim-range"><span data-i18n="sim.extra">Extra rain today:</span> <b id="sim-value">0 mm</b></label>
          <input id="sim-range" type="range" min="0" max="300" step="10" value="0">
          <div class="sim-scale"><span>0</span><span>64.5</span><span>115.6</span><span>204.5+</span></div>
          <div id="sim-result" class="sim-result" data-i18n="sim.hint">Move the slider to see how the risk would change.</div>
        </article>

        <article class="card">
          <div class="card-head"><h3 data-i18n="card.actions">What to do now</h3></div>
          <ol id="actions" class="actions"></ol>
        </article>
      </div>

      <article class="card">
        <div class="card-head">
          <h3 data-i18n="card.history">Risk history</h3>
          <div class="seg" role="tablist" aria-label="History range">
            <button data-days="7">7 d</button><button class="on" data-days="30">30 d</button><button data-days="90">90 d</button>
          </div>
        </div>
        <div class="chart-box short"><canvas id="history-chart" aria-label="Risk history chart" role="img"></canvas></div>
        <p id="history-note" class="muted small"></p>
      </article>
    </section>
  </main>

  <!-- ============ Alerts ============ -->
  <aside id="alerts-panel" class="alerts-panel">
    <div class="side-head">
      <h2 data-i18n="alerts.title">Alerts</h2>
      <div class="alerts-actions">
        <button id="ack-all" class="btn ghost small" data-role-min="operator" data-i18n="alerts.markAll">Mark all read</button>
        <a class="btn ghost small" href="/api/alerts.csv" download>CSV</a>
      </div>
    </div>
    <div id="telegram-card" class="telegram-card"></div>
    <div id="alerts" class="alerts"></div>
  </aside>
</div>

<!-- ============ Settings (admin) ============ -->
<dialog id="settings-dialog" class="dialog wide">
  <form id="settings-form" method="dialog">
    <header class="dialog-head">
      <h2 data-i18n="settings.title">Settings</h2>
      <button type="button" class="icon-btn" data-close aria-label="Close">
        <svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>
      </button>
    </header>
    <nav class="tabs" role="tablist">
      <button type="button" class="on" data-tab="monitoring" data-i18n="settings.tabMonitoring">Monitoring</button>
      <button type="button" data-tab="telegram">Telegram</button>
      <button type="button" data-tab="email" data-i18n="settings.tabEmail">Email</button>
      <button type="button" data-tab="sms">SMS</button>
      <button type="button" data-tab="ai" data-i18n="settings.tabAI">AI</button>
      <button type="button" data-tab="backup" data-i18n="settings.tabBackup">Backup</button>
    </nav>

    <div class="tab-panels">
      <fieldset data-panel="monitoring">
        <label>Re-check every
          <select name="refresh_minutes">
            <option value="15">15 minutes</option><option value="30">30 minutes</option>
            <option value="60">1 hour</option><option value="180">3 hours</option>
          </select>
        </label>
        <label>Alert from
          <select name="alert_min_level">
            <option value="moderate">Moderate risk</option><option value="high">High risk</option>
            <option value="severe">Severe risk only</option>
          </select>
        </label>
        <label>Repeat an unchanged alert after
          <select name="alert_cooldown_hours">
            <option value="3">3 hours</option><option value="6">6 hours</option>
            <option value="12">12 hours</option><option value="24">24 hours</option>
          </select>
        </label>
        <label class="check"><input name="use_zones" type="checkbox"> Let mapped flood zones adjust the risk score</label>
        <label class="check"><input name="use_ml_forecast" type="checkbox"> Show the AI river model forecast</label>
        <label class="check"><input name="public_sos_enabled" type="checkbox"> Public SOS page (/sos): anyone can find camps and send SOS without an account</label>
      </fieldset>

      <fieldset data-panel="telegram" hidden>
        <p class="muted small">Create a bot with <a href="https://t.me/BotFather" target="_blank" rel="noopener">@BotFather</a>
          (<code>/newbot</code>), paste its token here, then open the bot and press <b>Start</b>.</p>
        <label>Bot token
          <input name="telegram_bot_token" type="password" autocomplete="off" placeholder="Leave empty to keep the current token">
        </label>
        <div class="row">
          <span id="tg-status" class="muted small"></span>
          <button type="button" class="btn ghost small" data-test="telegram">Send test</button>
          <button type="button" class="btn ghost small danger" data-clear="telegram_bot_token">Remove token</button>
        </div>
      </fieldset>

      <fieldset data-panel="email" hidden>
        <label class="check"><input name="email_enabled" type="checkbox"> Send alerts by email</label>
        <div class="row two">
          <label>SMTP server <input name="smtp_host" type="text" placeholder="smtp.gmail.com"></label>
          <label>Port <input name="smtp_port" type="number" min="1" max="65535"></label>
        </div>
        <div class="row two">
          <label>Security
            <select name="smtp_security"><option value="starttls">STARTTLS (587)</option><option value="ssl">SSL/TLS (465)</option><option value="none">None</option></select>
          </label>
          <label>Sender address <input name="smtp_from" type="email" placeholder="alerts@example.org"></label>
        </div>
        <div class="row two">
          <label>User name <input name="smtp_user" type="text" autocomplete="off"></label>
          <label>Password <input name="smtp_password" type="password" autocomplete="new-password" placeholder="Leave empty to keep"></label>
        </div>
        <label>Recipients (comma-separated) <input name="smtp_to" type="text" placeholder="control-room@example.org, sdo@example.org"></label>
        <p class="muted small">For Gmail, turn on 2-step verification and use an <b>App password</b>.</p>
        <div class="row">
          <span id="email-status" class="muted small"></span>
          <button type="button" class="btn ghost small" data-test="email">Send test</button>
          <button type="button" class="btn ghost small danger" data-clear="smtp_password">Remove password</button>
        </div>
      </fieldset>

      <fieldset data-panel="sms" hidden>
        <label class="check"><input name="sms_enabled" type="checkbox"> Send alerts by SMS (Twilio)</label>
        <div class="row two">
          <label>Account SID <input name="twilio_sid" type="text" autocomplete="off" placeholder="AC…"></label>
          <label>Auth token <input name="twilio_token" type="password" autocomplete="new-password" placeholder="Leave empty to keep"></label>
        </div>
        <label>Sender number <input name="twilio_from" type="text" placeholder="+14155550100"></label>
        <label>Recipients (comma-separated) <input name="sms_to" type="text" placeholder="+919876500000, +919876511111"></label>
        <p class="muted small">SMS messages are charged by Twilio. In India, sending to local numbers needs DLT registration.</p>
        <div class="row">
          <span id="sms-status" class="muted small"></span>
          <button type="button" class="btn ghost small" data-test="sms">Send test</button>
          <button type="button" class="btn ghost small danger" data-clear="twilio_token">Remove token</button>
        </div>
      </fieldset>

      <fieldset data-panel="ai" hidden>
        <label class="check"><input name="use_ai_briefing" type="checkbox"> Use a local AI model (Ollama) for briefings</label>
        <div class="row two">
          <label>Ollama URL <input name="ollama_url" type="url"></label>
          <label>Model <input name="ollama_model" type="text"></label>
        </div>
        <p class="muted small">Without Ollama, FloodGuard writes the briefing itself. Briefings follow the language you pick in the top bar.</p>
      </fieldset>

      <fieldset data-panel="backup" hidden>
        <p class="muted small">Download a copy of the database (watchlist, history, alerts, users, zones, shelters), the settings
          and the trained river models. Passwords and tokens are not included.</p>
        <div class="row"><a class="btn" href="/api/admin/backup" download>Download backup (.zip)</a></div>
      </fieldset>
    </div>

    <p id="settings-error" class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="action.save">Save</button>
    </footer>
  </form>
</dialog>

<!-- ============ Change password ============ -->
<dialog id="password-dialog" class="dialog">
  <form id="password-form" method="dialog">
    <header class="dialog-head">
      <h2 data-i18n="menu.password">Change password</h2>
      <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    </header>
    <fieldset>
      <label>Current password <input name="old_password" type="password" autocomplete="current-password" required></label>
      <label>New password <input name="new_password" type="password" autocomplete="new-password" required minlength="8"></label>
      <label>Repeat new password <input name="confirm" type="password" autocomplete="new-password" required></label>
      <p class="muted small">At least 8 characters, with a letter and a number. Other browsers signed in as you will be signed out.</p>
    </fieldset>
    <p class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="action.save">Save</button>
    </footer>
  </form>
</dialog>

<!-- ============ Users (admin) ============ -->
<dialog id="users-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head">
      <h2 data-i18n="menu.users">Users</h2>
      <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    </header>
    <div class="dialog-scroll">
      <table class="table">
        <thead><tr><th>User</th><th>Role</th><th>Status</th><th>Last sign-in</th><th></th></tr></thead>
        <tbody id="users-table"></tbody>
      </table>
      <form id="user-add-form" class="inline-form">
        <h3>Add a person</h3>
        <div class="row three">
          <label>User name <input name="username" required minlength="3" maxlength="32" autocomplete="off"></label>
          <label>Temporary password <input name="password" type="password" required minlength="8" autocomplete="new-password"></label>
          <label>Role
            <select name="role">
              <option value="viewer">Viewer: can look</option>
              <option value="operator">Operator: manages places, zones, alerts</option>
              <option value="admin">Administrator: everything</option>
            </select>
          </label>
        </div>
        <p class="form-error" hidden></p>
        <div class="row"><button class="btn primary" type="submit">Add user</button></div>
      </form>
    </div>
  </div>
</dialog>

<!-- ============ Audit log (admin) ============ -->
<dialog id="audit-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head">
      <h2 data-i18n="menu.audit">Audit log</h2>
      <div class="row-tight">
        <input id="audit-filter" class="input-sm" type="search" placeholder="Filter…" aria-label="Filter audit log">
        <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      </div>
    </header>
    <div class="dialog-scroll">
      <table class="table compact">
        <thead><tr><th>Time</th><th>User</th><th>Action</th><th>Details</th><th>IP</th></tr></thead>
        <tbody id="audit-table"></tbody>
      </table>
    </div>
  </div>
</dialog>

<!-- ============ System health (admin) ============ -->
<dialog id="health-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head">
      <h2 data-i18n="menu.health">System health</h2>
      <div class="row-tight">
        <button type="button" id="health-ping" class="btn ghost small">Test data sources</button>
        <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      </div>
    </header>
    <div id="health-body" class="dialog-scroll health"></div>
  </div>
</dialog>

<!-- ============ Zones & shelters manager ============ -->
<dialog id="zones-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head">
      <h2 data-i18n="menu.zones">Zones &amp; shelters</h2>
      <div class="row-tight">
        <a class="btn ghost small" href="/api/zones.geojson" download>Export GeoJSON</a>
        <label class="btn ghost small" data-role-min="operator">Import GeoJSON
          <input id="zones-import" type="file" accept=".geojson,.json,application/geo+json,application/json" hidden>
        </label>
        <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      </div>
    </header>
    <div class="dialog-scroll">
      <h3 class="section-title">Flood zones</h3>
      <table class="table compact">
        <thead><tr><th>Name</th><th>Type</th><th>Score effect</th><th>Area</th><th></th></tr></thead>
        <tbody id="zones-table"></tbody>
      </table>
      <h3 class="section-title">Shelters</h3>
      <table class="table compact">
        <thead><tr><th>Name</th><th>Capacity</th><th>Contact</th><th>Status</th><th></th></tr></thead>
        <tbody id="shelters-table"></tbody>
      </table>
      <p class="muted small">Draw zones and add shelters straight on the map (buttons at the top of the map). Imported Polygons become
        zones; Points become shelters.</p>
    </div>
  </div>
</dialog>

<!-- ============ Zone editor ============ -->
<dialog id="zone-dialog" class="dialog">
  <form id="zone-form" method="dialog">
    <header class="dialog-head">
      <h2 id="zone-dialog-title">Flood zone</h2>
      <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    </header>
    <fieldset>
      <label>Name <input name="name" required maxlength="80" placeholder="e.g. Low-lying area near the river bank"></label>
      <label>Type <select name="kind" id="zone-kind"></select></label>
      <label>Notes <input name="notes" maxlength="500" placeholder="Optional: history, last flooded, access roads…"></label>
      <p id="zone-info" class="muted small"></p>
    </fieldset>
    <p class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" id="zone-delete" class="btn ghost danger" hidden>Delete</button>
      <span class="spacer"></span>
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="action.save">Save</button>
    </footer>
  </form>
</dialog>

<!-- ============ Shelter editor ============ -->
<dialog id="shelter-dialog" class="dialog">
  <form id="shelter-form" method="dialog">
    <header class="dialog-head">
      <h2 id="shelter-dialog-title">Shelter</h2>
      <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    </header>
    <fieldset>
      <label>Name <input name="name" required maxlength="80" placeholder="e.g. Government Higher Secondary School"></label>
      <div class="row two">
        <label>Latitude <input name="lat" type="number" step="any" required></label>
        <label>Longitude <input name="lon" type="number" step="any" required></label>
      </div>
      <div class="row two">
        <label>Capacity (people) <input name="capacity" type="number" min="0" step="1"></label>
        <label>Contact <input name="contact" maxlength="80" placeholder="Phone or name"></label>
      </div>
      <label>Address <input name="address" maxlength="200"></label>
      <label>Notes <input name="notes" maxlength="500" placeholder="Directions, opening hours, who runs it…"></label>
      <div><div class="small muted" style="margin-bottom:6px">Facilities</div><div id="shelter-facilities" class="check-grid"></div></div>
      <label class="check"><input name="active" type="checkbox" checked> Open / available</label>
    </fieldset>
    <p class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" id="shelter-delete" class="btn ghost danger" hidden>Delete</button>
      <span class="spacer"></span>
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="action.save">Save</button>
    </footer>
  </form>
</dialog>


<!-- ============ SOS queue ============ -->
<dialog id="sos-dialog" class="dialog wide xwide">
  <div class="dialog-body-wrap">
    <header class="dialog-head">
      <h2>🆘 <span data-i18n="sos.title">SOS requests</span></h2>
      <div class="row-tight">
        <div class="seg" id="sos-filter" role="tablist">
          <button class="on" data-filter="active" data-i18n="sos.active">Active</button>
          <button data-filter="closed" data-i18n="sos.closed">Closed</button>
          <button data-filter="all" data-i18n="sos.all">All</button>
        </div>
        <button id="sos-log-btn" class="btn small" data-role-min="operator" data-i18n="sos.log">Log a call</button>
        <a id="sos-csv" class="btn ghost small" href="/api/sos.csv" data-role-min="operator">CSV</a>
        <button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      </div>
    </header>
    <div class="dialog-scroll">
      <div id="sos-counts" class="sos-counts"></div>
      <table class="table compact">
        <thead><tr><th data-i18n="sos.priority">Priority</th><th data-i18n="sos.request">Request</th><th data-i18n="sos.needs">Needs</th>
          <th data-i18n="sos.contact">Contact</th><th data-i18n="sos.nearest">Nearest camp</th><th data-i18n="sos.status">Status</th><th></th></tr></thead>
        <tbody id="sos-table"></tbody>
      </table>
    </div>
  </div>
</dialog>

<dialog id="sos-edit-dialog" class="dialog">
  <form id="sos-edit-form" method="dialog">
    <header class="dialog-head"><h2 id="sos-edit-title">SOS</h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="dialog-scroll">
      <div id="sos-edit-info"></div>
      <div class="status-buttons" id="sos-status-buttons"></div>
      <fieldset style="padding:0">
        <label><span data-i18n="sos.team">Team assigned</span> <input name="assigned_to" maxlength="80" placeholder="e.g. NDRF boat 3"></label>
        <label><span data-i18n="sos.publicNote">Message to the person (shown on their phone)</span> <input name="public_note" maxlength="300" placeholder="e.g. Boat leaving Gandhi Maidan, 20 minutes"></label>
        <label><span data-i18n="sos.notes">Internal notes</span> <textarea name="notes" maxlength="1000"></textarea></label>
      </fieldset>
    </div>
    <p class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" id="sos-show-map" class="btn ghost" data-i18n="zone.show">Show</button>
      <span class="spacer"></span>
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="action.save">Save</button>
    </footer>
  </form>
</dialog>

<dialog id="sos-log-dialog" class="dialog">
  <form id="sos-log-form" method="dialog">
    <header class="dialog-head"><h2 data-i18n="sos.logTitle">Log an SOS received by phone or radio</h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <fieldset>
      <div id="sos-log-needs" class="check-grid"></div>
      <div class="row two">
        <label>Latitude <input name="lat" type="number" step="any" required></label>
        <label>Longitude <input name="lon" type="number" step="any" required></label>
      </div>
      <button type="button" id="sos-log-pick" class="btn ghost small" data-i18n="sos.pick">Pick on map</button>
      <div class="row two">
        <label><span data-i18n="sos.people">People</span> <input name="people" type="number" min="1" max="500" value="1"></label>
        <label><span data-i18n="sos.phone">Phone</span> <input name="phone" type="tel" maxlength="24"></label>
      </div>
      <label><span data-i18n="sos.name">Name</span> <input name="name" maxlength="60"></label>
      <label><span data-i18n="sos.message">Details</span> <textarea name="message" maxlength="500"></textarea></label>
      <label class="check"><input name="vulnerable" type="checkbox"> <span data-i18n="sos.vulnerable">Elderly, children, disabled or pregnant people</span></label>
    </fieldset>
    <p class="form-error" hidden></p>
    <footer class="dialog-foot">
      <button type="button" class="btn ghost" data-close data-i18n="action.cancel">Cancel</button>
      <button type="submit" class="btn primary" data-i18n="sos.logSave">Add to queue</button>
    </footer>
  </form>
</dialog>

<!-- ============ Emergency alerts ============ -->
<dialog id="emergency-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head"><h2>📢 <span data-i18n="em.title">Emergency alerts</span></h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="dialog-scroll">
      <form id="emergency-form" class="inline-form" style="margin-top:0">
        <h3 data-i18n="em.new">Send a new alert</h3>
        <div class="severity-pick" id="em-severity"></div>
        <label><span data-i18n="em.titleField">Title</span> <input name="title" required maxlength="100" placeholder="e.g. Evacuate low-lying areas along the Ganga"></label>
        <label><span data-i18n="em.message">What should people do?</span>
          <textarea name="message" required maxlength="1000" placeholder="Move to the nearest relief camp now. Take medicines, documents and drinking water."></textarea></label>
        <div class="row three">
          <label><span data-i18n="em.area">Area</span>
            <select name="area_mode"><option value="all" data-i18n="em.everywhere">Everywhere</option>
              <option value="place" data-i18n="em.aroundPlace">Around the selected place</option>
              <option value="point" data-i18n="em.aroundPoint">Around a point on the map</option></select></label>
          <label><span data-i18n="em.radius">Radius (km)</span> <input name="radius_km" type="number" min="0.5" max="500" step="0.5" value="10"></label>
          <label><span data-i18n="em.expires">Active for</span>
            <select name="expires_hours"><option value="3">3 h</option><option value="6">6 h</option><option value="12">12 h</option>
              <option value="24" selected>24 h</option><option value="48">48 h</option><option value="72">72 h</option><option value="168">7 days</option></select></label>
        </div>
        <input type="hidden" name="lat"><input type="hidden" name="lon"><input type="hidden" name="area_label">
        <p id="em-area-text" class="muted small"></p>
        <div class="row">
          <span class="small muted" data-i18n="em.send">Also send by:</span>
          <label class="check"><input type="checkbox" name="ch_telegram" checked> Telegram</label>
          <label class="check"><input type="checkbox" name="ch_email" checked> Email</label>
          <label class="check"><input type="checkbox" name="ch_sms" checked> SMS</label>
        </div>
        <div id="em-preview" class="em-preview"></div>
        <p class="form-error" hidden></p>
        <div class="row"><button class="btn primary danger-fill" type="submit" data-i18n="em.broadcast">Broadcast alert</button>
          <span class="muted small" data-i18n="em.hint">Shown at once on the dashboard and the public SOS page.</span></div>
      </form>
      <h3 class="section-title" data-i18n="em.recent">Recent alerts</h3>
      <div id="emergency-list"></div>
    </div>
  </div>
</dialog>

<!-- ============ Relief camps & supplies ============ -->
<dialog id="camps-dialog" class="dialog wide xwide">
  <div class="dialog-body-wrap">
    <header class="dialog-head"><h2 data-i18n="camps.title">Relief camps &amp; supplies</h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="dialog-scroll">
      <div id="camps-kpis" class="health-grid"></div>
      <h3 class="section-title" data-i18n="camps.camps">Camps</h3>
      <table class="table compact">
        <thead><tr><th data-i18n="camps.camp">Camp</th><th data-i18n="camps.occupancy">Occupancy</th><th data-i18n="camps.facilities">Facilities</th>
          <th data-i18n="camps.short">Short of</th><th></th></tr></thead>
        <tbody id="camps-table"></tbody>
      </table>
      <h3 class="section-title" data-i18n="camps.totals">Supplies across all camps</h3>
      <table class="table compact">
        <thead><tr><th data-i18n="camps.item">Item</th><th class="num" data-i18n="camps.total">Total</th><th data-i18n="camps.in">In camps</th><th data-i18n="camps.lowAt">Low at</th></tr></thead>
        <tbody id="totals-table"></tbody>
      </table>
    </div>
  </div>
</dialog>

<dialog id="resources-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head"><h2 id="res-title">Camp</h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="dialog-scroll">
      <div id="res-head" class="res-head"></div>
      <form id="occupancy-form" class="row" data-role-min="operator">
        <label class="small muted"><span data-i18n="camps.peopleNow">People in the camp now</span>
          <input name="occupancy" type="number" min="0" class="input-sm" style="width:110px"></label>
        <button class="btn small" type="submit" data-i18n="action.save">Save</button>
      </form>
      <table class="table compact" style="margin-top:12px">
        <thead><tr><th data-i18n="camps.item">Item</th><th class="num" data-i18n="camps.stock">Stock</th><th class="num" data-i18n="camps.min">Minimum</th>
          <th data-i18n="sos.status">Status</th><th data-i18n="camps.updated">Updated</th><th></th></tr></thead>
        <tbody id="res-table"></tbody>
      </table>
      <form id="res-add-form" class="inline-form" data-role-min="operator">
        <h3 data-i18n="camps.add">Add supplies</h3>
        <div class="row three">
          <label><span data-i18n="camps.item">Item</span> <input name="item" required maxlength="60" list="res-presets"></label>
          <label><span data-i18n="camps.category">Category</span> <select name="category" id="res-category"></select></label>
          <label><span data-i18n="camps.unit">Unit</span> <input name="unit" maxlength="20" placeholder="kg, litres, pieces"></label>
        </div>
        <div class="row three">
          <label><span data-i18n="camps.stock">Stock</span> <input name="quantity" type="number" min="0" step="any" required></label>
          <label><span data-i18n="camps.min">Minimum</span> <input name="min_level" type="number" min="0" step="any"></label>
          <label><span data-i18n="camps.notes">Notes</span> <input name="notes" maxlength="200"></label>
        </div>
        <datalist id="res-presets"></datalist>
        <p class="form-error" hidden></p>
        <div class="row"><button class="btn primary" type="submit" data-i18n="camps.addBtn">Add</button>
          <button type="button" id="res-kit" class="btn ghost" data-i18n="camps.kit">Add standard relief kit</button>
          <span class="muted small" data-i18n="camps.kitHint">Adds the usual items with minimums sized to the camp's capacity.</span></div>
      </form>
    </div>
  </div>
</dialog>

<!-- ============ Locate camp ============ -->
<dialog id="locate-dialog" class="dialog wide">
  <div class="dialog-body-wrap">
    <header class="dialog-head"><h2>🏠 <span data-i18n="locate.title">Nearest relief camps</span></h2><button type="button" class="icon-btn" data-close aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="dialog-scroll">
      <p id="locate-from" class="muted small"></p>
      <div id="locate-list"></div>
    </div>
  </div>
</dialog>

<div id="toasts" class="toasts" aria-live="polite"></div>
</body>
</html>
'''


# ============================================================================
# PAGE TEMPLATE: login.html
# ============================================================================

LOGIN_HTML = r'''<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ "Set up FloodGuard AI" if setup else "Sign in · FloodGuard AI" }}</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M16 3C11 10 7 14.5 7 19a9 9 0 0 0 18 0c0-4.5-4-9-9-16z' fill='%23338ced'/%3E%3C/svg%3E">
  <script>
    document.documentElement.dataset.theme = localStorage.getItem("fg-theme") ||
      (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  </script>
  <link rel="stylesheet" href="{{ url_for('static', filename='app.css') }}?v={{ version }}">
  <style>
    body { overflow: auto; }
    .auth-wrap { min-height: 100vh; display: grid; grid-template-columns: 1.1fr 1fr; }
    .auth-hero {
      position: relative; overflow: hidden; padding: 56px;
      display: flex; flex-direction: column; justify-content: space-between;
      background: radial-gradient(120% 90% at 0% 100%, rgba(51, 140, 237, .35), transparent 60%),
                  linear-gradient(160deg, #0b1a2e, #0e1015 70%);
      color: #eceff4;
    }
    .auth-hero svg.waves { position: absolute; left: 0; right: 0; bottom: 0; width: 100%; height: 45%; opacity: .5; }
    .auth-hero h1 { font-size: 40px; line-height: 1.1; max-width: 460px; margin-top: 18vh; }
    .auth-hero p { color: #9aa3b2; max-width: 440px; font-size: 15px; }
    .auth-hero ul { list-style: none; padding: 0; margin: 22px 0 0; display: grid; gap: 10px; color: #c9d1dc; position: relative; }
    .auth-hero li::before { content: "✓"; color: #338ced; font-weight: 700; margin-right: 10px; }
    .auth-panel { display: grid; place-items: center; padding: 40px 24px; background: var(--bg); }
    .auth-card { width: min(400px, 100%); }
    .auth-card h2 { font-size: 24px; margin-bottom: 6px; }
    .auth-card p.lead { color: var(--text-2); margin: 0 0 24px; }
    .field { display: grid; gap: 6px; margin-bottom: 14px; font-size: 13px; color: var(--text-2); }
    .field input {
      height: 42px; padding: 0 12px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text); font: inherit; font-size: 14px;
    }
    .field input:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
    .pw-wrap { position: relative; }
    .pw-wrap input { width: 100%; padding-right: 64px; }
    .pw-toggle { position: absolute; right: 6px; top: 6px; height: 30px; border: 0; background: transparent; color: var(--text-2); cursor: pointer; font-size: 12px; }
    .strength { height: 4px; border-radius: 3px; background: var(--surface-3); overflow: hidden; margin-top: 2px; }
    .strength span { display: block; height: 100%; width: 0; transition: width .3s, background .3s; }
    .auth-card .btn.primary { width: 100%; height: 44px; font-size: 15px; margin-top: 6px; }
    .auth-foot { margin-top: 22px; font-size: 12px; color: var(--text-3); text-align: center; }
    .auth-error { display: none; margin-bottom: 14px; padding: 10px 12px; border-radius: 10px; background: rgba(220, 60, 61, .12); color: var(--severe); font-size: 13px; }
    .auth-brand { display: flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 600; position: relative; }
    .auth-brand b { color: #338ced; }
    .auth-brand svg { width: 30px; height: 30px; color: #338ced; }
    @media (max-width: 860px) { .auth-wrap { grid-template-columns: 1fr; } .auth-hero { display: none; } }
  </style>
</head>
<body>
<div class="auth-wrap">
  <section class="auth-hero">
    <div class="auth-brand">
      <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 3C11 10 7 14.5 7 19a9 9 0 0 0 18 0c0-4.5-4-9-9-16z" fill="currentColor"/></svg>
      <span>FloodGuard <b>AI</b></span>
    </div>
    <div style="position:relative">
      <h1>See floods coming, days ahead.</h1>
      <p>Live rain, soil and river data, explained in one risk score. Alerts reach your team on Telegram, email and SMS.</p>
      <ul>
        <li>Explainable risk score for any place</li>
        <li>Machine-learning river forecasts</li>
        <li>Flood zones, shelters and evacuation sheets</li>
      </ul>
    </div>
    <svg class="waves" viewBox="0 0 800 300" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 160 C150 110 250 210 400 160 S650 110 800 160 V300 H0Z" fill="rgba(51,140,237,.25)"/>
      <path d="M0 200 C160 160 260 250 420 205 S660 160 800 205 V300 H0Z" fill="rgba(51,140,237,.35)"/>
      <path d="M0 240 C170 210 280 280 440 245 S680 210 800 245 V300 H0Z" fill="rgba(51,140,237,.5)"/>
    </svg>
  </section>

  <section class="auth-panel">
    <form id="auth-form" class="auth-card" autocomplete="on" novalidate>
      {% if setup %}
      <h2>Welcome to FloodGuard AI</h2>
      <p class="lead">Create the administrator account. You can add more people later, as viewers, operators or administrators.</p>
      {% else %}
      <h2>Sign in</h2>
      <p class="lead">Use the account your FloodGuard administrator gave you.</p>
      {% endif %}

      <div id="auth-error" class="auth-error" role="alert"></div>

      <label class="field">User name
        <input name="username" autocomplete="username" required autofocus spellcheck="false" minlength="3" maxlength="32">
      </label>
      <label class="field">Password
        <span class="pw-wrap">
          <input name="password" type="password" autocomplete="{{ 'new-password' if setup else 'current-password' }}" required>
          <button type="button" class="pw-toggle" data-toggle="password">Show</button>
        </span>
        {% if setup %}<span class="strength"><span id="strength-bar"></span></span>
        <span id="strength-text" class="small muted">At least 8 characters, with a letter and a number.</span>{% endif %}
      </label>
      {% if setup %}
      <label class="field">Confirm password
        <input name="confirm" type="password" autocomplete="new-password" required>
      </label>
      {% endif %}
      <button class="btn primary" type="submit">{{ "Create account and start" if setup else "Sign in" }}</button>
      <p class="auth-foot">FloodGuard AI v{{ version }} · Not an official warning service</p>
    </form>
  </section>
</div>

<script>
(() => {
  "use strict";
  const setup = {{ "true" if setup else "false" }};
  const form = document.getElementById("auth-form");
  const errorBox = document.getElementById("auth-error");

  function showError(message) {
    errorBox.textContent = message;
    errorBox.style.display = "block";
  }

  form.querySelectorAll("[data-toggle]").forEach((btn) => btn.addEventListener("click", () => {
    const input = form.elements[btn.dataset.toggle];
    input.type = input.type === "password" ? "text" : "password";
    btn.textContent = input.type === "password" ? "Show" : "Hide";
  }));

  if (setup) {
    const bar = document.getElementById("strength-bar");
    const text = document.getElementById("strength-text");
    form.elements.password.addEventListener("input", (e) => {
      const pw = e.target.value;
      let score = 0;
      if (pw.length >= 8) score++;
      if (pw.length >= 12) score++;
      if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score++;
      if (/\d/.test(pw)) score++;
      if (/[^A-Za-z0-9]/.test(pw)) score++;
      const levels = [["#dc3c3d", "Too weak"], ["#dc3c3d", "Weak"], ["#f18a59", "Fair"], ["#fbb315", "Good"], ["#0aac23", "Strong"], ["#0aac23", "Very strong"]];
      bar.style.width = `${(score / 5) * 100}%`;
      bar.style.background = levels[score][0];
      text.textContent = pw ? levels[score][1] : "At least 8 characters, with a letter and a number.";
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorBox.style.display = "none";
    const data = Object.fromEntries(new FormData(form));
    if (setup && data.password !== data.confirm) { showError("The two passwords do not match."); return; }
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      const res = await fetch(setup ? "/api/auth/setup" : "/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Requested-With": "FloodGuard" },
        body: JSON.stringify(data),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.error || `Sign-in failed (${res.status})`);
      location.replace("/");
    } catch (err) {
      showError(err.message === "Failed to fetch" ? "Cannot reach the FloodGuard server." : err.message);
      button.disabled = false;
      form.elements.password.select();
    }
  });
})();
</script>
</body>
</html>
'''


# ============================================================================
# PAGE TEMPLATE: print.html
# ============================================================================

PRINT_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Evacuation sheet · FloodGuard AI</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <style>
    @page { size: A4; margin: 12mm; }
    * { box-sizing: border-box; }
    body { margin: 0; font: 13px/1.45 "Segoe UI", system-ui, Arial, sans-serif; color: #191919; background: #e9ecf1; }
    .sheet { width: 210mm; min-height: 297mm; margin: 16px auto; padding: 14mm; background: #fff; box-shadow: 0 6px 30px rgba(0,0,0,.12); }
    header { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 3px solid #191919; padding-bottom: 10px; }
    header h1 { margin: 0; font-size: 24px; }
    header .sub { color: #5d6573; }
    .badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 8px; font-weight: 700; font-size: 16px; border: 2px solid currentColor; }
    .badge i { width: 14px; height: 14px; border-radius: 3px; display: inline-block; }
    .row { display: grid; grid-template-columns: 1.4fr 1fr; gap: 14px; margin-top: 14px; }
    #map { height: 92mm; border: 1px solid #c9ced6; border-radius: 6px; }
    h2 { font-size: 15px; margin: 16px 0 8px; text-transform: uppercase; letter-spacing: .05em; }
    .box { border: 1px solid #c9ced6; border-radius: 6px; padding: 10px 12px; }
    ol { margin: 0; padding-left: 20px; }
    li { margin-bottom: 5px; }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; padding: 6px 6px; border-bottom: 1px solid #e1e5eb; vertical-align: top; }
    th { font-size: 11px; color: #5d6573; text-transform: uppercase; letter-spacing: .04em; }
    .contacts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .contacts div { border: 1px solid #c9ced6; border-radius: 6px; padding: 8px 10px; }
    .contacts b { display: block; font-size: 18px; }
    .muted { color: #5d6573; }
    footer { margin-top: 16px; font-size: 10.5px; color: #5d6573; border-top: 1px solid #e1e5eb; padding-top: 8px; }
    .toolbar { position: fixed; top: 12px; right: 12px; display: flex; gap: 8px; }
    .toolbar button { padding: 9px 14px; border-radius: 8px; border: 0; background: #257de0; color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
    .toolbar button.secondary { background: #fff; color: #191919; border: 1px solid #c9ced6; }
    .notes { height: 26mm; }
    @media print { body { background: #fff; } .sheet { margin: 0; box-shadow: none; width: auto; min-height: 0; padding: 0; } .toolbar { display: none; } }
  </style>
</head>
<body>
<div class="toolbar">
  <button class="secondary" onclick="history.length > 1 ? history.back() : window.close()">Back</button>
  <button onclick="window.print()">Print</button>
</div>
<main class="sheet">
  <header>
    <div>
      <h1 id="title">Flood evacuation sheet</h1>
      <div class="sub" id="place">Loading…</div>
    </div>
    <div style="text-align:right">
      <div id="badge" class="badge"><i></i><span>…</span></div>
      <div class="sub" id="stamp" style="margin-top:6px"></div>
    </div>
  </header>

  <p id="headline" style="font-size:15px;font-weight:600;margin:12px 0 0"></p>

  <div class="row">
    <div id="map"></div>
    <div>
      <h2 style="margin-top:0">What to do now</h2>
      <div class="box"><ol id="actions"></ol></div>
    </div>
  </div>

  <h2>Nearest shelters</h2>
  <table>
    <thead><tr><th>Shelter</th><th>Distance</th><th>Capacity</th><th>Contact / address</th></tr></thead>
    <tbody id="shelters"><tr><td colspan="4" class="muted">Loading…</td></tr></tbody>
  </table>

  <h2>Emergency numbers (India)</h2>
  <div class="contacts">
    <div>Emergency<b>112</b></div>
    <div>Disaster helpline (NDMA)<b>1078</b></div>
    <div>Ambulance<b>108</b></div>
  </div>

  <h2>Family meeting point and notes</h2>
  <div class="box notes"></div>

  <footer>
    Generated by FloodGuard AI from live Open-Meteo / GloFAS data. This sheet is a planning aid, not an official
    order: always follow instructions from the district administration, police and NDRF.
  </footer>
</main>

<script>
(async () => {
  "use strict";
  const id = {{ location_id }};
  const colors = { low: "#0aac23", moderate: "#fbb315", high: "#f18a59", severe: "#dc3c3d" };
  const lang = localStorage.getItem("fg-lang") || "en";
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let data;
  try {
    const res = await fetch(`/api/locations/${id}/analysis?lang=${lang}`);
    data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load data");
  } catch (err) {
    document.getElementById("place").textContent = err.message;
    return;
  }
  const { location: loc, analysis: a, shelters } = data;
  document.title = `Evacuation sheet · ${loc.name}`;
  document.getElementById("place").textContent = [loc.name, loc.admin1, loc.country].filter(Boolean).join(", ");
  document.getElementById("stamp").textContent = new Date().toLocaleString();
  const badge = document.getElementById("badge");
  badge.style.color = colors[a.level];
  badge.querySelector("i").style.background = colors[a.level];
  badge.querySelector("span").textContent = `${a.level_label.toUpperCase()} RISK · ${a.score}/100`;
  document.getElementById("headline").textContent = a.headline;
  document.getElementById("actions").innerHTML = a.actions.map((t) => `<li>${esc(t)}</li>`).join("");
  document.getElementById("shelters").innerHTML = shelters.length ? shelters.map((s) => `
    <tr><td><b>${esc(s.name)}</b>${s.notes ? `<br><span class="muted">${esc(s.notes)}</span>` : ""}</td>
      <td>${s.distance_km.toFixed(1)} km ${esc(s.compass)}<br><span class="muted">~${s.walk_minutes} min on foot</span></td>
      <td>${s.capacity ? s.capacity.toLocaleString() : "–"}</td>
      <td>${esc(s.contact || "")}${s.contact && s.address ? "<br>" : ""}${esc(s.address || "")}</td></tr>`).join("")
    : '<tr><td colspan="4" class="muted">No shelters have been added within 50 km. Ask your local authority for the nearest relief camp.</td></tr>';

  const map = L.map("map", { zoomControl: false, attributionControl: true });
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "© OpenStreetMap contributors" }).addTo(map);
  const points = [[loc.lat, loc.lon]];
  L.circleMarker([loc.lat, loc.lon], { radius: 10, color: "#fff", weight: 3, fillColor: colors[a.level], fillOpacity: 1 })
    .addTo(map).bindTooltip("You are here", { permanent: true, direction: "top", offset: [0, -10] });
  shelters.forEach((s, i) => {
    points.push([s.lat, s.lon]);
    L.marker([s.lat, s.lon], {
      icon: L.divIcon({ className: "", html: `<div style="background:#257de0;color:#fff;border:2px solid #fff;border-radius:50%;width:24px;height:24px;display:grid;place-items:center;font-weight:700;box-shadow:0 1px 4px rgba(0,0,0,.4)">${i + 1}</div>`, iconSize: [24, 24] }),
    }).addTo(map).bindTooltip(esc(s.name), { permanent: true, direction: "right", offset: [12, 0] });
    L.polyline([[loc.lat, loc.lon], [s.lat, s.lon]], { color: "#257de0", weight: 2, dashArray: "6 6" }).addTo(map);
  });
  try {
    const zr = await fetch("/api/zones");
    const zd = await zr.json();
    zd.zones.forEach((z) => L.polygon(z.polygon, { color: z.color, weight: 2, fillOpacity: 0.15 }).addTo(map));
  } catch { /* zones are optional on the sheet */ }
  if (points.length > 1) map.fitBounds(points, { padding: [40, 40], maxZoom: 15 });
  else map.setView(points[0], 13);
})();
</script>
</body>
</html>
'''


# ============================================================================
# PAGE TEMPLATE: sos.html
# ============================================================================

SOS_HTML = r'''<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#0e1015">
  <title>Flood help · SOS and relief camps</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='14' fill='%23dc3c3d'/%3E%3Ctext x='16' y='21' font-size='11' font-family='Arial' font-weight='700' text-anchor='middle' fill='white'%3ESOS%3C/text%3E%3C/svg%3E">
  <script>
    document.documentElement.dataset.theme = localStorage.getItem("fg-theme") ||
      (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  </script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin="" defer></script>
  <link rel="stylesheet" href="{{ url_for('static', filename='app.css') }}?v={{ version }}">
  <style>
    body { overflow: auto; font-size: 15px; }
    .sos-top {
      position: sticky; top: 0; z-index: 1000; display: flex; align-items: center; gap: 10px;
      padding: 10px 16px; background: var(--surface); border-bottom: 1px solid var(--border);
    }
    .sos-top .brand { font-weight: 700; display: flex; align-items: center; gap: 8px; flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; }
    html, body { overflow-x: hidden; }
    .sos-top .brand span { display: inline !important; }
    .sos-top .brand b { color: var(--severe); }
    .call-btn {
      display: inline-flex; align-items: center; gap: 6px; height: 36px; padding: 0 12px; border-radius: 10px;
      background: var(--severe); color: #fff !important; font-weight: 700; text-decoration: none !important; white-space: nowrap;
    }
    .call-btn.secondary { background: var(--surface-2); color: var(--text) !important; border: 1px solid var(--border); }
    .wrap { max-width: 760px; margin: 0 auto; padding: 16px 16px 60px; display: grid; gap: 14px; }
    .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 16px; }
    .panel h2 { font-size: 17px; margin-bottom: 10px; }
    .alert-box { border-radius: 14px; padding: 14px 16px; border: 1px solid; }
    .alert-box h3 { font-size: 16px; margin-bottom: 4px; }
    .alert-box p { margin: 0; white-space: pre-line; }
    .alert-box .meta { font-size: 12.5px; opacity: .8; margin-top: 6px; }
    .big-actions { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .big-btn {
      display: grid; place-items: center; gap: 4px; min-height: 120px; border-radius: 18px; border: 0;
      font: inherit; font-size: 18px; font-weight: 750; cursor: pointer; color: #fff; text-align: center; padding: 14px;
    }
    .big-btn small { font-size: 12.5px; font-weight: 500; opacity: .9; }
    .big-btn.sos { background: linear-gradient(160deg, #e5484d, #b4232a); box-shadow: 0 10px 30px rgba(220, 60, 61, .35); }
    .big-btn.camp { background: linear-gradient(160deg, #2f8df0, #1d63b8); box-shadow: 0 10px 30px rgba(51, 140, 237, .3); }
    .big-btn:focus-visible { outline: 3px solid var(--text); outline-offset: 2px; }
    .sos-map { height: 260px; border-radius: 12px; overflow: hidden; border: 1px solid var(--border); }
    .loc-line { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 10px; font-size: 13.5px; }
    .loc-line .muted { flex: 1; min-width: 180px; }
    .needs { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; }
    .need {
      display: flex; align-items: center; gap: 8px; padding: 12px; border-radius: 12px; cursor: pointer;
      background: var(--surface-2); border: 2px solid transparent; font-weight: 600; font-size: 14px; user-select: none;
    }
    .need input { width: 18px; height: 18px; accent-color: var(--severe); }
    .need:has(input:checked) { border-color: var(--severe); background: rgba(220, 60, 61, .12); }
    .form-grid { display: grid; gap: 12px; margin-top: 14px; }
    .form-grid label { display: grid; gap: 5px; font-size: 13px; color: var(--text-2); }
    .form-grid input, .form-grid textarea {
      height: 44px; padding: 0 12px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--surface-2); color: var(--text); font: inherit; font-size: 15px;
    }
    .form-grid textarea { height: 80px; padding: 10px 12px; resize: vertical; }
    .form-grid input:focus, .form-grid textarea:focus { outline: none; border-color: var(--accent); }
    .stepper { display: flex; align-items: center; gap: 8px; }
    .stepper button { width: 44px; height: 44px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-size: 20px; cursor: pointer; }
    .stepper input { width: 80px; text-align: center; }
    .check-line { display: flex !important; align-items: center; gap: 10px; color: var(--text) !important; font-size: 14px !important; }
    .check-line input { width: 20px; height: 20px; accent-color: var(--severe); }
    .submit-sos { height: 56px; border-radius: 14px; border: 0; background: var(--severe); color: #fff; font: inherit; font-size: 17px; font-weight: 750; cursor: pointer; }
    .submit-sos:disabled { opacity: .6; cursor: wait; }
    .camp { border: 1px solid var(--border); border-radius: 14px; padding: 14px; display: grid; gap: 8px; }
    .camp + .camp { margin-top: 10px; }
    .camp-head { display: flex; align-items: flex-start; gap: 10px; }
    .camp-head .rank { flex: none; width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center; background: rgba(10, 172, 35, .16); font-weight: 700; }
    .camp-head .name { font-weight: 700; font-size: 15.5px; }
    .state { font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 99px; white-space: nowrap; }
    .state.open { background: rgba(10, 172, 35, .16); }
    .state.nearly_full { background: rgba(251, 179, 21, .2); }
    .state.full, .state.closed { background: rgba(220, 60, 61, .18); }
    .tags { display: flex; flex-wrap: wrap; gap: 6px; }
    .tag { font-size: 12px; padding: 3px 8px; border-radius: 7px; background: var(--surface-2); }
    .tag.ok::before, .tag.low::before, .tag.out::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 2px; margin-right: 5px; }
    .tag.ok::before { background: var(--low); }
    .tag.low::before { background: var(--moderate); }
    .tag.out::before { background: var(--severe); }
    .camp-actions { display: flex; gap: 8px; flex-wrap: wrap; }
    .camp-actions a, .camp-actions button { flex: 1; min-width: 110px; justify-content: center; height: 40px; }
    .res-table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .res-table td { padding: 5px 4px; border-top: 1px solid var(--border); }
    .steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 12px 0; }
    .step { text-align: center; font-size: 12px; color: var(--text-3); }
    .step::before { content: ""; display: block; height: 6px; border-radius: 3px; background: var(--surface-3); margin-bottom: 6px; }
    .step.done { color: var(--text); font-weight: 600; }
    .step.done::before { background: var(--low); }
    .ref { font-family: var(--mono); font-size: 20px; font-weight: 700; letter-spacing: .04em; }
    .note-box { background: var(--accent-soft); border-left: 3px solid var(--accent); padding: 10px 12px; border-radius: 8px; margin-top: 10px; }
    .tips { margin: 0; padding-left: 18px; display: grid; gap: 4px; }
    .err { padding: 10px 12px; border-radius: 10px; background: rgba(220, 60, 61, .14); color: var(--severe); font-weight: 600; }
    .you-dot { width: 18px; height: 18px; border-radius: 50%; background: var(--accent); border: 3px solid #fff; box-shadow: 0 0 0 6px rgba(51, 140, 237, .3); }
    @media (max-width: 520px) {
      .big-actions { grid-template-columns: 1fr; }
      .big-btn { min-height: 90px; }
      .sos-top .label-long { display: none; }
    }
  </style>
</head>
<body>
<header class="sos-top">
  <div class="brand"><b>SOS</b> <span data-t="title">Flood help</span></div>
  <select id="lang" class="lang-select" aria-label="Language">
    <option value="en">EN</option><option value="hi">हिन्दी</option><option value="ta">தமிழ்</option>
  </select>
  <a class="call-btn" href="tel:112">📞 112</a>
  <a class="call-btn secondary" href="tel:1078"><span class="label-long">NDMA </span>1078</a>
</header>

<main class="wrap">
  <div id="off" class="panel" hidden>
    <h2 data-t="offTitle">This service is switched off</h2>
    <p data-t="offBody">Call 112 for emergencies, or the NDMA helpline 1078.</p>
  </div>

  <div id="alerts"></div>

  <!-- request already sent: status -->
  <section id="status-panel" class="panel" hidden>
    <h2 data-t="statusTitle">Your SOS request</h2>
    <div class="row"><span class="ref" id="st-ref">SOS-00000</span><span class="spacer"></span><span id="st-time" class="muted small"></span></div>
    <div class="steps" id="st-steps"></div>
    <p id="st-text" style="margin:0"></p>
    <div id="st-note" class="note-box" hidden></div>
    <div class="row" style="margin-top:12px">
      <button id="st-safe" class="btn">✅ <span data-t="imSafe">I am safe now</span></button>
      <button id="st-new" class="btn ghost" data-t="newRequest">Send a new request</button>
    </div>
  </section>

  <section id="start" class="big-actions">
    <button id="go-sos" class="big-btn sos">🆘 <span data-t="sendSos">Send SOS</span><small data-t="sendSosSub">Ask rescuers for help</small></button>
    <button id="go-camp" class="big-btn camp">🏠 <span data-t="findCamp">Find a relief camp</span><small data-t="findCampSub">Nearest camps, space and supplies</small></button>
  </section>

  <section class="panel">
    <h2 data-t="whereTitle">Your location</h2>
    <div id="map" class="sos-map" aria-label="Map"></div>
    <div class="loc-line">
      <span id="loc-text" class="muted" data-t="locNone">Location not found yet.</span>
      <button id="locate" class="btn small">📍 <span data-t="useGps">Use my location</span></button>
    </div>
    <p class="muted small" style="margin:6px 0 0" data-t="locHint">Not right? Tap the map or drag the blue dot to where you are.</p>
  </section>

  <!-- SOS form -->
  <section id="sos-panel" class="panel" hidden>
    <h2 data-t="sosTitle">What help do you need?</h2>
    <form id="sos-form">
      <div class="needs" id="needs"></div>
      <div class="form-grid">
        <label><span data-t="people">How many people are with you?</span>
          <div class="stepper"><button type="button" data-step="-1" aria-label="Fewer">−</button>
            <input name="people" type="number" min="1" max="500" value="1" inputmode="numeric">
            <button type="button" data-step="1" aria-label="More">+</button></div>
        </label>
        <label class="check-line"><input type="checkbox" name="vulnerable"> <span data-t="vulnerable">Elderly, children, disabled or pregnant people are with me</span></label>
        <label><span data-t="phone">Phone number (rescuers will call you)</span>
          <input name="phone" type="tel" inputmode="tel" autocomplete="tel" placeholder="+91 98765 43210" maxlength="24"></label>
        <label><span data-t="name">Your name (optional)</span><input name="name" autocomplete="name" maxlength="60"></label>
        <label><span data-t="message">Landmark, floor, or what is happening</span>
          <textarea name="message" maxlength="500" data-tp="messagePh" placeholder="e.g. 2nd floor of blue house behind the temple, water rising"></textarea></label>
        <div id="sos-error" class="err" hidden></div>
        <button class="submit-sos" type="submit">🆘 <span data-t="submit">Send SOS now</span></button>
        <p class="muted small" style="margin:0" data-t="privacy">Your phone number and location are shared only with the relief coordinators.</p>
      </div>
    </form>
  </section>

  <!-- camps -->
  <section id="camp-panel" class="panel" hidden>
    <h2 data-t="campsTitle">Nearest relief camps</h2>
    <div id="camps"></div>
  </section>

  <section class="panel">
    <h2 data-t="tipsTitle">Stay safe</h2>
    <ul class="tips">
      <li data-t="tip1">Move to the highest floor or roof if water is rising. Do not go into the attic without a way out.</li>
      <li data-t="tip2">Do not walk or drive through flowing water: 15 cm can knock you down, 60 cm can sweep a car away.</li>
      <li data-t="tip3">Switch off electricity at the main switch if water is entering the house.</li>
      <li data-t="tip4">Keep your phone charged, and use SMS instead of calls when networks are busy.</li>
      <li data-t="tip5">Carry medicines, documents, drinking water and a torch.</li>
    </ul>
  </section>
  <p class="muted small" style="text-align:center">FloodGuard AI v{{ version }} · <span data-t="footer">Not an official warning service. Always follow your district administration.</span></p>
</main>

<script>
"use strict";
const TXT = {
  en: {
    title: "Flood help", offTitle: "This service is switched off", offBody: "Call 112 for emergencies, or the NDMA helpline 1078.",
    statusTitle: "Your SOS request", imSafe: "I am safe now", newRequest: "Send a new request",
    sendSos: "Send SOS", sendSosSub: "Ask rescuers for help", findCamp: "Find a relief camp", findCampSub: "Nearest camps, space and supplies",
    whereTitle: "Your location", locNone: "Location not found yet.", useGps: "Use my location",
    locHint: "Not right? Tap the map or drag the blue dot to where you are.",
    locFound: "Location found (±{m} m).", locManual: "Location set on the map.", locDenied: "Location access was blocked. Tap your position on the map instead.",
    locFinding: "Finding your location…",
    sosTitle: "What help do you need?", people: "How many people are with you?",
    vulnerable: "Elderly, children, disabled or pregnant people are with me",
    phone: "Phone number (rescuers will call you)", name: "Your name (optional)", message: "Landmark, floor, or what is happening",
    messagePh: "e.g. 2nd floor of blue house behind the temple, water rising",
    submit: "Send SOS now", sending: "Sending…", privacy: "Your phone number and location are shared only with the relief coordinators.",
    needLocation: "Set your location first: press “Use my location” or tap the map.",
    offline: "Could not send. Call 112 now, or try again when you have signal.",
    campsTitle: "Nearest relief camps", noCamps: "No relief camps are registered within 100 km. Call 112 or 1078.",
    campsNeedLoc: "Set your location to see the nearest camps.",
    st_open: "Received", st_acknowledged: "Seen by coordinators", st_dispatched: "Help on the way", st_resolved: "Resolved",
    stText_open: "Your request has been received. Stay where you are if it is safe, and keep your phone on.",
    stText_acknowledged: "Coordinators have seen your request and are arranging help.",
    stText_dispatched: "A rescue team is on the way{team}. Make yourself visible: wave cloth or use a torch.",
    stText_resolved: "This request is marked as resolved.", stText_cancelled: "You marked yourself safe. Send a new request if you need help again.",
    team: " ({team})", sentAt: "Sent {time}", safeConfirm: "Mark yourself safe? Rescuers will stop looking for you.",
    open: "Open", nearly_full: "Nearly full", full: "Full", closed: "Closed",
    free: "{n} places free", km: "{km} km {dir} · {min} min walk", call: "Call", directions: "Directions", supplies: "Supplies",
    facilities: "Facilities", ok: "available", low: "running low", out: "out of stock",
    tipsTitle: "Stay safe",
    tip1: "Move to the highest floor or roof if water is rising. Do not go into the attic without a way out.",
    tip2: "Do not walk or drive through flowing water: 15 cm can knock you down, 60 cm can sweep a car away.",
    tip3: "Switch off electricity at the main switch if water is entering the house.",
    tip4: "Keep your phone charged, and use SMS instead of calls when networks are busy.",
    tip5: "Carry medicines, documents, drinking water and a torch.",
    footer: "Not an official warning service. Always follow your district administration.",
    until: "until {time}", area: "Within {km} km of {place}",
    need_rescue: "Trapped / rescue", need_medical: "Medical emergency", need_evacuation: "Help to evacuate", need_food: "Food",
    need_water: "Drinking water", need_shelter: "Shelter", need_other: "Other help",
    fac_medical: "Medical aid", fac_food: "Cooked food", fac_water: "Drinking water", fac_power: "Phone charging",
    fac_toilets: "Toilets", fac_women_children: "Women & children space", fac_accessible: "Wheelchair access", fac_pets: "Pets allowed",
    cat_water: "Water", cat_food: "Food", cat_medical: "Medical", cat_shelter: "Bedding", cat_hygiene: "Hygiene", cat_rescue: "Rescue", cat_other: "Other",
  },
  hi: {
    title: "बाढ़ सहायता", offTitle: "यह सेवा बंद है", offBody: "आपातकाल में 112 या NDMA हेल्पलाइन 1078 पर कॉल करें।",
    statusTitle: "आपका SOS अनुरोध", imSafe: "मैं अब सुरक्षित हूँ", newRequest: "नया अनुरोध भेजें",
    sendSos: "SOS भेजें", sendSosSub: "बचाव दल से मदद माँगें", findCamp: "राहत शिविर खोजें", findCampSub: "नज़दीकी शिविर, जगह और सामान",
    whereTitle: "आपकी जगह", locNone: "अभी जगह नहीं मिली।", useGps: "मेरी जगह इस्तेमाल करें",
    locHint: "सही नहीं? नक्शे पर टैप करें या नीले बिंदु को अपनी जगह पर खींचें।",
    locFound: "जगह मिल गई (±{m} मी)।", locManual: "जगह नक्शे पर तय की गई।", locDenied: "जगह की अनुमति नहीं मिली। नक्शे पर अपनी जगह टैप करें।",
    locFinding: "आपकी जगह खोजी जा रही है…",
    sosTitle: "आपको किस मदद की ज़रूरत है?", people: "आपके साथ कितने लोग हैं?",
    vulnerable: "मेरे साथ बुज़ुर्ग, बच्चे, दिव्यांग या गर्भवती लोग हैं",
    phone: "फ़ोन नंबर (बचाव दल आपको कॉल करेगा)", name: "आपका नाम (वैकल्पिक)", message: "पहचान चिह्न, मंज़िल, या क्या हो रहा है",
    messagePh: "जैसे: मंदिर के पीछे नीले घर की दूसरी मंज़िल, पानी बढ़ रहा है",
    submit: "अभी SOS भेजें", sending: "भेजा जा रहा है…", privacy: "आपका फ़ोन नंबर और जगह केवल राहत समन्वयकों के साथ साझा होती है।",
    needLocation: "पहले अपनी जगह तय करें: “मेरी जगह इस्तेमाल करें” दबाएँ या नक्शे पर टैप करें।",
    offline: "भेजा नहीं जा सका। अभी 112 पर कॉल करें, या सिग्नल मिलने पर फिर कोशिश करें।",
    campsTitle: "नज़दीकी राहत शिविर", noCamps: "100 किमी के भीतर कोई राहत शिविर दर्ज नहीं है। 112 या 1078 पर कॉल करें।",
    campsNeedLoc: "नज़दीकी शिविर देखने के लिए अपनी जगह तय करें।",
    st_open: "प्राप्त", st_acknowledged: "समन्वयकों ने देखा", st_dispatched: "मदद रास्ते में", st_resolved: "हल हुआ",
    stText_open: "आपका अनुरोध मिल गया है। सुरक्षित हो तो वहीं रहें और फ़ोन चालू रखें।",
    stText_acknowledged: "समन्वयकों ने आपका अनुरोध देख लिया है और मदद का इंतज़ाम कर रहे हैं।",
    stText_dispatched: "बचाव दल रास्ते में है{team}। खुद को दिखाई देने लायक बनाएँ: कपड़ा हिलाएँ या टॉर्च जलाएँ।",
    stText_resolved: "यह अनुरोध हल हो गया है।", stText_cancelled: "आपने खुद को सुरक्षित बताया। फिर ज़रूरत हो तो नया अनुरोध भेजें।",
    team: " ({team})", sentAt: "{time} पर भेजा", safeConfirm: "खुद को सुरक्षित बताएँ? बचाव दल आपकी तलाश बंद कर देगा।",
    open: "खुला", nearly_full: "लगभग भरा", full: "भरा हुआ", closed: "बंद",
    free: "{n} जगह खाली", km: "{km} किमी {dir} · {min} मिनट पैदल", call: "कॉल करें", directions: "रास्ता", supplies: "सामान",
    facilities: "सुविधाएँ", ok: "उपलब्ध", low: "कम", out: "ख़त्म",
    tipsTitle: "सुरक्षित रहें",
    tip1: "पानी बढ़ रहा हो तो सबसे ऊँची मंज़िल या छत पर जाएँ। बिना निकास वाली अटारी में न जाएँ।",
    tip2: "बहते पानी में न चलें, न गाड़ी चलाएँ: 15 सेमी पानी आपको गिरा सकता है, 60 सेमी कार बहा सकता है।",
    tip3: "घर में पानी आ रहा हो तो मेन स्विच से बिजली बंद करें।",
    tip4: "फ़ोन चार्ज रखें, और नेटवर्क व्यस्त हो तो कॉल की जगह SMS करें।",
    tip5: "दवाइयाँ, दस्तावेज़, पीने का पानी और टॉर्च साथ रखें।",
    footer: "यह आधिकारिक चेतावनी सेवा नहीं है। हमेशा ज़िला प्रशासन के निर्देश मानें।",
    until: "{time} तक", area: "{place} से {km} किमी के भीतर",
    need_rescue: "फँसे हैं / बचाव", need_medical: "चिकित्सा आपात", need_evacuation: "निकलने में मदद", need_food: "भोजन",
    need_water: "पीने का पानी", need_shelter: "आश्रय", need_other: "अन्य मदद",
    fac_medical: "चिकित्सा सहायता", fac_food: "पका भोजन", fac_water: "पीने का पानी", fac_power: "फ़ोन चार्जिंग",
    fac_toilets: "शौचालय", fac_women_children: "महिला व बच्चों का स्थान", fac_accessible: "व्हीलचेयर सुलभ", fac_pets: "पालतू जानवर अनुमत",
    cat_water: "पानी", cat_food: "भोजन", cat_medical: "दवा", cat_shelter: "बिस्तर", cat_hygiene: "स्वच्छता", cat_rescue: "बचाव", cat_other: "अन्य",
  },
  ta: {
    title: "வெள்ள உதவி", offTitle: "இந்தச் சேவை முடக்கப்பட்டுள்ளது", offBody: "அவசரத்திற்கு 112 அல்லது NDMA உதவி எண் 1078-ஐ அழைக்கவும்.",
    statusTitle: "உங்கள் SOS கோரிக்கை", imSafe: "நான் இப்போது பாதுகாப்பாக உள்ளேன்", newRequest: "புதிய கோரிக்கை அனுப்பு",
    sendSos: "SOS அனுப்பு", sendSosSub: "மீட்புக் குழுவிடம் உதவி கேளுங்கள்", findCamp: "நிவாரண முகாம் தேடு", findCampSub: "அருகிலுள்ள முகாம்கள், இடம், பொருட்கள்",
    whereTitle: "உங்கள் இருப்பிடம்", locNone: "இருப்பிடம் இன்னும் கிடைக்கவில்லை.", useGps: "என் இருப்பிடத்தைப் பயன்படுத்து",
    locHint: "சரியில்லையா? வரைபடத்தில் தட்டவும் அல்லது நீலப் புள்ளியை உங்கள் இடத்திற்கு இழுக்கவும்.",
    locFound: "இருப்பிடம் கிடைத்தது (±{m} மீ).", locManual: "இருப்பிடம் வரைபடத்தில் அமைக்கப்பட்டது.", locDenied: "இருப்பிட அனுமதி தடுக்கப்பட்டது. வரைபடத்தில் உங்கள் இடத்தைத் தட்டவும்.",
    locFinding: "உங்கள் இருப்பிடத்தைத் தேடுகிறது…",
    sosTitle: "உங்களுக்கு என்ன உதவி தேவை?", people: "உங்களுடன் எத்தனை பேர் உள்ளனர்?",
    vulnerable: "என்னுடன் முதியோர், குழந்தைகள், மாற்றுத்திறனாளிகள் அல்லது கர்ப்பிணிகள் உள்ளனர்",
    phone: "தொலைபேசி எண் (மீட்புக் குழு அழைக்கும்)", name: "உங்கள் பெயர் (விருப்பம்)", message: "அடையாளம், மாடி, அல்லது என்ன நடக்கிறது",
    messagePh: "எ.கா. கோயிலுக்குப் பின்னால் நீல வீட்டின் 2வது மாடி, தண்ணீர் உயர்கிறது",
    submit: "இப்போதே SOS அனுப்பு", sending: "அனுப்புகிறது…", privacy: "உங்கள் எண்ணும் இருப்பிடமும் நிவாரண ஒருங்கிணைப்பாளர்களுடன் மட்டுமே பகிரப்படும்.",
    needLocation: "முதலில் இருப்பிடத்தை அமைக்கவும்: “என் இருப்பிடத்தைப் பயன்படுத்து” அழுத்தவும் அல்லது வரைபடத்தில் தட்டவும்.",
    offline: "அனுப்ப முடியவில்லை. இப்போதே 112-ஐ அழைக்கவும், அல்லது சிக்னல் கிடைத்ததும் மீண்டும் முயலவும்.",
    campsTitle: "அருகிலுள்ள நிவாரண முகாம்கள்", noCamps: "100 கிமீ-க்குள் நிவாரண முகாம்கள் பதிவு செய்யப்படவில்லை. 112 அல்லது 1078-ஐ அழைக்கவும்.",
    campsNeedLoc: "அருகிலுள்ள முகாம்களைப் பார்க்க இருப்பிடத்தை அமைக்கவும்.",
    st_open: "பெறப்பட்டது", st_acknowledged: "ஒருங்கிணைப்பாளர்கள் பார்த்தனர்", st_dispatched: "உதவி வருகிறது", st_resolved: "தீர்க்கப்பட்டது",
    stText_open: "உங்கள் கோரிக்கை பெறப்பட்டது. பாதுகாப்பாக இருந்தால் அங்கேயே இருங்கள், தொலைபேசியை இயக்கத்தில் வையுங்கள்.",
    stText_acknowledged: "ஒருங்கிணைப்பாளர்கள் உங்கள் கோரிக்கையைப் பார்த்து உதவியை ஏற்பாடு செய்கின்றனர்.",
    stText_dispatched: "மீட்புக் குழு வருகிறது{team}. உங்களைத் தெரியும்படி செய்யுங்கள்: துணியை அசைக்கவும் அல்லது டார்ச் பயன்படுத்தவும்.",
    stText_resolved: "இந்தக் கோரிக்கை தீர்க்கப்பட்டது.", stText_cancelled: "நீங்கள் பாதுகாப்பாக உள்ளதாகக் குறித்தீர்கள். மீண்டும் உதவி தேவைப்பட்டால் புதிய கோரிக்கை அனுப்பவும்.",
    team: " ({team})", sentAt: "{time} அனுப்பப்பட்டது", safeConfirm: "பாதுகாப்பாக உள்ளதாகக் குறிக்கவா? மீட்புக் குழு உங்களைத் தேடுவதை நிறுத்தும்.",
    open: "திறந்துள்ளது", nearly_full: "கிட்டத்தட்ட நிரம்பியது", full: "நிரம்பியது", closed: "மூடப்பட்டது",
    free: "{n} இடங்கள் காலி", km: "{km} கிமீ {dir} · {min} நிமிட நடை", call: "அழை", directions: "வழி", supplies: "பொருட்கள்",
    facilities: "வசதிகள்", ok: "உள்ளது", low: "குறைவு", out: "இல்லை",
    tipsTitle: "பாதுகாப்பாக இருங்கள்",
    tip1: "தண்ணீர் உயர்ந்தால் மிக உயர்ந்த மாடி அல்லது கூரைக்குச் செல்லுங்கள். வெளியேற வழியில்லாத பரணுக்குச் செல்ல வேண்டாம்.",
    tip2: "ஓடும் தண்ணீரில் நடக்கவோ வாகனம் ஓட்டவோ வேண்டாம்: 15 செமீ உங்களை வீழ்த்தும், 60 செமீ காரை அடித்துச் செல்லும்.",
    tip3: "வீட்டுக்குள் தண்ணீர் வந்தால் மெயின் சுவிட்சில் மின்சாரத்தை அணைக்கவும்.",
    tip4: "தொலைபேசியை சார்ஜில் வையுங்கள்; நெட்வொர்க் நெரிசலில் அழைப்புக்குப் பதில் SMS பயன்படுத்துங்கள்.",
    tip5: "மருந்துகள், ஆவணங்கள், குடிநீர், டார்ச் எடுத்துச் செல்லுங்கள்.",
    footer: "இது அதிகாரப்பூர்வ எச்சரிக்கைச் சேவை அல்ல. மாவட்ட நிர்வாகத்தின் அறிவுரைகளைப் பின்பற்றுங்கள்.",
    until: "{time} வரை", area: "{place}-இலிருந்து {km} கிமீ-க்குள்",
    need_rescue: "சிக்கியுள்ளேன் / மீட்பு", need_medical: "மருத்துவ அவசரம்", need_evacuation: "வெளியேற உதவி", need_food: "உணவு",
    need_water: "குடிநீர்", need_shelter: "தங்குமிடம்", need_other: "பிற உதவி",
    fac_medical: "மருத்துவ உதவி", fac_food: "சமைத்த உணவு", fac_water: "குடிநீர்", fac_power: "தொலைபேசி சார்ஜ்",
    fac_toilets: "கழிப்பறை", fac_women_children: "பெண்கள் & குழந்தைகள் இடம்", fac_accessible: "சக்கர நாற்காலி வசதி", fac_pets: "செல்லப்பிராணிகள் அனுமதி",
    cat_water: "தண்ணீர்", cat_food: "உணவு", cat_medical: "மருந்து", cat_shelter: "படுக்கை", cat_hygiene: "சுகாதாரம்", cat_rescue: "மீட்பு", cat_other: "பிற",
  },
};
const LOCALES = { en: "en-IN", hi: "hi-IN", ta: "ta-IN" };
const HDR = { "Content-Type": "application/json", "X-Requested-With": "FloodGuard" };
const S = {
  lang: TXT[localStorage.getItem("fg-lang")] ? localStorage.getItem("fg-lang") : "en",
  info: null, point: null, accuracy: null, map: null, you: null, ring: null, campLayer: null,
  token: localStorage.getItem("fg-sos-token"), poll: null, sos: null, camps: [], alerts: [],
};
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function tr(key, vars) {
  let s = TXT[S.lang][key] ?? TXT.en[key] ?? key;
  if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => vars[k] ?? m);
  return s;
}
function applyLang() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = tr(el.dataset.t); });
  document.querySelectorAll("[data-tp]").forEach((el) => { el.placeholder = tr(el.dataset.tp); });
  renderNeeds(); renderAlerts(); renderCamps(); renderStatus(); updateLocText();
}
async function getJSON(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}
function fmtTime(iso) {
  return new Date(iso).toLocaleString(LOCALES[S.lang], { hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" });
}

/* ---------------- alerts ---------------- */
function renderAlerts() {
  const levels = S.info?.levels || {};
  $("#alerts").innerHTML = S.alerts.map((a) => {
    const lv = levels[a.severity] || { label: a.severity, color: "#338ced" };
    const area = a.area ? `<div class="meta">${esc(tr("area", { km: a.area.radius_km, place: a.area.label || `${a.area.lat}, ${a.area.lon}` }))}</div>` : "";
    return `<div class="alert-box" role="alert" style="border-color:${lv.color};background:color-mix(in srgb, ${lv.color} 14%, var(--surface))">
      <h3>⚠️ ${esc(lv.label)}: ${esc(a.title)}</h3><p>${esc(a.message)}</p>${area}
      <div class="meta">${esc(tr("until", { time: fmtTime(a.expires_at) }))}</div></div>`;
  }).join("");
}
async function loadAlerts() {
  try {
    const q = S.point ? `?lat=${S.point[0]}&lon=${S.point[1]}` : "";
    S.alerts = (await getJSON(`/api/public/alerts${q}`)).alerts;
    renderAlerts();
  } catch (_) { /* keep the old list */ }
}

/* ---------------- map + location ---------------- */
function initMap() {
  if (!window.L || S.map) return;
  S.map = L.map("map", { zoomControl: true, attributionControl: true }).setView([22.5, 80], 4);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: "© OpenStreetMap contributors",
  }).addTo(S.map);
  S.campLayer = L.layerGroup().addTo(S.map);
  S.map.on("click", (e) => setPoint(e.latlng.lat, e.latlng.lng, null, true));
}
function setPoint(lat, lon, accuracy, manual) {
  S.point = [Number(lat.toFixed(6)), Number((((lon + 540) % 360) - 180).toFixed(6))];
  S.accuracy = manual ? null : accuracy;
  S.manual = !!manual;
  if (S.map) {
    if (!S.you) {
      S.you = L.marker(S.point, { draggable: true, icon: L.divIcon({ className: "", html: '<div class="you-dot"></div>', iconSize: [18, 18], iconAnchor: [9, 9] }) }).addTo(S.map);
      S.you.on("dragend", () => { const p = S.you.getLatLng(); setPoint(p.lat, p.lng, null, true); });
    } else S.you.setLatLng(S.point);
    S.ring?.remove();
    S.ring = accuracy && !manual ? L.circle(S.point, { radius: accuracy, color: "#338ced", weight: 1, fillOpacity: .08 }).addTo(S.map) : null;
    if (!manual) S.map.setView(S.point, accuracy && accuracy > 2000 ? 12 : 15);
  }
  updateLocText();
  loadAlerts();
  if (!$("#camp-panel").hidden) loadCamps();
}
function updateLocText() {
  const el = $("#loc-text");
  if (!S.point) return;
  el.removeAttribute("data-t");
  el.textContent = (S.manual ? tr("locManual") : tr("locFound", { m: Math.round(S.accuracy || 0) })) + ` ${S.point[0].toFixed(5)}, ${S.point[1].toFixed(5)}`;
}
function locate() {
  if (!navigator.geolocation) { $("#loc-text").textContent = tr("locDenied"); return; }
  $("#loc-text").textContent = tr("locFinding");
  navigator.geolocation.getCurrentPosition(
    (pos) => setPoint(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, false),
    () => { $("#loc-text").textContent = tr("locDenied"); },
    { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 });
}

/* ---------------- camps ---------------- */
async function loadCamps() {
  if (!S.point) { $("#camps").innerHTML = `<p class="muted">${tr("campsNeedLoc")}</p>`; return; }
  $("#camps").innerHTML = '<span class="skeleton"></span><span class="skeleton" style="width:60%"></span>';
  try {
    const data = await getJSON(`/api/public/camps?lat=${S.point[0]}&lon=${S.point[1]}`);
    S.camps = data.camps; S.alerts = data.alerts;
    renderAlerts(); renderCamps();
  } catch (err) { $("#camps").innerHTML = `<p class="err">${esc(err.message)}</p>`; }
}
function renderCamps() {
  if ($("#camp-panel").hidden) return;
  if (!S.point) { $("#camps").innerHTML = `<p class="muted">${tr("campsNeedLoc")}</p>`; return; }
  S.campLayer?.clearLayers();
  if (!S.camps.length) { $("#camps").innerHTML = `<p>${tr("noCamps")}</p>`; return; }
  $("#camps").innerHTML = S.camps.map((c, i) => {
    const supplies = Object.entries(c.supply_status || {}).map(([cat, st]) =>
      `<span class="tag ${st}" title="${tr(st)}">${esc(tr("cat_" + cat))}: ${tr(st)}</span>`).join("");
    const facilities = (c.facilities || []).map((f) => `<span class="tag">${esc(tr("fac_" + f))}</span>`).join("");
    const rows = (c.resources || []).map((r) => `<tr><td>${esc(r.item)}</td><td class="num">${r.quantity.toLocaleString(LOCALES[S.lang])} ${esc(r.unit)}</td><td><span class="tag ${r.status}">${tr(r.status)}</span></td></tr>`).join("");
    return `<div class="camp">
      <div class="camp-head"><span class="rank">${i + 1}</span>
        <div style="flex:1;min-width:0"><div class="name">${esc(c.name)}</div>
          <div class="muted small">${esc(tr("km", { km: c.distance_km.toLocaleString(LOCALES[S.lang], { maximumFractionDigits: 1 }), dir: c.compass, min: c.walk_minutes }))}${c.address ? " · " + esc(c.address) : ""}</div></div>
        <span class="state ${c.state}">${tr(c.state)}</span></div>
      ${c.free_places != null ? `<div class="small"><b>${esc(tr("free", { n: c.free_places.toLocaleString(LOCALES[S.lang]) }))}</b> / ${c.capacity.toLocaleString(LOCALES[S.lang])}</div>
        <div class="progress"><span style="width:${Math.min(100, c.occupancy_pct || 0)}%;background:${c.state === "open" ? "var(--low)" : c.state === "nearly_full" ? "var(--moderate)" : "var(--severe)"}"></span></div>` : ""}
      ${facilities ? `<div><div class="muted small">${tr("facilities")}</div><div class="tags">${facilities}</div></div>` : ""}
      ${supplies ? `<div><div class="muted small">${tr("supplies")}</div><div class="tags">${supplies}</div></div>` : ""}
      ${rows ? `<details><summary class="small">${tr("supplies")} (${c.resources.length})</summary><table class="res-table">${rows}</table></details>` : ""}
      <div class="camp-actions">
        ${c.contact ? `<a class="btn" href="tel:${esc(c.contact.replace(/[^+\d]/g, ""))}">📞 ${tr("call")}</a>` : ""}
        <a class="btn primary" href="${esc(c.directions_url)}" target="_blank" rel="noopener">🧭 ${tr("directions")}</a>
      </div></div>`;
  }).join("");
  if (S.campLayer) {
    S.camps.forEach((c, i) => {
      L.marker([c.lat, c.lon], { icon: L.divIcon({ className: "shelter-icon", html: `<div class="shelter-pin" style="${c.state === "full" ? "background:var(--severe)" : ""}"><b style="color:#fff;font-size:12px">${i + 1}</b></div>`, iconSize: [28, 28], iconAnchor: [14, 14] }) })
        .bindTooltip(esc(c.name), { className: "map-label", direction: "top" }).addTo(S.campLayer);
    });
    if (S.camps[0] && S.point) S.map.fitBounds([S.point, [S.camps[0].lat, S.camps[0].lon]], { padding: [30, 30], maxZoom: 15 });
  }
}

/* ---------------- SOS ---------------- */
function renderNeeds() {
  const box = $("#needs");
  const checked = new Set([...box.querySelectorAll("input:checked")].map((i) => i.value));
  const icons = { rescue: "🛟", medical: "🚑", evacuation: "🚶", food: "🍚", water: "💧", shelter: "🏠", other: "❓" };
  box.innerHTML = Object.keys(S.info?.needs || {}).map((k) =>
    `<label class="need"><input type="checkbox" name="needs" value="${k}" ${checked.has(k) ? "checked" : ""}> ${icons[k] || ""} ${esc(tr("need_" + k))}</label>`).join("");
}
async function sendSos(e) {
  e.preventDefault();
  const form = e.target, errBox = $("#sos-error"), btn = form.querySelector(".submit-sos");
  errBox.hidden = true;
  if (!S.point) { errBox.textContent = tr("needLocation"); errBox.hidden = false; $("#map").scrollIntoView({ behavior: "smooth" }); return; }
  const data = {
    lat: S.point[0], lon: S.point[1], accuracy_m: S.accuracy,
    needs: [...form.querySelectorAll("input[name=needs]:checked")].map((i) => i.value),
    people: Number(form.elements.people.value || 1), vulnerable: form.elements.vulnerable.checked,
    phone: form.elements.phone.value.trim(), name: form.elements.name.value.trim(), message: form.elements.message.value.trim(),
  };
  btn.disabled = true; btn.lastElementChild.textContent = tr("sending");
  try {
    const res = await getJSON("/api/public/sos", { method: "POST", headers: HDR, body: JSON.stringify(data) });
    S.token = res.token; S.sos = res.sos; S.camps = res.camps;
    localStorage.setItem("fg-sos-token", res.token);
    localStorage.setItem("fg-sos-phone", data.phone);
    showStatus();
    $("#camp-panel").hidden = false; renderCamps();
  } catch (err) {
    errBox.textContent = err.message.startsWith("HTTP") || err.message.includes("fetch") ? tr("offline") : err.message;
    errBox.hidden = false;
  } finally { btn.disabled = false; btn.lastElementChild.textContent = tr("submit"); }
}
function showStatus() {
  $("#sos-panel").hidden = true; $("#start").hidden = true; $("#status-panel").hidden = false;
  renderStatus();
  clearInterval(S.poll);
  S.poll = setInterval(pollStatus, 20000);
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function renderStatus() {
  const s = S.sos;
  if (!s || $("#status-panel").hidden) return;
  $("#st-ref").textContent = s.reference;
  $("#st-time").textContent = tr("sentAt", { time: fmtTime(s.created_at) });
  const order = ["open", "acknowledged", "dispatched", "resolved"];
  const reached = s.status === "cancelled" ? -1 : order.indexOf(s.status);
  $("#st-steps").innerHTML = order.map((k, i) => `<div class="step ${i <= reached ? "done" : ""}">${tr("st_" + k)}</div>`).join("");
  $("#st-text").textContent = tr("stText_" + s.status, { team: s.team ? tr("team", { team: s.team }) : "" });
  $("#st-note").hidden = !s.public_note;
  $("#st-note").textContent = s.public_note || "";
  $("#st-safe").hidden = !["open", "acknowledged", "dispatched"].includes(s.status);
}
async function pollStatus() {
  if (!S.token) return;
  try {
    S.sos = (await getJSON(`/api/public/sos/${encodeURIComponent(S.token)}`)).sos;
    renderStatus();
    if (!["open", "acknowledged", "dispatched"].includes(S.sos.status)) clearInterval(S.poll);
  } catch (err) {
    if (/not found/i.test(err.message)) { localStorage.removeItem("fg-sos-token"); S.token = null; }
  }
}
async function markSafe() {
  if (!confirm(tr("safeConfirm"))) return;
  try {
    S.sos = (await getJSON(`/api/public/sos/${encodeURIComponent(S.token)}/safe`, { method: "POST", headers: HDR })).sos;
    renderStatus();
  } catch (err) { alert(err.message); }
}
function newRequest() {
  localStorage.removeItem("fg-sos-token"); S.token = null; S.sos = null; clearInterval(S.poll);
  $("#status-panel").hidden = true; $("#start").hidden = false; openSos();
}
function openSos() {
  $("#sos-panel").hidden = false;
  if (!S.point) locate();
  $("#sos-panel").scrollIntoView({ behavior: "smooth" });
}
function openCamps() {
  $("#camp-panel").hidden = false;
  if (S.point) loadCamps(); else { locate(); renderCamps(); }
  $("#camp-panel").scrollIntoView({ behavior: "smooth" });
}

/* ---------------- boot ---------------- */
document.addEventListener("DOMContentLoaded", async () => {
  $("#lang").value = S.lang;
  $("#lang").addEventListener("change", (e) => { S.lang = e.target.value; localStorage.setItem("fg-lang", S.lang); applyLang(); });
  try { S.info = await getJSON("/api/public/info"); } catch (_) { S.info = { enabled: true, needs: {}, levels: {} }; }
  if (!S.info.enabled) { $("#off").hidden = false; $("#start").hidden = true; }
  initMap();
  applyLang();
  $("#go-sos").addEventListener("click", openSos);
  $("#go-camp").addEventListener("click", openCamps);
  $("#locate").addEventListener("click", locate);
  $("#sos-form").addEventListener("submit", sendSos);
  $("#sos-form").addEventListener("click", (e) => {
    const step = e.target.closest("[data-step]");
    if (!step) return;
    const input = e.target.closest("form").elements.people;
    input.value = Math.max(1, Math.min(500, Number(input.value || 1) + Number(step.dataset.step)));
  });
  $("#st-safe").addEventListener("click", markSafe);
  $("#st-new").addEventListener("click", newRequest);
  const phone = localStorage.getItem("fg-sos-phone");
  if (phone) $("#sos-form").elements.phone.value = phone;
  loadAlerts();
  setInterval(loadAlerts, 60000);
  if (S.token) { await pollStatus(); if (S.sos) showStatus(); }
});
</script>
</body>
</html>
'''


# ============================================================================
# DASHBOARD STATIC FILE: app.css
# ============================================================================

APP_CSS = r'''/* ===================================================================
   FloodGuard AI – interface styles
   Light and dark are each defined on purpose (not an automatic flip).
   Status colours are fixed and always shown with a text label.
   =================================================================== */
:root {
  --low: #0aac23;
  --moderate: #fbb315;
  --high: #f18a59;
  --severe: #dc3c3d;

  --radius: 14px;
  --radius-sm: 9px;
  --gap: 16px;
  --font: "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  --mono: "Cascadia Code", Consolas, ui-monospace, monospace;
  --ease: cubic-bezier(.2, .7, .2, 1);
}

:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0e1015;
  --surface: #161920;
  --surface-2: #1d2129;
  --surface-3: #252a34;
  --border: #2a303b;
  --text: #eceff4;
  --text-2: #9aa3b2;
  --text-3: #6b7383;
  --accent: #338ced;
  --accent-soft: rgba(51, 140, 237, .16);
  --past: #4a5363;
  --grid: rgba(255, 255, 255, .06);
  --shadow: 0 1px 0 rgba(255, 255, 255, .03) inset, 0 8px 24px rgba(0, 0, 0, .25);
  --chip-text: #10131a;
}

:root[data-theme="light"] {
  color-scheme: light;
  --bg: #f3f5f8;
  --surface: #ffffff;
  --surface-2: #f2f4f7;
  --surface-3: #e8ebf0;
  --border: #e1e5eb;
  --text: #191919;
  --text-2: #5d6573;
  --text-3: #8a919d;
  --accent: #257de0;
  --accent-soft: rgba(37, 125, 224, .10);
  --past: #b9c1cc;
  --grid: rgba(0, 0, 0, .06);
  --shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 6px 18px rgba(16, 24, 40, .05);
  --chip-text: #10131a;
}

* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  font: 14px/1.5 var(--font);
  color: var(--text);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
h1, h2, h3 { margin: 0; font-weight: 650; letter-spacing: -.01em; }
h1 { font-size: 24px; }
h2 { font-size: 15px; }
h3 { font-size: 14px; display: flex; align-items: center; gap: 6px; }
code, kbd { font-family: var(--mono); font-size: 12px; }
button { font: inherit; color: inherit; }
svg { flex: none; }
.muted { color: var(--text-2); }
.small { font-size: 12px; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
[hidden] { display: none !important; }

:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 6px; }

/* ---------- icons ---------- */
.icon, .icon-btn svg, .btn svg, .spark {
  width: 18px; height: 18px;
  fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round;
}
.spark { width: 16px; height: 16px; fill: var(--accent); stroke: none; }

/* ---------- top bar ---------- */
.topbar {
  height: 60px;
  display: flex; align-items: center; gap: 20px;
  padding: 0 20px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: relative; z-index: 1000;
}
.brand { display: flex; align-items: center; gap: 10px; font-size: 17px; font-weight: 600; white-space: nowrap; }
.brand b { color: var(--accent); font-weight: 700; }
.brand-mark { width: 28px; height: 28px; color: var(--accent); }

.search { position: relative; flex: 1; max-width: 560px; margin: 0 auto; }
.search .icon { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); color: var(--text-3); }
.search input {
  width: 100%; height: 38px;
  padding: 0 40px 0 38px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  font: inherit;
  transition: border-color .15s, background .15s;
}
.search input:focus { outline: none; border-color: var(--accent); background: var(--surface); }
.search input::-webkit-search-cancel-button { display: none; }
.search kbd {
  position: absolute; right: 10px; top: 50%; transform: translateY(-50%);
  padding: 1px 7px; border-radius: 5px; border: 1px solid var(--border); color: var(--text-3);
}
.search-results {
  position: absolute; top: 44px; left: 0; right: 0;
  margin: 0; padding: 6px; list-style: none;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  box-shadow: 0 16px 40px rgba(0, 0, 0, .28);
  max-height: 380px; overflow: auto;
}
.search-results li {
  display: flex; align-items: center; gap: 10px;
  padding: 9px 10px; border-radius: 8px; cursor: pointer;
}
.search-results li[aria-selected="true"], .search-results li:hover { background: var(--surface-2); }
.search-results .r-name { font-weight: 600; }
.search-results .r-sub { color: var(--text-2); font-size: 12px; }
.search-results .r-add { margin-left: auto; color: var(--accent); font-size: 12px; font-weight: 600; }
.search-results .r-empty { color: var(--text-2); cursor: default; }

.top-actions { display: flex; align-items: center; gap: 6px; }
.icon-btn {
  position: relative;
  width: 36px; height: 36px; border-radius: 9px;
  display: grid; place-items: center;
  border: 1px solid transparent; background: transparent; cursor: pointer; color: var(--text-2);
  transition: background .15s, color .15s;
}
.icon-btn:hover { background: var(--surface-2); color: var(--text); }
.icon-btn.spinning svg { animation: spin 1s linear infinite; }
:root[data-theme="dark"] .icon-btn .sun { display: none; }
:root[data-theme="light"] .icon-btn .moon { display: none; }
.badge {
  position: absolute; top: 3px; right: 2px;
  min-width: 17px; height: 17px; padding: 0 4px;
  border-radius: 9px; background: var(--severe); color: #fff;
  font-size: 10.5px; font-weight: 700; line-height: 17px; text-align: center;
}

/* ---------- pills / chips / buttons ---------- */
.pill {
  display: inline-flex; align-items: center; gap: 7px;
  height: 28px; padding: 0 11px; border-radius: 99px;
  background: var(--surface-2); border: 1px solid var(--border);
  color: var(--text-2); font-size: 12px; white-space: nowrap;
}
.pill.subtle { height: 24px; padding: 0 9px; }
.pill .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--text-3); }
.pill.ok .dot { background: var(--low); box-shadow: 0 0 0 3px rgba(10, 172, 35, .18); }
.pill.busy .dot { background: var(--accent); animation: pulse 1.2s infinite; }
.pill.err .dot { background: var(--severe); }

.chip {
  display: inline-flex; align-items: center; gap: 6px;
  height: 22px; padding: 0 9px 0 7px; border-radius: 6px;
  font-size: 12px; font-weight: 650; white-space: nowrap;
  background: var(--surface-3); color: var(--text-2);
}
.chip::before { content: ""; width: 8px; height: 8px; border-radius: 2px; background: currentColor; }
.chip.low { background: rgba(10, 172, 35, .14); color: var(--text); }
.chip.low::before { background: var(--low); }
.chip.moderate { background: rgba(251, 179, 21, .16); color: var(--text); }
.chip.moderate::before { background: var(--moderate); }
.chip.high { background: rgba(241, 138, 89, .18); color: var(--text); }
.chip.high::before { background: var(--high); }
.chip.severe { background: rgba(220, 60, 61, .18); color: var(--text); }
.chip.severe::before { background: var(--severe); }
.chip.big { height: 30px; font-size: 14px; padding: 0 12px 0 10px; }
.chip.big::before { width: 10px; height: 10px; }

.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  height: 34px; padding: 0 13px; border-radius: 9px;
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
  font-weight: 550; cursor: pointer; text-decoration: none !important;
  transition: background .15s, border-color .15s, transform .05s;
}
.btn:hover { background: var(--surface-2); }
.btn:active { transform: translateY(1px); }
.btn.small { height: 28px; padding: 0 10px; font-size: 12px; }
.btn.small svg { width: 15px; height: 15px; }
.btn.ghost { background: transparent; }
.btn.ghost:hover { background: var(--surface-2); }
.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.btn.primary:hover { filter: brightness(1.08); }
.btn.danger { color: var(--severe); }
.btn:disabled { opacity: .55; cursor: default; }

.seg {
  display: inline-flex; padding: 3px; gap: 2px;
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px;
}
.seg button { white-space: nowrap;
  height: 24px; padding: 0 10px; border: 0; border-radius: 6px;
  background: transparent; color: var(--text-2); font-size: 12px; font-weight: 550; cursor: pointer;
}
.seg button.on { background: var(--surface); color: var(--text); box-shadow: 0 1px 3px rgba(0, 0, 0, .15); }

/* ---------- layout ---------- */
.layout {
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr) 320px;
  height: calc(100vh - 60px);
}
.sidebar, .alerts-panel {
  display: flex; flex-direction: column; min-height: 0;
  background: var(--surface);
}
.sidebar { border-right: 1px solid var(--border); }
.alerts-panel { border-left: 1px solid var(--border); }
.side-head {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 16px 16px 10px;
}
.main { overflow-y: auto; min-width: 0; scroll-behavior: smooth; }

/* ---------- watchlist ---------- */
.watchlist { flex: 1; overflow-y: auto; padding: 4px 10px 10px; }
.watch-item {
  display: grid; grid-template-columns: 1fr auto; gap: 2px 10px; align-items: center;
  width: 100%; padding: 11px 12px; margin-bottom: 4px;
  border: 1px solid transparent; border-radius: 11px;
  background: transparent; text-align: left; cursor: pointer;
  transition: background .15s, border-color .15s;
}
.watch-item:hover { background: var(--surface-2); }
.watch-item.active { background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 45%, transparent); }
.watch-item .w-name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.watch-item .w-sub { grid-column: 1; color: var(--text-2); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.watch-item .w-score { grid-row: 1 / span 2; grid-column: 2; display: flex; flex-direction: column; align-items: flex-end; gap: 3px; }
.watch-item .w-num { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1; }
.watch-empty { padding: 18px 12px; color: var(--text-2); font-size: 13px; }

.side-section { padding: 14px 16px; border-top: 1px solid var(--border); }
.side-section h3 { font-size: 12px; color: var(--text-2); text-transform: uppercase; letter-spacing: .06em; margin-bottom: 8px; }
.legend { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.legend li { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--text-2); font-variant-numeric: tabular-nums; }
.side-foot { padding: 12px 16px 16px; font-size: 11.5px; color: var(--text-3); border-top: 1px solid var(--border); line-height: 1.6; }

/* ---------- empty state ---------- */
.empty { max-width: 640px; margin: 10vh auto; padding: 0 24px; text-align: center; }
.empty-mark { width: 56px; height: 56px; color: var(--accent); margin-bottom: 14px; }
.empty h1 { font-size: 28px; margin-bottom: 10px; }
.empty p { color: var(--text-2); font-size: 15px; }
.suggestions { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 18px; }

/* ---------- dashboard ---------- */
.dashboard { padding: 22px 24px 40px; display: grid; gap: var(--gap); animation: fade-in .3s var(--ease); }
.loc-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.loc-head p { margin: 4px 0 0; }
.loc-actions { display: flex; gap: 6px; }

.grid { display: grid; gap: var(--gap); }
.grid.hero { grid-template-columns: minmax(280px, 1fr) minmax(300px, 1.15fr) minmax(300px, 1.2fr); }
.grid.two { grid-template-columns: 1fr 1fr; }
.grid.three { grid-template-columns: 1.2fr 1fr 1fr; }

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  box-shadow: var(--shadow);
  min-width: 0;
}
.card-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }

/* risk card */
.risk-card { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 6px; }
.gauge-wrap { width: 100%; max-width: 250px; }
.gauge { width: 100%; display: block; }
.gauge-track, .gauge-value { fill: none; stroke-width: 14; stroke-linecap: round; }
.gauge-track { stroke: var(--surface-3); }
.gauge-value { stroke: var(--text-3); transition: stroke-dasharray .9s var(--ease), stroke .4s; }
.gauge-score { font-size: 44px; font-weight: 700; fill: var(--text); font-variant-numeric: tabular-nums; }
.gauge-cap { font-size: 10.5px; fill: var(--text-2); letter-spacing: .04em; }
.risk-row { display: flex; justify-content: center; align-items: center; gap: 8px; flex-wrap: wrap; }
.headline { font-size: 15px; font-weight: 550; margin: 10px 0 4px; text-wrap: balance; }
.risk-text p { margin-bottom: 0; }

/* factors */
.factors { list-style: none; margin: 0; padding: 0; display: grid; gap: 11px; }
.factor { display: grid; grid-template-columns: 1fr auto; gap: 4px 10px; cursor: help; }
.factor .f-label { font-size: 13px; font-weight: 550; display: flex; gap: 6px; align-items: baseline; min-width: 0; }
.factor .f-value { color: var(--text-2); font-size: 12px; font-weight: 400; white-space: nowrap; }
.factor .f-pts { font-size: 12px; font-weight: 650; font-variant-numeric: tabular-nums; color: var(--text); }
.factor .f-bar { grid-column: 1 / -1; height: 6px; border-radius: 4px; background: var(--surface-3); overflow: hidden; }
.factor .f-bar span { display: block; height: 100%; border-radius: 4px; background: var(--accent); transition: width .8s var(--ease); }
.factor.na { opacity: .5; }
.factor.compound .f-bar span { background: repeating-linear-gradient(45deg, var(--accent) 0 4px, color-mix(in srgb, var(--accent) 55%, transparent) 4px 8px); }

/* map */
.map-card { padding: 0; overflow: hidden; position: relative; min-height: 290px; }
.map { position: absolute; inset: 0; background: var(--surface-2); }
.map-hint {
  position: absolute; left: 12px; bottom: 12px; z-index: 500;
  padding: 4px 10px; border-radius: 99px; font-size: 11.5px;
  background: color-mix(in srgb, var(--surface) 88%, transparent); color: var(--text-2);
  border: 1px solid var(--border); pointer-events: none;
}
.leaflet-container { font: inherit; background: var(--surface-2); }
:root[data-theme="dark"] .map-tiles { filter: invert(1) hue-rotate(180deg) brightness(.9) contrast(.88) saturate(.6); }
:root[data-theme="light"] .map-tiles { filter: saturate(.75); }
.leaflet-popup-content-wrapper, .leaflet-popup-tip { background: var(--surface); color: var(--text); box-shadow: 0 10px 30px rgba(0, 0, 0, .3); }
.leaflet-popup-content { margin: 12px 14px; min-width: 190px; }
.leaflet-control-attribution { background: color-mix(in srgb, var(--surface) 80%, transparent) !important; color: var(--text-3) !important; }
.leaflet-control-attribution a { color: var(--text-2) !important; }
.leaflet-bar a { background: var(--surface); color: var(--text); border-color: var(--border) !important; }
.leaflet-tooltip.map-label { background: var(--surface); color: var(--text); border: 1px solid var(--border); box-shadow: none; font-size: 11.5px; font-weight: 600; padding: 2px 7px; }
.leaflet-tooltip.map-label::before { display: none; }
.popup-title { font-weight: 650; margin-bottom: 4px; }
.popup-row { display: flex; align-items: center; gap: 8px; margin: 6px 0 10px; }

/* KPIs */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; box-shadow: var(--shadow); }
.kpi .k-label { font-size: 12px; color: var(--text-2); }
.kpi .k-value { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; letter-spacing: -.01em; }
.kpi .k-value small { font-size: 13px; font-weight: 500; color: var(--text-2); margin-left: 3px; }
.kpi .k-sub { font-size: 11.5px; color: var(--text-3); margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* timeline */
.timeline { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; }
.day {
  display: grid; justify-items: center; gap: 4px; text-align: center;
  padding: 12px 6px 10px; border-radius: 12px; background: var(--surface-2);
  border: 1px solid transparent; position: relative; overflow: hidden;
}
.day::after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 4px; background: var(--lvl, var(--text-3)); }
.day.today { border-color: var(--border); background: var(--surface-3); }
.day .d-name { font-weight: 650; font-size: 13px; }
.day .d-date { font-size: 11px; color: var(--text-3); margin-top: -4px; }
.day .d-icon { width: 30px; height: 30px; color: var(--text-2); }
.day .d-rain { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }
.day .d-rain small { font-size: 11px; font-weight: 500; color: var(--text-2); }
.day .d-meta { font-size: 11px; color: var(--text-2); }
.day .d-score { font-size: 11.5px; font-weight: 650; }
.day .chip { height: 20px; font-size: 11px; }

/* charts */
.chart-box { position: relative; height: 260px; }
.chart-box.short { height: 200px; }
.card p.small { margin: 10px 0 0; }

/* briefing */
.briefing { margin: 0; font-size: 14px; line-height: 1.65; white-space: pre-line; min-height: 60px; }
.briefing.loading { color: var(--text-3); }
.skeleton { display: block; height: 12px; border-radius: 6px; margin: 8px 0; background: linear-gradient(90deg, var(--surface-2), var(--surface-3), var(--surface-2)); background-size: 200% 100%; animation: shimmer 1.4s infinite; }

/* simulator */
.slider-label { display: block; margin-bottom: 8px; font-size: 13px; }
input[type="range"] { width: 100%; accent-color: var(--accent); }
.sim-scale { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--text-3); margin-top: 2px; }
.sim-result { margin-top: 14px; padding: 12px; border-radius: 10px; background: var(--surface-2); font-size: 13px; color: var(--text-2); min-height: 72px; }
.sim-result .sim-line { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; color: var(--text); }
.sim-result .sim-num { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
.sim-result .sim-delta { font-weight: 650; }
.sim-result p { margin: 6px 0 0; }

/* actions */
.actions { margin: 0; padding-left: 0; list-style: none; counter-reset: a; display: grid; gap: 10px; }
.actions li { counter-increment: a; display: grid; grid-template-columns: 24px 1fr; gap: 10px; font-size: 13px; line-height: 1.45; }
.actions li::before {
  content: counter(a); width: 22px; height: 22px; border-radius: 50%;
  display: grid; place-items: center; font-size: 11.5px; font-weight: 700;
  background: var(--accent-soft); color: var(--accent);
}

/* ---------- alerts ---------- */
.alerts-actions { display: flex; gap: 4px; }
.telegram-card { margin: 0 12px 10px; padding: 12px; border-radius: 11px; background: var(--surface-2); font-size: 12.5px; }
.telegram-card .t-head { display: flex; align-items: center; gap: 8px; font-weight: 600; margin-bottom: 4px; }
.telegram-card svg { width: 18px; height: 18px; fill: #29a9eb; }
.telegram-card p { margin: 0; color: var(--text-2); }
.alerts { flex: 1; overflow-y: auto; padding: 0 12px 16px; }
.alert {
  position: relative; padding: 12px 12px 12px 15px; margin-bottom: 8px;
  border-radius: 11px; border: 1px solid var(--border); background: var(--surface);
  animation: fade-in .3s var(--ease);
}
.alert::before { content: ""; position: absolute; left: 0; top: 10px; bottom: 10px; width: 4px; border-radius: 0 3px 3px 0; background: var(--lvl, var(--text-3)); }
.alert.unread { background: var(--surface-2); }
.alert .a-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.alert .a-title { font-weight: 650; font-size: 13px; margin: 6px 0 3px; cursor: pointer; }
.alert .a-msg { font-size: 12.5px; color: var(--text-2); margin: 0; line-height: 1.45; }
.alert .a-time { font-size: 11px; color: var(--text-3); white-space: nowrap; }
.alert .a-ack { margin-top: 8px; }
.alerts-empty { text-align: center; color: var(--text-2); padding: 30px 10px; font-size: 13px; }
.alerts-empty svg { width: 34px; height: 34px; stroke: var(--text-3); fill: none; stroke-width: 1.5; margin-bottom: 6px; }

/* ---------- dialog ---------- */
.dialog {
  width: min(520px, calc(100vw - 32px)); max-height: calc(100vh - 40px);
  padding: 0; border: 1px solid var(--border); border-radius: 16px;
  background: var(--surface); color: var(--text);
  box-shadow: 0 30px 80px rgba(0, 0, 0, .45);
}
.dialog::backdrop { background: rgba(5, 8, 14, .55); backdrop-filter: blur(3px); }
.dialog form { display: flex; flex-direction: column; }
.dialog-head, .dialog-foot { display: flex; align-items: center; justify-content: space-between; padding: 16px 20px; }
.dialog-head { border-bottom: 1px solid var(--border); }
.dialog-foot { justify-content: flex-end; gap: 8px; border-top: 1px solid var(--border); }
.dialog fieldset { border: 0; margin: 0; padding: 14px 20px 4px; display: grid; gap: 10px; }
.dialog legend { font-weight: 650; font-size: 13px; padding: 0; margin-bottom: 2px; float: left; width: 100%; }
.dialog label { display: grid; gap: 5px; font-size: 12.5px; color: var(--text-2); }
.dialog label.check { display: flex; align-items: center; gap: 8px; color: var(--text); font-size: 13px; }
.dialog input[type="text"], .dialog input[type="url"], .dialog input[type="password"], .dialog select {
  height: 36px; padding: 0 10px; border-radius: 9px;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font: inherit;
}
.dialog input:focus, .dialog select:focus { outline: none; border-color: var(--accent); }
.dialog p { margin: 0; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.row > .muted { flex: 1; }
.row.two { display: grid; grid-template-columns: 1fr 1fr; }
.form-error { margin: 12px 20px 0; padding: 9px 12px; border-radius: 9px; background: rgba(220, 60, 61, .12); color: var(--severe); font-size: 13px; }

/* ---------- toasts ---------- */
.toasts { position: fixed; right: 20px; bottom: 20px; display: grid; gap: 8px; z-index: 3000; }
.toast {
  display: flex; align-items: center; gap: 10px;
  min-width: 260px; max-width: 380px; padding: 12px 14px; border-radius: 11px;
  background: var(--surface); border: 1px solid var(--border); box-shadow: 0 12px 30px rgba(0, 0, 0, .3);
  font-size: 13px; animation: toast-in .25s var(--ease);
}
.toast::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--accent); flex: none; }
.toast.error::before { background: var(--severe); }
.toast.success::before { background: var(--low); }
.toast.leaving { opacity: 0; transform: translateY(6px); transition: .25s; }

/* ---------- loading overlay ---------- */
.loading-bar { position: fixed; top: 60px; left: 0; height: 2px; background: var(--accent); z-index: 2000; width: 0; transition: width .4s var(--ease), opacity .3s; }

/* ---------- animations ---------- */
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes pulse { 50% { opacity: .35; } }
@keyframes shimmer { to { background-position: -200% 0; } }
@keyframes fade-in { from { opacity: 0; transform: translateY(4px); } }
@keyframes toast-in { from { opacity: 0; transform: translateY(10px); } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}

/* ---------- responsive ---------- */
@media (max-width: 1440px) {
  .grid.hero { grid-template-columns: minmax(260px, 1fr) minmax(280px, 1.2fr); }
  .map-card { grid-column: 1 / -1; min-height: 320px; }
}
@media (max-width: 1280px) {
  .layout { grid-template-columns: 260px minmax(0, 1fr); }
  .alerts-panel {
    position: fixed; top: 60px; right: 0; bottom: 0; width: 340px; z-index: 1500;
    transform: translateX(100%); transition: transform .25s var(--ease);
    box-shadow: -20px 0 40px rgba(0, 0, 0, .25);
  }
  .alerts-panel.open { transform: none; }
  .grid.three { grid-template-columns: 1fr 1fr; }
  .grid.three > :first-child { grid-column: 1 / -1; }
}
@media (min-width: 1281px) { #alerts-toggle { display: none; } }
@media (max-width: 900px) {
  body { overflow: auto; }
  .layout { display: block; height: auto; }
  .sidebar { border-right: 0; border-bottom: 1px solid var(--border); }
  .watchlist { display: flex; overflow-x: auto; gap: 6px; padding-bottom: 12px; }
  .watch-item { min-width: 200px; margin: 0; }
  .side-section, .side-foot { display: none; }
  .main { overflow: visible; }
  .dashboard { padding: 16px; }
  .grid.hero, .grid.two, .grid.three { grid-template-columns: 1fr; }
  .timeline { grid-template-columns: repeat(7, 112px); overflow-x: auto; padding-bottom: 4px; }
  .topbar { gap: 10px; padding: 0 12px; }
  .brand span, .search kbd, #monitor-pill { display: none; }
}

/* ===================================================================
   v2 components: accounts, zones & shelters, ML model, admin dialogs
   =================================================================== */
:root[data-theme="dark"] { --ml: #9887ef; }
:root[data-theme="light"] { --ml: #6a4ce2; }

/* ---------- language & user menu ---------- */
.lang-select {
  height: 34px; padding: 0 8px; border-radius: 9px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text); font: inherit; font-size: 12.5px; cursor: pointer;
}
.lang-select:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.user-menu { position: relative; }
.user-btn { border: 0; background: none; padding: 2px; border-radius: 50%; cursor: pointer; }
.user-btn:focus-visible { outline: 2px solid var(--accent); }
.avatar {
  display: grid; place-items: center; width: 32px; height: 32px; border-radius: 50%;
  background: var(--accent-soft); color: var(--accent); font-weight: 700; font-size: 13px; text-transform: uppercase;
  border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent);
}
.dropdown {
  position: absolute; right: 0; top: calc(100% + 8px); z-index: 2500; min-width: 220px;
  padding: 6px; border-radius: 12px; border: 1px solid var(--border);
  background: var(--surface); box-shadow: 0 18px 40px rgba(0, 0, 0, .3); animation: fade-in .15s var(--ease);
}
.dropdown-head { padding: 8px 10px 10px; border-bottom: 1px solid var(--border); margin-bottom: 4px; }
.u-name { font-weight: 650; }
.dropdown button {
  display: block; width: 100%; text-align: left; padding: 8px 10px; border: 0; border-radius: 8px;
  background: none; color: var(--text); font: inherit; font-size: 13px; cursor: pointer;
}
.dropdown button:hover, .dropdown button:focus-visible { background: var(--surface-2); outline: none; }
.dropdown button.danger { color: var(--severe); }
.dropdown hr { border: 0; border-top: 1px solid var(--border); margin: 4px 0; }

/* ---------- map toolbar & drawing ---------- */
.map-toolbar {
  position: absolute; top: 10px; right: 10px; z-index: 500;
  display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; max-width: calc(100% - 70px);
}
.map-toggle, .map-btn {
  display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 10px; border-radius: 8px;
  font: inherit; font-size: 12px; font-weight: 600; color: var(--text); cursor: pointer;
  background: color-mix(in srgb, var(--surface) 92%, transparent); border: 1px solid var(--border);
  box-shadow: 0 2px 8px rgba(0, 0, 0, .12);
}
.map-toggle input { accent-color: var(--accent); margin: 0; }
.map-btn:hover, .map-toggle:hover { background: var(--surface-2); }
.map-btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.draw-banner {
  position: absolute; left: 12px; right: 12px; bottom: 12px; z-index: 600;
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 8px 10px 8px 14px; border-radius: 11px; font-size: 12.5px;
  background: var(--surface); border: 1px solid var(--accent); box-shadow: 0 8px 24px rgba(0, 0, 0, .25);
}
.draw-banner span { flex: 1; min-width: 160px; }
.map-card.drawing .leaflet-container { cursor: crosshair; }
.shelter-icon { background: none; border: 0; }
.shelter-pin {
  display: grid; place-items: center; width: 28px; height: 28px; border-radius: 8px;
  background: var(--low); border: 2px solid var(--surface); box-shadow: 0 2px 8px rgba(0, 0, 0, .35);
}
.shelter-pin svg { width: 16px; height: 16px; fill: none; stroke: #fff; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.shelter-icon.closed .shelter-pin { background: var(--text-3); }
.popup-title { font-weight: 650; margin-bottom: 2px; }
.popup-row { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0; }

/* ---------- zone note & shelter list ---------- */
.zone-note {
  margin: 12px 0 0; padding: 8px 12px; border-radius: 9px; font-size: 12.5px;
  background: var(--accent-soft); border-left: 3px solid var(--accent);
}
.shelter-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 4px; }
.shelter-list li { display: flex; align-items: center; gap: 12px; padding: 9px 4px; border-bottom: 1px solid var(--border); }
.shelter-list li:last-child { border-bottom: 0; }
.shelter-rank {
  flex: none; display: grid; place-items: center; width: 24px; height: 24px; border-radius: 7px;
  background: rgba(10, 172, 35, .14); font-size: 12px; font-weight: 700;
}
.shelter-main { flex: 1; min-width: 0; }
.shelter-name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 7px; vertical-align: 0; }

/* ---------- ML card ---------- */
.ml-body h4 { margin: 16px 0 8px; font-size: 12.5px; font-weight: 650; color: var(--text-2); }
.ml-body p { margin: 10px 0 0; }
.ml-empty ul { margin: 8px 0 0; padding-left: 18px; }
.ml-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.ml-metrics .kpi { box-shadow: none; background: var(--surface-2); }
.ml-metrics .k-sub { white-space: normal; }
.ml-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 4px 18px; }
.ml-grid td:first-child { white-space: nowrap; }
.importance { list-style: none; margin: 0; padding: 0; display: grid; gap: 7px; }
.importance li { display: grid; grid-template-columns: minmax(0, 1.4fr) 1fr 38px; align-items: center; gap: 8px; font-size: 12px; }
.imp-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.imp-bar { height: 8px; border-radius: 4px; background: var(--surface-2); overflow: hidden; }
.imp-bar span { display: block; height: 100%; border-radius: 0 4px 4px 0; background: var(--ml); }
.imp-val { text-align: right; font-variant-numeric: tabular-nums; color: var(--text-2); }
.ml-progress { padding: 12px 14px; border-radius: 11px; background: var(--surface-2); margin-bottom: 12px; }
.ml-progress-head { display: flex; justify-content: space-between; gap: 10px; font-size: 13px; margin-bottom: 8px; }
.progress { height: 8px; border-radius: 4px; background: var(--surface-3); overflow: hidden; }
.progress span { display: block; height: 100%; border-radius: 4px; background: var(--ml); transition: width .5s var(--ease); }
.chart-box.short { height: 200px; }

/* ---------- tables ---------- */
.table { width: 100%; border-collapse: collapse; font-size: 13px; }
.table th { text-align: left; font-size: 11.5px; font-weight: 600; color: var(--text-2); padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
.table td { padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
.table tbody tr:hover { background: var(--surface-2); }
.table.compact th, .table.compact td { padding: 6px 8px; font-size: 12.5px; }
.table select { height: 30px; padding: 0 6px; border-radius: 7px; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font: inherit; font-size: 12.5px; }
.row-actions { text-align: right; white-space: nowrap; }
.row-actions .btn + .btn { margin-left: 4px; }
.warn-row td { background: rgba(220, 60, 61, .07); }
.nowrap { white-space: nowrap; }
.num { text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- dialogs: wide, tabs, scroll ---------- */
.dialog.wide { width: min(860px, calc(100vw - 32px)); }
.dialog[open] { display: flex; flex-direction: column; }
.dialog-body-wrap, .dialog.wide > form { display: flex; flex-direction: column; min-height: 0; max-height: calc(100vh - 42px); }
.dialog-scroll { overflow: auto; padding: 14px 20px 20px; min-height: 0; }
.tab-panels { overflow: auto; min-height: 0; flex: 1; }
.tabs { display: flex; gap: 2px; padding: 0 14px; border-bottom: 1px solid var(--border); overflow-x: auto; }
.tabs button {
  padding: 10px 12px; border: 0; background: none; color: var(--text-2); font: inherit; font-size: 13px; font-weight: 600;
  cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; white-space: nowrap;
}
.tabs button:hover { color: var(--text); }
.tabs button.on { color: var(--text); border-bottom-color: var(--accent); }
.dialog input:not([type]), .dialog input[type="email"], .dialog input[type="number"], .dialog input[type="tel"], .dialog input[type="search"] {
  height: 36px; padding: 0 10px; border-radius: 9px;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font: inherit;
}
.dialog textarea {
  min-height: 70px; padding: 8px 10px; border-radius: 9px; resize: vertical;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font: inherit;
}
.dialog textarea:focus { outline: none; border-color: var(--accent); }
.input-sm { height: 30px !important; font-size: 12.5px; }
.row.three { display: grid; grid-template-columns: repeat(3, 1fr); }
.row-tight { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.inline-form { margin-top: 18px; padding: 14px 16px; border-radius: 12px; background: var(--surface-2); display: grid; gap: 10px; }
.inline-form h3 { font-size: 13px; }
.inline-form label { display: grid; gap: 5px; font-size: 12.5px; color: var(--text-2); }
.inline-form input, .inline-form select { background: var(--surface) !important; }
.inline-form .form-error { margin: 0; }
.split { display: inline-flex; }
.split .btn:first-child { border-top-right-radius: 0; border-bottom-right-radius: 0; }
.split .btn:last-child { border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: 0; }
.spacer { flex: 1; }
.section-title { font-size: 13px; margin: 20px 0 8px; color: var(--text-2); }
.section-title:first-child { margin-top: 0; }
.health-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
.health-grid .kpi { box-shadow: none; background: var(--surface-2); min-width: 0; }

@media (max-width: 900px) {
  .ml-metrics, .ml-grid, .row.three { grid-template-columns: 1fr; }
  .map-toolbar { max-width: calc(100% - 20px); }
}

/* ===================================================================
   v2.1 relief operations: SOS, emergency alerts, camps & supplies
   =================================================================== */
.sos-top-btn {
  position: relative; height: 34px; padding: 0 12px; border-radius: 9px; cursor: pointer;
  border: 1px solid color-mix(in srgb, var(--severe) 45%, var(--border)); background: rgba(220, 60, 61, .1);
  color: var(--severe); font: inherit; font-weight: 800; letter-spacing: .06em; font-size: 12.5px;
}
.sos-top-btn:hover { background: rgba(220, 60, 61, .18); }
.sos-top-btn.alarm { background: var(--severe); color: #fff; border-color: var(--severe); animation: sos-pulse 1.6s infinite; }
.sos-top-btn .badge { top: -6px; right: -6px; }
@keyframes sos-pulse { 50% { box-shadow: 0 0 0 6px rgba(220, 60, 61, .25); } }

.emergency-banner { display: grid; gap: 8px; padding: 12px 24px 0; }
.em-item, .em-row {
  display: flex; align-items: flex-start; gap: 12px; padding: 11px 14px; border-radius: 12px;
  border: 1px solid var(--em); border-left-width: 5px;
  background: color-mix(in srgb, var(--em) 12%, var(--surface));
}
.em-row + .em-row { margin-top: 8px; }
.em-main { flex: 1; display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.em-main span:not(.muted) { white-space: pre-line; }
.em-row > div { flex: 1; min-width: 0; }
.severity-pick { display: flex; gap: 8px; flex-wrap: wrap; }
.sev {
  display: flex !important; align-items: center; gap: 6px; padding: 8px 12px; border-radius: 10px; cursor: pointer;
  border: 2px solid var(--border); background: var(--surface); color: var(--text) !important; font-weight: 650; font-size: 13px !important;
}
.sev input { accent-color: var(--em); }
.sev:has(input:checked) { border-color: var(--em); background: color-mix(in srgb, var(--em) 14%, var(--surface)); }
.em-preview { padding: 10px 12px; border-radius: 10px; border-left: 4px solid var(--em, var(--accent)); background: var(--surface); font-size: 13px; display: grid; gap: 2px; }
.em-preview div:last-child { white-space: pre-line; }
.btn.danger-fill { background: var(--severe); border-color: var(--severe); color: #fff; }

.dialog.xwide { width: min(1120px, calc(100vw - 32px)); }
.sos-counts { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.sos-count { padding: 4px 10px; border-radius: 8px; background: var(--surface-2); font-size: 12.5px; }
.sos-count.open b { color: var(--severe); }
.prio { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; font-weight: 750; color: #fff; white-space: nowrap; }
.prio.critical { background: var(--severe); }
.prio.high { background: var(--high); color: #10131a; }
.prio.normal { background: var(--moderate); color: #10131a; }
.sos-status { font-size: 12px; font-weight: 650; padding: 2px 8px; border-radius: 99px; background: var(--surface-2); white-space: nowrap; }
.sos-status.open { background: rgba(220, 60, 61, .16); color: var(--severe); }
.sos-status.acknowledged { background: rgba(251, 179, 21, .18); }
.sos-status.dispatched { background: var(--accent-soft); color: var(--accent); }
.sos-status.resolved { background: rgba(10, 172, 35, .14); }
.sos-msg { color: var(--text-2); font-style: italic; max-width: 340px; overflow-wrap: anywhere; }
.needs-cell { font-size: 12.5px; white-space: nowrap; }
.sos-info { display: grid; gap: 8px; padding: 4px 0 12px; font-size: 13.5px; }
.sos-info ul { margin: 6px 0 0; padding-left: 18px; }
.status-buttons { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; padding: 10px 0 14px; border-top: 1px solid var(--border); }
.sos-pin {
  display: grid; place-items: center; width: 34px; height: 20px; border-radius: 6px; font-size: 10px; font-weight: 800;
  color: #fff; background: var(--moderate); border: 2px solid #fff; box-shadow: 0 2px 8px rgba(0, 0, 0, .4);
}
.sos-pin.high { background: var(--high); }
.sos-pin.critical { background: var(--severe); }
.sos-pin.open.critical { animation: sos-pulse 1.4s infinite; }
.sos-pin.dispatched { outline: 2px dashed var(--accent); outline-offset: 2px; }
.check-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 6px 12px; }

.occ { display: grid; gap: 4px; font-size: 12.5px; }
.occ .progress span { background: var(--low); }
.tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; }
.tag { font-size: 11.5px; padding: 2px 7px; border-radius: 6px; background: var(--surface-2); }
.tag.ok::before, .tag.low::before, .tag.out::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 2px; margin-right: 5px; }
.tag.ok::before { background: var(--low); }
.tag.low::before { background: var(--moderate); }
.tag.out::before { background: var(--severe); }
.qty-btn {
  width: 24px; height: 24px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-2);
  color: var(--text); cursor: pointer; font-size: 14px; line-height: 1; margin: 0 4px;
}
.qty-btn:hover { background: var(--surface-3); }
.res-head { padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 12px; }
.locate-camp { display: flex; gap: 12px; align-items: flex-start; padding: 12px 0; border-bottom: 1px solid var(--border); }
.locate-camp .occ { margin-top: 6px; max-width: 320px; }
.locate-actions { display: flex; flex-direction: column; gap: 6px; }
.you-dot { width: 18px; height: 18px; border-radius: 50%; background: var(--accent); border: 3px solid #fff; box-shadow: 0 0 0 6px rgba(51, 140, 237, .3); }
.shelter-actions { display: flex; flex-direction: column; gap: 4px; align-items: stretch; }
.short-line { color: var(--severe); }
@media (max-width: 900px) {
  .emergency-banner { padding: 12px 16px 0; }
  .locate-camp { flex-wrap: wrap; }
  .locate-actions { flex-direction: row; }
}
.sos-top-btn.alarm .badge { background: #fff; color: var(--severe); }
.dialog form.row { flex-direction: row; align-items: flex-end; }
#occupancy-form label { flex: none; text-align: left; }
'''


# ============================================================================
# DASHBOARD STATIC FILE: i18n.js
# ============================================================================

I18N_JS = r'''/* =====================================================================
   FloodGuard AI – shared client core and translations
   Loaded first. Defines the global FG object (event hooks, current
   user and language) and t() with English, Hindi and Tamil strings.
   ===================================================================== */
"use strict";

const ROLE_RANK = { viewer: 1, operator: 2, admin: 3 };

const FG = {
  lang: ["en", "hi", "ta"].includes(localStorage.getItem("fg-lang")) ? localStorage.getItem("fg-lang") : "en",
  user: null,
  mapClickHandler: null,
  _hooks: {},
  on(name, fn) { (this._hooks[name] ||= []).push(fn); },
  emit(name, ...args) {
    for (const fn of this._hooks[name] || []) {
      try { fn(...args); } catch (err) { console.error(`FloodGuard hook "${name}" failed:`, err); }
    }
  },
  can(role) {
    return !!this.user && (ROLE_RANK[this.user.role] || 0) >= (ROLE_RANK[role] || 99);
  },
};

/* ------------------------------------------------------------- dictionaries */
const I18N = {
  en: {
    "action.cancel": "Cancel", "action.delete": "Delete", "action.edit": "Edit", "action.pdf": "PDF report",
    "action.print": "Evacuation sheet", "action.refresh": "Refresh", "action.regenerate": "Regenerate",
    "action.remove": "Remove", "action.save": "Save",
    "alerts.allClear": "All clear", "alerts.markAll": "Mark all read", "alerts.markRead": "Mark read",
    "alerts.none": "No alerts yet", "alerts.noneHint": "You'll see a notice here when a watched place's risk rises.",
    "alerts.title": "Alerts",
    "analysing": "Analysing…",
    "audit.none": "No matching entries.",
    "briefing.failed": "The briefing could not be written right now. Try again in a moment.",
    "briefing.source": "Written by {source}", "briefing.writing": "Writing…",
    "card.actions": "What to do now", "card.briefing": "AI briefing", "card.history": "Risk history",
    "card.outlook": "7-day flood outlook", "card.outlookHint": "Daily risk, rain and chance of rain",
    "card.river": "River discharge (m³/s)", "card.whatif": "What-if simulator",
    "card.whatifHint": "Add rain on top of today's forecast", "card.why": "Why this score",
    "card.whyHint": "Points each driver adds",
    "chance": "{p}% chance of rain",
    "conf.high": "high", "conf.medium": "medium", "conf.low": "low",
    "confidence": "Confidence: {c}",
    "confirm.remove": "Stop watching {name}? Its history will be deleted.",
    "elevation": "Elevation {m} m",
    "empty.title": "Watch a place for flood risk",
    "empty.hint": "Search for a place above, click anywhere on a map, or start with one of these:",
    "error.charts": "Charts could not load (no internet?). Numbers still work.",
    "error.map": "The map could not load (no internet?).",
    "error.offline": "Cannot reach the FloodGuard server. Is it still running?",
    "fetching": "Fetching the latest forecast…",
    "footer.disclaimer": "Not an official warning service.",
    "gauge.cap": "Risk score out of 100",
    "gauge.label": "Risk score {score} of 100, {level}",
    "health.channels": "Alert channels", "health.cycles": "cycles", "health.data": "Stored data",
    "health.database": "Database", "health.duration": "Training time", "health.lastError": "Last error",
    "health.latency": "Latency", "health.models": "Trained river models", "health.monitor": "Monitor",
    "health.noModels": "No river models trained yet.", "health.off": "Off", "health.on": "On",
    "health.pingHint": "Press “Check data sources” to test the weather and river APIs.",
    "health.problem": "Problem", "health.samples": "Samples", "health.sent": "Sent",
    "health.trained": "Trained", "health.upstream": "Data sources", "health.uptime": "Uptime", "health.version": "Version",
    "history.empty": "History builds up automatically — the monitor checks every {n} minutes.",
    "history.note": "{n} checks over {days} days. Highest: {score} on {when}.",
    "history.risk": "Risk {score} ({level})",
    "kpi.none": "None", "kpi.noRiver": "No major river here", "kpi.past7": "Rain, past 7 days",
    "kpi.past7sub": "Measured", "kpi.rain24": "Rain, next 24 h", "kpi.rain24sub": "Up to {p}% chance",
    "kpi.rain72": "Rain, next 72 h", "kpi.rain72sub": "Wettest: {mm} mm on {day}",
    "kpi.return": "River return period", "kpi.returnNone": "No river data",
    "kpi.returnSub": "How rare the forecast peak is", "kpi.river": "River peak (7 days)",
    "kpi.riverNone": "River", "kpi.riverSub": "{day} · now {now}", "kpi.soil": "Soil moisture",
    "legend.title": "Risk scale",
    "level.high": "High", "level.low": "Low", "level.moderate": "Moderate", "level.severe": "Severe",
    "localTime": "Times in {tz}",
    "map.addShelter": "Add shelter", "map.addWatch": "Watch this place", "map.cancel": "Cancel",
    "map.checkFailed": "Could not check this spot", "map.checking": "Checking this spot…",
    "map.drawCount": "{n} corners. Click the first corner, double-click or press Finish to close the zone.",
    "map.drawHint": "Click the map to add corners. Finish when done.", "map.drawZone": "Draw zone",
    "map.finish": "Finish", "map.hint": "Click the map to check any spot",
    "map.needThree": "A zone needs at least 3 corners.",
    "map.shelterHint": "Click the map where the shelter is.", "map.shelters": "Shelters",
    "map.undo": "Undo", "map.zones": "Zones",
    "menu.audit": "Audit log", "menu.health": "System health", "menu.logout": "Sign out",
    "menu.password": "Change password", "menu.users": "Users", "menu.zones": "Zones & shelters",
    "ml.ahead": "Ahead", "ml.askOperator": "An operator or admin can train it.",
    "ml.backtest": "Backtest: 3-day forecasts vs what happened", "ml.bullet1": "Learns from 10 years of this river's daily flow and rain.",
    "ml.bullet2": "Tested on the last 2 years it never saw while learning.",
    "ml.bullet3": "Takes about 10–30 seconds and runs on this computer.",
    "ml.byHorizon": "Accuracy by forecast length", "ml.days": "{n} d", "ml.delete": "Delete",
    "ml.deleteConfirm": "Delete the trained model for this river? You can train it again later.",
    "ml.deleted": "Model deleted.", "ml.detect": "Floods caught",
    "ml.detectSub": "of {n} high-flow days in the test years",
    "ml.explain": "Train a machine-learning model for this river to get a second, data-driven flow forecast next to GloFAS.",
    "ml.footer": "Trained {when} on {from}–{to} data; tested from {test}. Training took {s} s.",
    "ml.mae": "Avg error (m³/s)", "ml.noRiver": "No major river here, so there is nothing to learn from.",
    "ml.nse": "NSE score (3 days)", "ml.nseSub": "1 = perfect · “no change” scores {p}",
    "ml.observed": "Observed", "ml.predicted": "Model (3 days ahead)", "ml.ready": "River model trained.",
    "ml.reliesOn": "What it relies on", "ml.retrain": "Retrain", "ml.series": "AI model forecast",
    "ml.skill": "Better than “no change”", "ml.skillSub": "Error cut vs assuming flow stays the same (3 days)",
    "ml.started": "Training started. This takes about half a minute.", "ml.title": "AI river model",
    "ml.train": "Train model", "ml.training": "Training…",
    "ml.trainingHint": "You can keep using the dashboard while it trains.",
    "ml.verdictGood": "Reliable: this model clearly beats a simple “no change” guess.",
    "ml.verdictOk": "Useful: a little better than a simple “no change” guess. Use it alongside GloFAS.",
    "ml.verdictPoor": "Not reliable here: it does no better than a simple “no change” guess. Rely on GloFAS.",
    "ml.vsPersist": "vs “no change”",
    "monitor.checking": "Checking…", "monitor.failed": "Last check failed", "monitor.live": "Live",
    "monitor.liveAgo": "Live · {ago}", "monitor.offline": "Offline",
    "notify.denied": "Desktop notifications are blocked in this browser.",
    "notify.enable": "Enable desktop notifications", "notify.on": "Desktop notifications on.",
    "pending": "Pending",
    "pw.changed": "Password changed.", "pw.mismatch": "The new passwords do not match.",
    "rain.dailyNote": "Bars left of today are measured; the rest is forecast.",
    "rain.dailyTitle": "Daily rain (mm)", "rain.days14": "14 days", "rain.forecast": "forecast",
    "rain.heavyLine": "Very heavy (64.5 mm)", "rain.hourlyNote": "Hourly forecast for the next 3 days.",
    "rain.hourlyTitle": "Hourly rain (mm)", "rain.measured": "measured", "rain.next72": "Next 72 h",
    "risk.chip": "{level} risk",
    "river.badge": "1-in-{n}-year flow", "river.band": "Likely range",
    "river.mlNote": "The dashed violet line is this river's own AI model.",
    "river.noneNote": "No major river at this spot.", "river.normal": "Normal flow",
    "river.note": "GloFAS forecast with its likely range.", "river.p90": "Top 10% of days",
    "river.p99": "Top 1% of days", "river.pct": "Peak is {p}% of the 10-year median.",
    "river.range": "Range", "river.series": "Discharge", "river.unavailable": "River forecast unavailable right now.",
    "role.admin": "Admin", "role.operator": "Operator", "role.viewer": "Viewer",
    "search.placeholder": "Search a city, town or village…",
    "search.viewerPlaceholder": "Viewers can browse watched places only",
    "settings.clearConfirm": "Remove the saved secret?", "settings.cleared": "Removed.",
    "settings.connectedAs": "Connected as", "settings.fromEnv": "Set by an environment variable",
    "settings.keepPassword": "Saved — leave blank to keep", "settings.keepToken": "Saved — leave blank to keep",
    "settings.notSet": "Not set", "settings.saved": "Settings saved.",
    "settings.tabAI": "AI", "settings.tabBackup": "Backup", "settings.tabEmail": "Email",
    "settings.tabMonitoring": "Monitoring", "settings.testSent": "Test message sent via {channel}.",
    "settings.title": "Settings",
    "shelter.addHint": "Use “Add shelter” on the map.", "shelter.capacity": "{n} people",
    "shelter.closed": "Closed", "shelter.deleteConfirm": "Delete shelter {name}?",
    "shelter.deleted": "Deleted {name}.", "shelter.directions": "Directions",
    "shelter.distance": "{km} km {dir} · about {min} min walk", "shelter.edit": "Edit shelter",
    "shelter.new": "New shelter", "shelter.none": "No shelters yet.",
    "shelter.noneNear": "No open shelters within 50 km.", "shelter.open": "Open", "shelter.saved": "Saved {name}.",
    "shelters.manage": "Manage", "shelters.title": "Nearest shelters",
    "sim.extra": "Extra rain today:", "sim.hint": "Move the slider to see how the risk would change.",
    "sim.note": "With {mm} mm more rain today:",
    "soil.dry": "Dry", "soil.moist": "Moist", "soil.saturated": "Saturated", "soil.wet": "Wet",
    "tg.connecting": "Connecting…",
    "tg.howto": "Message the bot /start to subscribe.", "tg.notConnected": "Telegram not connected",
    "tg.off": "Telegram alerts off", "tg.offHint": "Get flood alerts on your phone.",
    "tg.on": "Telegram alerts on", "tg.setup": "Set up", "tg.subscribers": "{n} subscribed.",
    "time.hours": "{n} h ago", "time.min": "{n} min ago", "time.never": "never", "time.now": "just now",
    "toast.already": "{name} is already on your watchlist.", "toast.rechecking": "Re-checking every place…",
    "toast.removed": "Stopped watching {name}.", "toast.updated": "{name} updated.",
    "toast.watching": "Now watching {name}.",
    "today": "Today", "unit.yr": "yr", "updated": "Updated {time}",
    "users.active": "Active", "users.added": "Added {name}.",
    "users.deleteConfirm": "Delete user {name}? This cannot be undone.", "users.deleted": "Deleted {name}.",
    "users.disable": "Disable", "users.disabled": "Disabled", "users.enable": "Enable",
    "users.reset": "Reset password", "users.resetDone": "Password reset for {name}. They have been signed out everywhere.",
    "users.resetPrompt": "New password for {name} (at least 8 characters, letters and numbers):",
    "users.roleChanged": "Role updated for {name}.", "users.you": "you",
    "watchlist.empty": "No places yet. Search above to add one.", "watchlist.sortRisk": "Risk",
    "watchlist.title": "Watchlist",
    "feat.log_q": "Today's river flow", "feat.dq_1": "Change since yesterday", "feat.dq_3": "Change over 3 days",
    "feat.dq_7": "Change over 7 days", "feat.q_rel": "Flow compared with normal", "feat.rain_1": "Rain today",
    "feat.rain_3": "Rain, past 3 days", "feat.rain_7": "Rain, past 7 days", "feat.rain_14": "Rain, past 14 days",
    "feat.rain_30": "Rain, past 30 days", "feat.rain_next": "Forecast rain ahead",
    "feat.doy_sin": "Season", "feat.doy_cos": "Season (shifted)",
    "zone.before": "Score without zones: {score}.", "zone.deleteConfirm": "Delete zone {name}?",
    "zone.deleted": "Deleted {name}.", "zone.edit": "Edit zone",
    "zone.imported": "Imported {z} zones and {s} shelters.",
    "zone.info": "{n} corners · {area} km² · {effect}", "zone.inside": "Inside: {names}.",
    "zone.kind.flood_prone": "Flood-prone", "zone.kind.high_risk": "High risk",
    "zone.kind.restricted": "Restricted / no entry", "zone.kind.safe": "Safe / higher ground",
    "zone.lowers": "lowers risk by {n} points", "zone.new": "New zone", "zone.noEffect": "does not change the score",
    "zone.none": "No zones yet. Use “Draw zone” on the map.", "zone.points": "pts",
    "zone.raises": "raises risk by {n} points", "zone.saved": "Saved {name}.", "zone.show": "Show",
  },

  hi: {
    "action.cancel": "रद्द करें", "action.delete": "हटाएँ", "action.edit": "बदलें", "action.pdf": "PDF रिपोर्ट",
    "action.print": "निकासी पत्रक", "action.refresh": "ताज़ा करें", "action.regenerate": "फिर से लिखें",
    "action.remove": "हटाएँ", "action.save": "सहेजें",
    "alerts.allClear": "सब सुरक्षित", "alerts.markAll": "सभी पढ़े गए", "alerts.markRead": "पढ़ा गया",
    "alerts.none": "अभी कोई चेतावनी नहीं", "alerts.noneHint": "किसी निगरानी वाली जगह का जोखिम बढ़ने पर यहाँ सूचना दिखेगी।",
    "alerts.title": "चेतावनियाँ",
    "analysing": "विश्लेषण हो रहा है…",
    "audit.none": "कोई मिलती प्रविष्टि नहीं।",
    "briefing.failed": "अभी ब्रीफ़िंग नहीं लिखी जा सकी। थोड़ी देर बाद फिर कोशिश करें।",
    "briefing.source": "{source} द्वारा लिखा गया", "briefing.writing": "लिखा जा रहा है…",
    "card.actions": "अभी क्या करें", "card.briefing": "AI ब्रीफ़िंग", "card.history": "जोखिम इतिहास",
    "card.outlook": "7 दिन का बाढ़ पूर्वानुमान", "card.outlookHint": "रोज़ का जोखिम, बारिश और बारिश की संभावना",
    "card.river": "नदी का बहाव (m³/s)", "card.whatif": "क्या-अगर सिम्युलेटर",
    "card.whatifHint": "आज के पूर्वानुमान में अतिरिक्त बारिश जोड़ें", "card.why": "यह स्कोर क्यों",
    "card.whyHint": "हर कारक कितने अंक जोड़ता है",
    "chance": "बारिश की {p}% संभावना",
    "conf.high": "उच्च", "conf.medium": "मध्यम", "conf.low": "कम",
    "confidence": "विश्वसनीयता: {c}",
    "confirm.remove": "{name} की निगरानी बंद करें? इसका इतिहास मिट जाएगा।",
    "elevation": "ऊँचाई {m} मी",
    "empty.title": "बाढ़ जोखिम के लिए किसी जगह की निगरानी करें",
    "empty.body": "FloodGuard AI बारिश का पूर्वानुमान, मिट्टी की नमी, नदी का बहाव और भूभाग मिलाकर हर जगह के लिए 0–100 का स्पष्ट बाढ़ जोखिम स्कोर देता है।",
    "empty.hint": "ऊपर कोई जगह खोजें, नक्शे पर कहीं भी क्लिक करें, या इनमें से किसी से शुरू करें:",
    "error.charts": "चार्ट लोड नहीं हो सके (इंटरनेट नहीं?)। आँकड़े फिर भी काम करते हैं।",
    "error.map": "नक्शा लोड नहीं हो सका (इंटरनेट नहीं?)।",
    "error.offline": "FloodGuard सर्वर से संपर्क नहीं हो पा रहा। क्या वह चल रहा है?",
    "fetching": "नवीनतम पूर्वानुमान लाया जा रहा है…",
    "footer.data": "मौसम और नदी डेटा:", "footer.disclaimer": "यह आधिकारिक चेतावनी सेवा नहीं है।",
    "gauge.cap": "100 में से जोखिम स्कोर",
    "gauge.label": "जोखिम स्कोर 100 में से {score}, {level}",
    "health.channels": "चेतावनी चैनल", "health.cycles": "चक्र", "health.data": "संग्रहित डेटा",
    "health.database": "डेटाबेस", "health.duration": "प्रशिक्षण समय", "health.lastError": "अंतिम त्रुटि",
    "health.latency": "विलंब", "health.models": "प्रशिक्षित नदी मॉडल", "health.monitor": "निगरानी",
    "health.noModels": "अभी कोई नदी मॉडल प्रशिक्षित नहीं।", "health.off": "बंद", "health.on": "चालू",
    "health.pingHint": "मौसम और नदी API जाँचने के लिए “डेटा स्रोत जाँचें” दबाएँ।",
    "health.problem": "समस्या", "health.samples": "नमूने", "health.sent": "भेजे गए",
    "health.trained": "प्रशिक्षित", "health.upstream": "डेटा स्रोत", "health.uptime": "चालू समय", "health.version": "संस्करण",
    "history.empty": "इतिहास अपने आप बनता है — निगरानी हर {n} मिनट में जाँच करती है।",
    "history.note": "{days} दिनों में {n} जाँचें। सबसे अधिक: {score}, {when} को।",
    "history.risk": "जोखिम {score} ({level})",
    "kpi.none": "कोई नहीं", "kpi.noRiver": "यहाँ कोई बड़ी नदी नहीं", "kpi.past7": "बारिश, पिछले 7 दिन",
    "kpi.past7sub": "मापी गई", "kpi.rain24": "बारिश, अगले 24 घंटे", "kpi.rain24sub": "{p}% तक संभावना",
    "kpi.rain72": "बारिश, अगले 72 घंटे", "kpi.rain72sub": "सबसे अधिक: {day} को {mm} मिमी",
    "kpi.return": "नदी पुनरावृत्ति अवधि", "kpi.returnNone": "नदी डेटा नहीं",
    "kpi.returnSub": "पूर्वानुमानित चरम कितना दुर्लभ है", "kpi.river": "नदी चरम (7 दिन)",
    "kpi.riverNone": "नदी", "kpi.riverSub": "{day} · अभी {now}", "kpi.soil": "मिट्टी की नमी",
    "legend.title": "जोखिम पैमाना",
    "level.high": "उच्च", "level.low": "कम", "level.moderate": "मध्यम", "level.severe": "गंभीर",
    "localTime": "समय {tz} में",
    "map.addShelter": "आश्रय जोड़ें", "map.addWatch": "इस जगह की निगरानी करें", "map.cancel": "रद्द करें",
    "map.checkFailed": "इस जगह की जाँच नहीं हो सकी", "map.checking": "इस जगह की जाँच हो रही है…",
    "map.drawCount": "{n} कोने। ज़ोन बंद करने के लिए पहले कोने पर क्लिक करें, डबल-क्लिक करें या “पूरा करें” दबाएँ।",
    "map.drawHint": "कोने जोड़ने के लिए नक्शे पर क्लिक करें। हो जाने पर “पूरा करें” दबाएँ।", "map.drawZone": "ज़ोन बनाएँ",
    "map.finish": "पूरा करें", "map.hint": "किसी भी जगह की जाँच के लिए नक्शे पर क्लिक करें",
    "map.needThree": "ज़ोन के लिए कम से कम 3 कोने चाहिए।",
    "map.shelterHint": "नक्शे पर वहाँ क्लिक करें जहाँ आश्रय है।", "map.shelters": "आश्रय",
    "map.undo": "पूर्ववत", "map.zones": "ज़ोन",
    "menu.audit": "ऑडिट लॉग", "menu.health": "सिस्टम स्थिति", "menu.logout": "साइन आउट",
    "menu.password": "पासवर्ड बदलें", "menu.users": "उपयोगकर्ता", "menu.zones": "ज़ोन और आश्रय",
    "ml.ahead": "आगे", "ml.askOperator": "कोई ऑपरेटर या एडमिन इसे प्रशिक्षित कर सकता है।",
    "ml.backtest": "बैकटेस्ट: 3 दिन का पूर्वानुमान बनाम वास्तविकता", "ml.bullet1": "इस नदी के 10 साल के दैनिक बहाव और बारिश से सीखता है।",
    "ml.bullet2": "पिछले 2 सालों पर परखा जाता है, जिन्हें सीखते समय नहीं देखा।",
    "ml.bullet3": "लगभग 10–30 सेकंड लगते हैं और इसी कंप्यूटर पर चलता है।",
    "ml.byHorizon": "पूर्वानुमान अवधि के अनुसार सटीकता", "ml.days": "{n} दिन", "ml.delete": "हटाएँ",
    "ml.deleteConfirm": "इस नदी का प्रशिक्षित मॉडल हटाएँ? आप बाद में फिर प्रशिक्षित कर सकते हैं।",
    "ml.deleted": "मॉडल हटाया गया।", "ml.detect": "पकड़ी गई बाढ़ें",
    "ml.detectSub": "परीक्षण वर्षों के {n} उच्च-बहाव दिनों में से",
    "ml.explain": "GloFAS के साथ दूसरा, डेटा-आधारित बहाव पूर्वानुमान पाने के लिए इस नदी का मशीन-लर्निंग मॉडल प्रशिक्षित करें।",
    "ml.footer": "{when} को {from}–{to} के डेटा पर प्रशिक्षित; {test} से परखा गया। प्रशिक्षण में {s} सेकंड लगे।",
    "ml.mae": "औसत त्रुटि (m³/s)", "ml.noRiver": "यहाँ कोई बड़ी नदी नहीं, इसलिए सीखने को कुछ नहीं है।",
    "ml.nse": "NSE स्कोर (3 दिन)", "ml.nseSub": "1 = पूर्ण · “कोई बदलाव नहीं” का स्कोर {p}",
    "ml.observed": "वास्तविक", "ml.predicted": "मॉडल (3 दिन आगे)", "ml.ready": "नदी मॉडल प्रशिक्षित हो गया।",
    "ml.reliesOn": "यह किस पर निर्भर है", "ml.retrain": "फिर प्रशिक्षित करें", "ml.series": "AI मॉडल पूर्वानुमान",
    "ml.skill": "“कोई बदलाव नहीं” से बेहतर", "ml.skillSub": "बहाव स्थिर मानने की तुलना में त्रुटि में कमी (3 दिन)",
    "ml.started": "प्रशिक्षण शुरू हुआ। लगभग आधा मिनट लगेगा।", "ml.title": "AI नदी मॉडल",
    "ml.train": "मॉडल प्रशिक्षित करें", "ml.training": "प्रशिक्षण हो रहा है…",
    "ml.trainingHint": "प्रशिक्षण के दौरान आप डैशबोर्ड इस्तेमाल करते रह सकते हैं।",
    "ml.verdictGood": "विश्वसनीय: यह मॉडल “कोई बदलाव नहीं” वाले साधारण अनुमान से साफ़ बेहतर है।",
    "ml.verdictOk": "उपयोगी: साधारण अनुमान से थोड़ा बेहतर। इसे GloFAS के साथ इस्तेमाल करें।",
    "ml.verdictPoor": "यहाँ विश्वसनीय नहीं: साधारण अनुमान से बेहतर नहीं। GloFAS पर भरोसा करें।",
    "ml.vsPersist": "बनाम “कोई बदलाव नहीं”",
    "monitor.checking": "जाँच हो रही है…", "monitor.failed": "पिछली जाँच विफल", "monitor.live": "सक्रिय",
    "monitor.liveAgo": "सक्रिय · {ago}", "monitor.offline": "ऑफ़लाइन",
    "notify.denied": "इस ब्राउज़र में डेस्कटॉप सूचनाएँ बंद हैं।",
    "notify.enable": "डेस्कटॉप सूचनाएँ चालू करें", "notify.on": "डेस्कटॉप सूचनाएँ चालू।",
    "pending": "बाकी",
    "pw.changed": "पासवर्ड बदल गया।", "pw.mismatch": "नए पासवर्ड मेल नहीं खाते।",
    "rain.dailyNote": "आज से पहले के बार मापे गए हैं; बाकी पूर्वानुमान है।",
    "rain.dailyTitle": "दैनिक बारिश (मिमी)", "rain.days14": "14 दिन", "rain.forecast": "पूर्वानुमान",
    "rain.heavyLine": "अति भारी (64.5 मिमी)", "rain.hourlyNote": "अगले 3 दिनों का घंटेवार पूर्वानुमान।",
    "rain.hourlyTitle": "घंटेवार बारिश (मिमी)", "rain.measured": "मापी गई", "rain.next72": "अगले 72 घंटे",
    "risk.chip": "{level} जोखिम",
    "river.badge": "{n} साल में एक बार जैसा बहाव", "river.band": "संभावित दायरा",
    "river.mlNote": "बैंगनी डैश वाली रेखा इस नदी का अपना AI मॉडल है।",
    "river.noneNote": "इस जगह कोई बड़ी नदी नहीं।", "river.normal": "सामान्य बहाव",
    "river.note": "GloFAS पूर्वानुमान और उसका संभावित दायरा।", "river.p90": "शीर्ष 10% दिन",
    "river.p99": "शीर्ष 1% दिन", "river.pct": "चरम 10 साल के मध्य मान का {p}% है।",
    "river.range": "दायरा", "river.series": "बहाव", "river.unavailable": "अभी नदी पूर्वानुमान उपलब्ध नहीं।",
    "role.admin": "एडमिन", "role.operator": "ऑपरेटर", "role.viewer": "दर्शक",
    "search.placeholder": "शहर, कस्बा या गाँव खोजें…",
    "search.viewerPlaceholder": "दर्शक केवल निगरानी वाली जगहें देख सकते हैं",
    "settings.clearConfirm": "सहेजा गया गुप्त मान हटाएँ?", "settings.cleared": "हटाया गया।",
    "settings.connectedAs": "इस नाम से जुड़ा:", "settings.fromEnv": "पर्यावरण चर द्वारा सेट",
    "settings.keepPassword": "सहेजा गया — रखने के लिए खाली छोड़ें", "settings.keepToken": "सहेजा गया — रखने के लिए खाली छोड़ें",
    "settings.notSet": "सेट नहीं", "settings.saved": "सेटिंग्स सहेजी गईं।",
    "settings.tabAI": "AI", "settings.tabBackup": "बैकअप", "settings.tabEmail": "ईमेल",
    "settings.tabMonitoring": "निगरानी", "settings.testSent": "{channel} से परीक्षण संदेश भेजा गया।",
    "settings.title": "सेटिंग्स",
    "shelter.addHint": "नक्शे पर “आश्रय जोड़ें” इस्तेमाल करें।", "shelter.capacity": "{n} लोग",
    "shelter.closed": "बंद", "shelter.deleteConfirm": "आश्रय {name} हटाएँ?",
    "shelter.deleted": "{name} हटाया गया।", "shelter.directions": "रास्ता",
    "shelter.distance": "{km} किमी {dir} · लगभग {min} मिनट पैदल", "shelter.edit": "आश्रय बदलें",
    "shelter.new": "नया आश्रय", "shelter.none": "अभी कोई आश्रय नहीं।",
    "shelter.noneNear": "50 किमी के भीतर कोई खुला आश्रय नहीं।", "shelter.open": "खुला", "shelter.saved": "{name} सहेजा गया।",
    "shelters.manage": "प्रबंधन", "shelters.title": "निकटतम आश्रय",
    "sim.extra": "आज अतिरिक्त बारिश:", "sim.hint": "जोखिम कैसे बदलेगा, देखने के लिए स्लाइडर खिसकाएँ।",
    "sim.note": "आज {mm} मिमी अधिक बारिश होने पर:",
    "soil.dry": "सूखी", "soil.moist": "नम", "soil.saturated": "संतृप्त", "soil.wet": "गीली",
    "tg.connecting": "जुड़ रहा है…",
    "tg.howto": "सदस्यता के लिए बॉट को /start भेजें।", "tg.notConnected": "टेलीग्राम नहीं जुड़ा",
    "tg.off": "टेलीग्राम चेतावनियाँ बंद", "tg.offHint": "अपने फ़ोन पर बाढ़ चेतावनियाँ पाएँ।",
    "tg.on": "टेलीग्राम चेतावनियाँ चालू", "tg.setup": "सेट करें", "tg.subscribers": "{n} सदस्य।",
    "time.hours": "{n} घंटे पहले", "time.min": "{n} मिनट पहले", "time.never": "कभी नहीं", "time.now": "अभी",
    "toast.already": "{name} पहले से निगरानी सूची में है।", "toast.rechecking": "हर जगह की फिर से जाँच…",
    "toast.removed": "{name} की निगरानी बंद।", "toast.updated": "{name} अपडेट हुआ।",
    "toast.watching": "अब {name} की निगरानी हो रही है।",
    "today": "आज", "unit.yr": "वर्ष", "updated": "{time} पर अपडेट",
    "users.active": "सक्रिय", "users.added": "{name} जोड़ा गया।",
    "users.deleteConfirm": "उपयोगकर्ता {name} हटाएँ? इसे वापस नहीं किया जा सकता।", "users.deleted": "{name} हटाया गया।",
    "users.disable": "निष्क्रिय करें", "users.disabled": "निष्क्रिय", "users.enable": "सक्रिय करें",
    "users.reset": "पासवर्ड रीसेट", "users.resetDone": "{name} का पासवर्ड रीसेट हुआ। उन्हें हर जगह से साइन आउट किया गया।",
    "users.resetPrompt": "{name} के लिए नया पासवर्ड (कम से कम 8 अक्षर, अक्षर और अंक):",
    "users.roleChanged": "{name} की भूमिका बदली गई।", "users.you": "आप",
    "watchlist.empty": "अभी कोई जगह नहीं। जोड़ने के लिए ऊपर खोजें।", "watchlist.sortRisk": "जोखिम",
    "watchlist.title": "निगरानी सूची",
    "feat.log_q": "आज का नदी बहाव", "feat.dq_1": "कल से बदलाव", "feat.dq_3": "3 दिन में बदलाव",
    "feat.dq_7": "7 दिन में बदलाव", "feat.q_rel": "सामान्य की तुलना में बहाव", "feat.rain_1": "आज की बारिश",
    "feat.rain_3": "बारिश, पिछले 3 दिन", "feat.rain_7": "बारिश, पिछले 7 दिन", "feat.rain_14": "बारिश, पिछले 14 दिन",
    "feat.rain_30": "बारिश, पिछले 30 दिन", "feat.rain_next": "आगे की अनुमानित बारिश",
    "feat.doy_sin": "मौसम", "feat.doy_cos": "मौसम (खिसका)",
    "zone.before": "ज़ोन के बिना स्कोर: {score}।", "zone.deleteConfirm": "ज़ोन {name} हटाएँ?",
    "zone.deleted": "{name} हटाया गया।", "zone.edit": "ज़ोन बदलें",
    "zone.imported": "{z} ज़ोन और {s} आश्रय आयात किए गए।",
    "zone.info": "{n} कोने · {area} वर्ग किमी · {effect}", "zone.inside": "भीतर: {names}।",
    "zone.kind.flood_prone": "बाढ़-प्रवण", "zone.kind.high_risk": "उच्च जोखिम",
    "zone.kind.restricted": "प्रतिबंधित / प्रवेश निषेध", "zone.kind.safe": "सुरक्षित / ऊँची ज़मीन",
    "zone.lowers": "जोखिम {n} अंक घटाता है", "zone.new": "नया ज़ोन", "zone.noEffect": "स्कोर नहीं बदलता",
    "zone.none": "अभी कोई ज़ोन नहीं। नक्शे पर “ज़ोन बनाएँ” इस्तेमाल करें।", "zone.points": "अंक",
    "zone.raises": "जोखिम {n} अंक बढ़ाता है", "zone.saved": "{name} सहेजा गया।", "zone.show": "दिखाएँ",
  },

  ta: {
    "action.cancel": "ரத்து", "action.delete": "நீக்கு", "action.edit": "திருத்து", "action.pdf": "PDF அறிக்கை",
    "action.print": "வெளியேற்றத் தாள்", "action.refresh": "புதுப்பி", "action.regenerate": "மீண்டும் எழுது",
    "action.remove": "அகற்று", "action.save": "சேமி",
    "alerts.allClear": "அபாயம் நீங்கியது", "alerts.markAll": "அனைத்தும் படித்தது", "alerts.markRead": "படித்தது",
    "alerts.none": "இன்னும் எச்சரிக்கைகள் இல்லை", "alerts.noneHint": "கண்காணிக்கும் இடத்தின் அபாயம் உயர்ந்தால் இங்கே அறிவிப்பு வரும்.",
    "alerts.title": "எச்சரிக்கைகள்",
    "analysing": "பகுப்பாய்வு நடக்கிறது…",
    "audit.none": "பொருந்தும் பதிவுகள் இல்லை.",
    "briefing.failed": "இப்போது சுருக்கத்தை எழுத முடியவில்லை. சிறிது நேரம் கழித்து முயலவும்.",
    "briefing.source": "{source} எழுதியது", "briefing.writing": "எழுதுகிறது…",
    "card.actions": "இப்போது என்ன செய்ய வேண்டும்", "card.briefing": "AI சுருக்கம்", "card.history": "அபாய வரலாறு",
    "card.outlook": "7 நாள் வெள்ள முன்னறிவிப்பு", "card.outlookHint": "தினசரி அபாயம், மழை, மழை வாய்ப்பு",
    "card.river": "ஆற்று நீரோட்டம் (m³/s)", "card.whatif": "என்ன-என்றால் சிமுலேட்டர்",
    "card.whatifHint": "இன்றைய முன்னறிவிப்புடன் கூடுதல் மழையைச் சேர்க்கவும்", "card.why": "இந்த மதிப்பெண் ஏன்",
    "card.whyHint": "ஒவ்வொரு காரணியும் சேர்க்கும் புள்ளிகள்",
    "chance": "{p}% மழை வாய்ப்பு",
    "conf.high": "அதிகம்", "conf.medium": "நடுத்தரம்", "conf.low": "குறைவு",
    "confidence": "நம்பகத்தன்மை: {c}",
    "confirm.remove": "{name} கண்காணிப்பை நிறுத்தவா? அதன் வரலாறு நீக்கப்படும்.",
    "elevation": "உயரம் {m} மீ",
    "empty.title": "வெள்ள அபாயத்திற்காக ஓர் இடத்தைக் கண்காணிக்கவும்",
    "empty.body": "FloodGuard AI மழை முன்னறிவிப்பு, மண் ஈரப்பதம், ஆற்று நீரோட்டம், நிலப்பரப்பு ஆகியவற்றை இணைத்து ஒவ்வொரு இடத்திற்கும் 0–100 தெளிவான வெள்ள அபாய மதிப்பெண் தருகிறது.",
    "empty.hint": "மேலே ஓர் இடத்தைத் தேடவும், வரைபடத்தில் எங்கும் கிளிக் செய்யவும், அல்லது இவற்றில் ஒன்றிலிருந்து தொடங்கவும்:",
    "error.charts": "வரைபடங்கள் ஏற்றப்படவில்லை (இணையம் இல்லையா?). எண்கள் வேலை செய்யும்.",
    "error.map": "வரைபடம் ஏற்றப்படவில்லை (இணையம் இல்லையா?).",
    "error.offline": "FloodGuard சேவையகத்தை அணுக முடியவில்லை. அது இயங்குகிறதா?",
    "fetching": "சமீபத்திய முன்னறிவிப்பைப் பெறுகிறது…",
    "footer.data": "வானிலை & ஆற்றுத் தரவு:", "footer.disclaimer": "இது அதிகாரப்பூர்வ எச்சரிக்கைச் சேவை அல்ல.",
    "gauge.cap": "100-க்கு அபாய மதிப்பெண்",
    "gauge.label": "அபாய மதிப்பெண் 100-க்கு {score}, {level}",
    "health.channels": "எச்சரிக்கை வழிகள்", "health.cycles": "சுற்றுகள்", "health.data": "சேமித்த தரவு",
    "health.database": "தரவுத்தளம்", "health.duration": "பயிற்சி நேரம்", "health.lastError": "கடைசி பிழை",
    "health.latency": "தாமதம்", "health.models": "பயிற்சி பெற்ற ஆற்று மாதிரிகள்", "health.monitor": "கண்காணிப்பு",
    "health.noModels": "இன்னும் ஆற்று மாதிரிகள் இல்லை.", "health.off": "முடக்கம்", "health.on": "இயக்கம்",
    "health.pingHint": "வானிலை, ஆற்று API-களைச் சோதிக்க “தரவு மூலங்களைச் சோதி” அழுத்தவும்.",
    "health.problem": "சிக்கல்", "health.samples": "மாதிரிகள்", "health.sent": "அனுப்பியவை",
    "health.trained": "பயிற்சி", "health.upstream": "தரவு மூலங்கள்", "health.uptime": "இயக்க நேரம்", "health.version": "பதிப்பு",
    "history.empty": "வரலாறு தானாக உருவாகும் — கண்காணிப்பு ஒவ்வொரு {n} நிமிடமும் சோதிக்கிறது.",
    "history.note": "{days} நாட்களில் {n} சோதனைகள். அதிகபட்சம்: {score}, {when}.",
    "history.risk": "அபாயம் {score} ({level})",
    "kpi.none": "இல்லை", "kpi.noRiver": "இங்கு பெரிய ஆறு இல்லை", "kpi.past7": "மழை, கடந்த 7 நாள்",
    "kpi.past7sub": "அளவிடப்பட்டது", "kpi.rain24": "மழை, அடுத்த 24 மணி", "kpi.rain24sub": "{p}% வரை வாய்ப்பு",
    "kpi.rain72": "மழை, அடுத்த 72 மணி", "kpi.rain72sub": "அதிகபட்சம்: {day} அன்று {mm} மிமீ",
    "kpi.return": "ஆற்று மீள்நிகழ்வுக் காலம்", "kpi.returnNone": "ஆற்றுத் தரவு இல்லை",
    "kpi.returnSub": "முன்னறிவித்த உச்சம் எவ்வளவு அரிது", "kpi.river": "ஆற்று உச்சம் (7 நாள்)",
    "kpi.riverNone": "ஆறு", "kpi.riverSub": "{day} · இப்போது {now}", "kpi.soil": "மண் ஈரப்பதம்",
    "legend.title": "அபாய அளவுகோல்",
    "level.high": "அதிகம்", "level.low": "குறைவு", "level.moderate": "மிதமானது", "level.severe": "கடுமையானது",
    "localTime": "நேரம் {tz}",
    "map.addShelter": "தங்குமிடம் சேர்", "map.addWatch": "இந்த இடத்தைக் கண்காணி", "map.cancel": "ரத்து",
    "map.checkFailed": "இந்த இடத்தைச் சோதிக்க முடியவில்லை", "map.checking": "இந்த இடத்தைச் சோதிக்கிறது…",
    "map.drawCount": "{n} மூலைகள். மண்டலத்தை மூட முதல் மூலையைக் கிளிக் செய்யவும், இருமுறை கிளிக் செய்யவும் அல்லது “முடி” அழுத்தவும்.",
    "map.drawHint": "மூலைகளைச் சேர்க்க வரைபடத்தில் கிளிக் செய்யவும். முடிந்ததும் “முடி” அழுத்தவும்.", "map.drawZone": "மண்டலம் வரை",
    "map.finish": "முடி", "map.hint": "எந்த இடத்தையும் சோதிக்க வரைபடத்தில் கிளிக் செய்யவும்",
    "map.needThree": "மண்டலத்திற்கு குறைந்தது 3 மூலைகள் தேவை.",
    "map.shelterHint": "தங்குமிடம் உள்ள இடத்தில் வரைபடத்தில் கிளிக் செய்யவும்.", "map.shelters": "தங்குமிடங்கள்",
    "map.undo": "செயல்தவிர்", "map.zones": "மண்டலங்கள்",
    "menu.audit": "தணிக்கைப் பதிவு", "menu.health": "அமைப்பு நிலை", "menu.logout": "வெளியேறு",
    "menu.password": "கடவுச்சொல் மாற்று", "menu.users": "பயனர்கள்", "menu.zones": "மண்டலங்கள் & தங்குமிடங்கள்",
    "ml.ahead": "முன்", "ml.askOperator": "ஆப்பரேட்டர் அல்லது நிர்வாகி இதைப் பயிற்றுவிக்கலாம்.",
    "ml.backtest": "பின்சோதனை: 3 நாள் முன்னறிவிப்பு vs நடந்தது", "ml.bullet1": "இந்த ஆற்றின் 10 ஆண்டு தினசரி நீரோட்டம், மழையிலிருந்து கற்கிறது.",
    "ml.bullet2": "கற்கும்போது பார்க்காத கடைசி 2 ஆண்டுகளில் சோதிக்கப்படுகிறது.",
    "ml.bullet3": "சுமார் 10–30 வினாடிகள் ஆகும், இந்தக் கணினியிலேயே இயங்கும்.",
    "ml.byHorizon": "முன்னறிவிப்பு நீளப்படி துல்லியம்", "ml.days": "{n} நாள்", "ml.delete": "நீக்கு",
    "ml.deleteConfirm": "இந்த ஆற்றின் மாதிரியை நீக்கவா? பின்னர் மீண்டும் பயிற்றுவிக்கலாம்.",
    "ml.deleted": "மாதிரி நீக்கப்பட்டது.", "ml.detect": "கண்டறிந்த வெள்ளங்கள்",
    "ml.detectSub": "சோதனை ஆண்டுகளின் {n} அதிக நீரோட்ட நாட்களில்",
    "ml.explain": "GloFAS-உடன் இரண்டாவது, தரவு அடிப்படையிலான நீரோட்ட முன்னறிவிப்பைப் பெற இந்த ஆற்றுக்கு இயந்திரக் கற்றல் மாதிரியைப் பயிற்றுவிக்கவும்.",
    "ml.footer": "{when} அன்று {from}–{to} தரவில் பயிற்சி; {test} முதல் சோதனை. பயிற்சிக்கு {s} வினாடி.",
    "ml.mae": "சராசரிப் பிழை (m³/s)", "ml.noRiver": "இங்கு பெரிய ஆறு இல்லை, கற்க எதுவும் இல்லை.",
    "ml.nse": "NSE மதிப்பெண் (3 நாள்)", "ml.nseSub": "1 = சரியானது · “மாற்றமில்லை” மதிப்பெண் {p}",
    "ml.observed": "உண்மை", "ml.predicted": "மாதிரி (3 நாள் முன்)", "ml.ready": "ஆற்று மாதிரி தயார்.",
    "ml.reliesOn": "எதைச் சார்ந்துள்ளது", "ml.retrain": "மீண்டும் பயிற்றுவி", "ml.series": "AI மாதிரி முன்னறிவிப்பு",
    "ml.skill": "“மாற்றமில்லை”-ஐ விட சிறப்பு", "ml.skillSub": "நீரோட்டம் மாறாது என்ற அனுமானத்தை விடக் குறைந்த பிழை (3 நாள்)",
    "ml.started": "பயிற்சி தொடங்கியது. சுமார் அரை நிமிடம் ஆகும்.", "ml.title": "AI ஆற்று மாதிரி",
    "ml.train": "மாதிரியைப் பயிற்றுவி", "ml.training": "பயிற்சி நடக்கிறது…",
    "ml.trainingHint": "பயிற்சியின்போது டாஷ்போர்டைத் தொடர்ந்து பயன்படுத்தலாம்.",
    "ml.verdictGood": "நம்பகமானது: “மாற்றமில்லை” என்ற எளிய ஊகத்தை விடத் தெளிவாகச் சிறந்தது.",
    "ml.verdictOk": "பயனுள்ளது: எளிய ஊகத்தை விடச் சற்று சிறந்தது. GloFAS-உடன் பயன்படுத்தவும்.",
    "ml.verdictPoor": "இங்கு நம்பகமில்லை: எளிய ஊகத்தை விடச் சிறப்பில்லை. GloFAS-ஐ நம்பவும்.",
    "ml.vsPersist": "vs “மாற்றமில்லை”",
    "monitor.checking": "சோதிக்கிறது…", "monitor.failed": "கடைசி சோதனை தோல்வி", "monitor.live": "நேரலை",
    "monitor.liveAgo": "நேரலை · {ago}", "monitor.offline": "இணைப்பில்லை",
    "notify.denied": "இந்த உலாவியில் டெஸ்க்டாப் அறிவிப்புகள் தடுக்கப்பட்டுள்ளன.",
    "notify.enable": "டெஸ்க்டாப் அறிவிப்புகளை இயக்கு", "notify.on": "டெஸ்க்டாப் அறிவிப்புகள் இயக்கத்தில்.",
    "pending": "நிலுவையில்",
    "pw.changed": "கடவுச்சொல் மாற்றப்பட்டது.", "pw.mismatch": "புதிய கடவுச்சொற்கள் பொருந்தவில்லை.",
    "rain.dailyNote": "இன்றைக்கு முந்தைய பட்டைகள் அளவிடப்பட்டவை; மற்றவை முன்னறிவிப்பு.",
    "rain.dailyTitle": "தினசரி மழை (மிமீ)", "rain.days14": "14 நாள்", "rain.forecast": "முன்னறிவிப்பு",
    "rain.heavyLine": "மிக கனமழை (64.5 மிமீ)", "rain.hourlyNote": "அடுத்த 3 நாட்களுக்கான மணிநேர முன்னறிவிப்பு.",
    "rain.hourlyTitle": "மணிநேர மழை (மிமீ)", "rain.measured": "அளவிடப்பட்டது", "rain.next72": "அடுத்த 72 மணி",
    "risk.chip": "{level} அபாயம்",
    "river.badge": "{n} ஆண்டுக்கு ஒருமுறை நீரோட்டம்", "river.band": "சாத்தியமான வரம்பு",
    "river.mlNote": "ஊதா கோடு இந்த ஆற்றின் சொந்த AI மாதிரி.",
    "river.noneNote": "இந்த இடத்தில் பெரிய ஆறு இல்லை.", "river.normal": "இயல்பான நீரோட்டம்",
    "river.note": "GloFAS முன்னறிவிப்பும் அதன் சாத்தியமான வரம்பும்.", "river.p90": "மேல் 10% நாட்கள்",
    "river.p99": "மேல் 1% நாட்கள்", "river.pct": "உச்சம் 10 ஆண்டு இடைநிலையின் {p}%.",
    "river.range": "வரம்பு", "river.series": "நீரோட்டம்", "river.unavailable": "ஆற்று முன்னறிவிப்பு இப்போது கிடைக்கவில்லை.",
    "role.admin": "நிர்வாகி", "role.operator": "ஆப்பரேட்டர்", "role.viewer": "பார்வையாளர்",
    "search.placeholder": "நகரம், ஊர் அல்லது கிராமத்தைத் தேடவும்…",
    "search.viewerPlaceholder": "பார்வையாளர்கள் கண்காணிக்கும் இடங்களை மட்டும் பார்க்கலாம்",
    "settings.clearConfirm": "சேமித்த ரகசியத்தை நீக்கவா?", "settings.cleared": "நீக்கப்பட்டது.",
    "settings.connectedAs": "இணைந்துள்ளது:", "settings.fromEnv": "சூழல் மாறியால் அமைக்கப்பட்டது",
    "settings.keepPassword": "சேமிக்கப்பட்டது — வைத்திருக்கக் காலியாக விடவும்", "settings.keepToken": "சேமிக்கப்பட்டது — வைத்திருக்கக் காலியாக விடவும்",
    "settings.notSet": "அமைக்கப்படவில்லை", "settings.saved": "அமைப்புகள் சேமிக்கப்பட்டன.",
    "settings.tabAI": "AI", "settings.tabBackup": "காப்புப்பிரதி", "settings.tabEmail": "மின்னஞ்சல்",
    "settings.tabMonitoring": "கண்காணிப்பு", "settings.testSent": "{channel} வழியாகச் சோதனைச் செய்தி அனுப்பப்பட்டது.",
    "settings.title": "அமைப்புகள்",
    "shelter.addHint": "வரைபடத்தில் “தங்குமிடம் சேர்” பயன்படுத்தவும்.", "shelter.capacity": "{n} பேர்",
    "shelter.closed": "மூடப்பட்டது", "shelter.deleteConfirm": "தங்குமிடம் {name}-ஐ நீக்கவா?",
    "shelter.deleted": "{name} நீக்கப்பட்டது.", "shelter.directions": "வழி",
    "shelter.distance": "{km} கிமீ {dir} · சுமார் {min} நிமிட நடை", "shelter.edit": "தங்குமிடம் திருத்து",
    "shelter.new": "புதிய தங்குமிடம்", "shelter.none": "இன்னும் தங்குமிடங்கள் இல்லை.",
    "shelter.noneNear": "50 கிமீ-க்குள் திறந்த தங்குமிடம் இல்லை.", "shelter.open": "திறந்துள்ளது", "shelter.saved": "{name} சேமிக்கப்பட்டது.",
    "shelters.manage": "நிர்வகி", "shelters.title": "அருகிலுள்ள தங்குமிடங்கள்",
    "sim.extra": "இன்று கூடுதல் மழை:", "sim.hint": "அபாயம் எப்படி மாறும் என்பதைக் காண ஸ்லைடரை நகர்த்தவும்.",
    "sim.note": "இன்று {mm} மிமீ கூடுதல் மழை பெய்தால்:",
    "soil.dry": "உலர்ந்தது", "soil.moist": "ஈரமானது", "soil.saturated": "நிறைவுற்றது", "soil.wet": "நனைந்தது",
    "tg.connecting": "இணைக்கிறது…",
    "tg.howto": "சந்தா சேர பாட்டுக்கு /start அனுப்பவும்.", "tg.notConnected": "டெலிகிராம் இணைக்கப்படவில்லை",
    "tg.off": "டெலிகிராம் எச்சரிக்கைகள் முடக்கம்", "tg.offHint": "உங்கள் தொலைபேசியில் வெள்ள எச்சரிக்கைகளைப் பெறுங்கள்.",
    "tg.on": "டெலிகிராம் எச்சரிக்கைகள் இயக்கம்", "tg.setup": "அமை", "tg.subscribers": "{n} சந்தாதாரர்கள்.",
    "time.hours": "{n} மணி முன்", "time.min": "{n} நிமிடம் முன்", "time.never": "ஒருபோதும் இல்லை", "time.now": "இப்போது",
    "toast.already": "{name} ஏற்கனவே கண்காணிப்புப் பட்டியலில் உள்ளது.", "toast.rechecking": "எல்லா இடங்களையும் மீண்டும் சோதிக்கிறது…",
    "toast.removed": "{name} கண்காணிப்பு நிறுத்தப்பட்டது.", "toast.updated": "{name} புதுப்பிக்கப்பட்டது.",
    "toast.watching": "இப்போது {name} கண்காணிக்கப்படுகிறது.",
    "today": "இன்று", "unit.yr": "ஆண்டு", "updated": "{time}-க்குப் புதுப்பிக்கப்பட்டது",
    "users.active": "செயலில்", "users.added": "{name} சேர்க்கப்பட்டார்.",
    "users.deleteConfirm": "பயனர் {name}-ஐ நீக்கவா? இதைத் திரும்பப் பெற முடியாது.", "users.deleted": "{name} நீக்கப்பட்டார்.",
    "users.disable": "முடக்கு", "users.disabled": "முடக்கப்பட்டது", "users.enable": "இயக்கு",
    "users.reset": "கடவுச்சொல் மீட்டமை", "users.resetDone": "{name}-இன் கடவுச்சொல் மீட்டமைக்கப்பட்டது. எல்லா இடங்களிலிருந்தும் வெளியேற்றப்பட்டார்.",
    "users.resetPrompt": "{name}-க்கான புதிய கடவுச்சொல் (குறைந்தது 8 எழுத்துகள், எழுத்துகளும் எண்களும்):",
    "users.roleChanged": "{name}-இன் பங்கு மாற்றப்பட்டது.", "users.you": "நீங்கள்",
    "watchlist.empty": "இன்னும் இடங்கள் இல்லை. சேர்க்க மேலே தேடவும்.", "watchlist.sortRisk": "அபாயம்",
    "watchlist.title": "கண்காணிப்புப் பட்டியல்",
    "feat.log_q": "இன்றைய ஆற்று நீரோட்டம்", "feat.dq_1": "நேற்றிலிருந்து மாற்றம்", "feat.dq_3": "3 நாளில் மாற்றம்",
    "feat.dq_7": "7 நாளில் மாற்றம்", "feat.q_rel": "இயல்புடன் ஒப்பிட்ட நீரோட்டம்", "feat.rain_1": "இன்றைய மழை",
    "feat.rain_3": "மழை, கடந்த 3 நாள்", "feat.rain_7": "மழை, கடந்த 7 நாள்", "feat.rain_14": "மழை, கடந்த 14 நாள்",
    "feat.rain_30": "மழை, கடந்த 30 நாள்", "feat.rain_next": "வரவிருக்கும் மழை முன்னறிவிப்பு",
    "feat.doy_sin": "பருவம்", "feat.doy_cos": "பருவம் (நகர்த்தியது)",
    "zone.before": "மண்டலங்கள் இல்லாமல் மதிப்பெண்: {score}.", "zone.deleteConfirm": "மண்டலம் {name}-ஐ நீக்கவா?",
    "zone.deleted": "{name} நீக்கப்பட்டது.", "zone.edit": "மண்டலம் திருத்து",
    "zone.imported": "{z} மண்டலங்கள், {s} தங்குமிடங்கள் இறக்குமதி செய்யப்பட்டன.",
    "zone.info": "{n} மூலைகள் · {area} ச.கிமீ · {effect}", "zone.inside": "உள்ளே: {names}.",
    "zone.kind.flood_prone": "வெள்ளம் வரக்கூடியது", "zone.kind.high_risk": "அதிக அபாயம்",
    "zone.kind.restricted": "தடைசெய்யப்பட்டது / நுழைவு இல்லை", "zone.kind.safe": "பாதுகாப்பானது / மேட்டு நிலம்",
    "zone.lowers": "அபாயத்தை {n} புள்ளிகள் குறைக்கிறது", "zone.new": "புதிய மண்டலம்", "zone.noEffect": "மதிப்பெண்ணை மாற்றாது",
    "zone.none": "இன்னும் மண்டலங்கள் இல்லை. வரைபடத்தில் “மண்டலம் வரை” பயன்படுத்தவும்.", "zone.points": "புள்ளி",
    "zone.raises": "அபாயத்தை {n} புள்ளிகள் உயர்த்துகிறது", "zone.saved": "{name} சேமிக்கப்பட்டது.", "zone.show": "காட்டு",
  },
};

/* ------------------------------------------------------------- lookup */
const _missing = new Set();

function t(key, vars) {
  let text = I18N[FG.lang]?.[key] ?? I18N.en[key];
  if (text == null) {
    if (!_missing.has(key)) { _missing.add(key); console.debug(`FloodGuard: no text for "${key}"`); }
    return "";
  }
  if (vars) text = text.replace(/\{(\w+)\}/g, (m, name) => (vars[name] ?? m));
  return text;
}
// app.js chart builders use a local `t` for the chart theme, so they call t2().
const t2 = t;

function levelLabel(level) { return t(`level.${level}`) || level; }

function locale() { return { en: "en-IN", hi: "hi-IN", ta: "ta-IN" }[FG.lang] || "en-IN"; }

/* Translate static markup. The original English is remembered on first
   pass, so switching back to English restores it exactly. */
function applyI18n(root = document) {
  document.documentElement.lang = FG.lang;
  for (const el of root.querySelectorAll("[data-i18n]")) {
    if (el.dataset.i18nEn == null) el.dataset.i18nEn = el.textContent;
    const text = FG.lang === "en" ? null : I18N[FG.lang]?.[el.dataset.i18n];
    el.textContent = text ?? el.dataset.i18nEn;
  }
  for (const [attr, prop] of [["i18nPlaceholder", "placeholder"], ["i18nTitle", "title"]]) {
    const sel = attr === "i18nPlaceholder" ? "[data-i18n-placeholder]" : "[data-i18n-title]";
    for (const el of root.querySelectorAll(sel)) {
      const store = `${attr}En`;
      if (el.dataset[store] == null) el.dataset[store] = el.getAttribute(prop) || "";
      const text = FG.lang === "en" ? null : I18N[FG.lang]?.[el.dataset[attr]];
      el.setAttribute(prop, text ?? el.dataset[store]);
    }
  }
}

function setLanguage(lang) {
  if (!I18N[lang] || lang === FG.lang) return;
  FG.lang = lang;
  localStorage.setItem("fg-lang", lang);
  FG.emit("lang", lang);
}

document.addEventListener("DOMContentLoaded", () => {
  const select = document.getElementById("lang-select");
  if (!select) return;
  select.value = FG.lang;
  select.addEventListener("change", () => setLanguage(select.value));
});

/* ------------------------------------------------------------- relief operations (v2.1) */
Object.assign(I18N.en, {
  "shelters.title": "Nearest relief camps", "map.locateCamp": "Locate camp",
  "menu.camps": "Relief camps & supplies", "menu.publicSos": "Public SOS page",
  "camp.open": "Open", "camp.nearly_full": "Nearly full", "camp.full": "Full", "camp.closed": "Closed",
  "stock.ok": "OK", "stock.low": "Low", "stock.out": "Out",
  "cat.water": "Water", "cat.food": "Food", "cat.medical": "Medical", "cat.shelter": "Shelter & bedding",
  "cat.hygiene": "Hygiene", "cat.rescue": "Rescue equipment", "cat.other": "Other",
  "fac.medical": "Medical aid", "fac.food": "Cooked food", "fac.water": "Drinking water", "fac.power": "Power / phone charging",
  "fac.toilets": "Toilets", "fac.women_children": "Women & children space", "fac.accessible": "Wheelchair accessible", "fac.pets": "Pets allowed",
  "need.rescue": "Rescue", "need.medical": "Medical", "need.evacuation": "Evacuation", "need.food": "Food",
  "need.water": "Water", "need.shelter": "Shelter", "need.other": "Other",
  "camps.title": "Relief camps & supplies", "camps.camps": "Camps", "camps.camp": "Camp", "camps.occupancy": "Occupancy",
  "camps.facilities": "Facilities", "camps.short": "Short of", "camps.shortOf": "Short of", "camps.totals": "Supplies across all camps",
  "camps.item": "Item", "camps.total": "Total", "camps.in": "Camps", "camps.lowAt": "Low at", "camps.supplies": "Supplies",
  "camps.open": "Open camps", "camps.sheltered": "People sheltered", "camps.ofCapacity": "{pct}% of {cap} places",
  "camps.freePlaces": "Free places", "camps.shortCamps": "Camps short of supplies", "camps.free": "{n} free",
  "camps.people": "people", "camps.peopleNow": "People in the camp now", "camps.updatedAgo": "updated {ago}",
  "camps.noStock": "No supplies recorded yet.", "camps.stock": "Stock", "camps.min": "Minimum", "camps.updated": "Updated",
  "camps.set": "Set", "camps.add": "Add supplies", "camps.addBtn": "Add", "camps.category": "Category", "camps.unit": "Unit",
  "camps.notes": "Notes", "camps.kit": "Add standard relief kit",
  "camps.kitHint": "Adds the usual items with minimums sized to the camp's capacity.",
  "camps.kitConfirm": "Add {n} standard items (stock 0, with minimum levels)? Then enter what you actually have.",
  "camps.kitAdded": "Added {n} items. Enter the stock you have.", "camps.kitHave": "This camp already has every standard item.",
  "camps.adjustPrompt": "How many {unit} of {item}? (the button adds or removes this amount)",
  "camps.setPrompt": "Stock of {item} now ({unit}):", "camps.minPrompt": "Minimum level for {item} ({unit}):",
  "camps.delConfirm": "Remove {item} from this camp?", "camps.occSaved": "Occupancy saved.",
  "sos.title": "SOS requests", "sos.active": "Active", "sos.closed": "Closed", "sos.all": "All", "sos.log": "Log a call",
  "sos.priority": "Priority", "sos.request": "Request", "sos.needs": "Needs", "sos.contact": "Contact", "sos.nearest": "Nearest camp",
  "sos.status": "Status", "sos.none": "No SOS requests here.",
  "sos.st.open": "Open", "sos.st.acknowledged": "Acknowledged", "sos.st.dispatched": "Team dispatched",
  "sos.st.resolved": "Resolved", "sos.st.cancelled": "Cancelled / safe",
  "sos.p.critical": "Critical", "sos.p.high": "High", "sos.p.normal": "Normal",
  "sos.peopleN": "{n} people", "sos.vuln": "vulnerable", "sos.fromPublic": "sent from the public SOS page",
  "sos.fromStaff": "logged by staff", "sos.why": "Why this priority", "sos.setStatus": "Status:",
  "sos.team": "Team assigned", "sos.publicNote": "Message to the person (shown on their phone)", "sos.notes": "Internal notes",
  "sos.needTeam": "Name the team you are sending.", "sos.saved": "{ref} updated.",
  "sos.logTitle": "Log an SOS received by phone or radio", "sos.pick": "Pick on map", "sos.people": "People",
  "sos.phone": "Phone", "sos.name": "Name", "sos.message": "Details", "sos.vulnerable": "Elderly, children, disabled or pregnant people",
  "sos.logSave": "Add to queue", "sos.logged": "{ref} added to the queue.", "sos.pickHint": "Click the map to choose the location.",
  "sos.new": "{n} new SOS request(s)!", "sos.badgeTitle": "SOS: {open} open, {active} active",
  "sos.linkCopied": "Public SOS link copied: {url}",
  "em.title": "Emergency alerts", "em.new": "Send a new alert", "em.titleField": "Title", "em.message": "What should people do?",
  "em.area": "Area", "em.everywhere": "Everywhere", "em.aroundPlace": "Around the selected place", "em.aroundPoint": "Around a point on the map",
  "em.radius": "Radius (km)", "em.expires": "Active for", "em.send": "Also send by:", "em.broadcast": "Broadcast alert",
  "em.hint": "Shown at once on the dashboard and the public SOS page.", "em.recent": "Recent alerts",
  "em.level.advisory": "Advisory", "em.level.warning": "Warning", "em.level.evacuate": "Evacuate now", "em.level.all_clear": "All clear",
  "em.allText": "Applies everywhere.", "em.areaText": "Within {km} km of {place}", "em.until": "until {time}",
  "em.preview": "Preview", "em.confirm": "Broadcast “{title}” now?", "em.sent": "Emergency alert broadcast.",
  "em.end": "End", "em.endConfirm": "End the alert “{title}”?", "em.allClearConfirm": "Also send an “All clear” message?",
  "em.ended": "Alert ended.", "em.active": "Active", "em.over": "Ended", "em.delivered": "sent to {n} channel(s)",
  "em.none": "No emergency alerts yet.",
  "locate.title": "Nearest relief camps", "locate.finding": "Finding your location…",
  "locate.fromGps": "From your location (±{m} m)", "locate.fromMap": "From the centre of the map",
  "locate.denied": "Location access blocked: using the centre of the map.", "locate.none": "No open camps within 150 km.",
  "locate.you": "You",
});
Object.assign(I18N.hi, {
  "shelters.title": "निकटतम राहत शिविर", "map.locateCamp": "शिविर खोजें",
  "menu.camps": "राहत शिविर और सामान", "menu.publicSos": "सार्वजनिक SOS पेज",
  "camp.open": "खुला", "camp.nearly_full": "लगभग भरा", "camp.full": "भरा", "camp.closed": "बंद",
  "stock.ok": "ठीक", "stock.low": "कम", "stock.out": "ख़त्म",
  "cat.water": "पानी", "cat.food": "भोजन", "cat.medical": "चिकित्सा", "cat.shelter": "आश्रय व बिस्तर",
  "cat.hygiene": "स्वच्छता", "cat.rescue": "बचाव उपकरण", "cat.other": "अन्य",
  "fac.medical": "चिकित्सा सहायता", "fac.food": "पका भोजन", "fac.water": "पीने का पानी", "fac.power": "बिजली / फ़ोन चार्जिंग",
  "fac.toilets": "शौचालय", "fac.women_children": "महिला व बच्चों का स्थान", "fac.accessible": "व्हीलचेयर सुलभ", "fac.pets": "पालतू अनुमत",
  "need.rescue": "बचाव", "need.medical": "चिकित्सा", "need.evacuation": "निकासी", "need.food": "भोजन",
  "need.water": "पानी", "need.shelter": "आश्रय", "need.other": "अन्य",
  "camps.title": "राहत शिविर और सामान", "camps.camps": "शिविर", "camps.camp": "शिविर", "camps.occupancy": "भराव",
  "camps.facilities": "सुविधाएँ", "camps.short": "कमी", "camps.shortOf": "कमी", "camps.totals": "सभी शिविरों का सामान",
  "camps.item": "सामान", "camps.total": "कुल", "camps.in": "शिविर", "camps.lowAt": "कहाँ कम", "camps.supplies": "सामान",
  "camps.open": "खुले शिविर", "camps.sheltered": "आश्रित लोग", "camps.ofCapacity": "{cap} जगहों का {pct}%",
  "camps.freePlaces": "खाली जगह", "camps.shortCamps": "सामान की कमी वाले शिविर", "camps.free": "{n} खाली",
  "camps.people": "लोग", "camps.peopleNow": "अभी शिविर में लोग", "camps.updatedAgo": "{ago} अपडेट",
  "camps.noStock": "अभी कोई सामान दर्ज नहीं।", "camps.stock": "स्टॉक", "camps.min": "न्यूनतम", "camps.updated": "अपडेट",
  "camps.set": "सेट करें", "camps.add": "सामान जोड़ें", "camps.addBtn": "जोड़ें", "camps.category": "श्रेणी", "camps.unit": "इकाई",
  "camps.notes": "टिप्पणी", "camps.kit": "मानक राहत किट जोड़ें",
  "camps.kitHint": "शिविर की क्षमता के अनुसार न्यूनतम स्तर के साथ सामान्य सामान जोड़ता है।",
  "camps.kitConfirm": "{n} मानक सामान जोड़ें (स्टॉक 0, न्यूनतम स्तर सहित)? फिर अपना असली स्टॉक भरें।",
  "camps.kitAdded": "{n} सामान जोड़े गए। अपना स्टॉक भरें।", "camps.kitHave": "इस शिविर में सभी मानक सामान पहले से हैं।",
  "camps.adjustPrompt": "{item} कितना ({unit})? (बटन इतना जोड़ता या घटाता है)",
  "camps.setPrompt": "{item} का अभी का स्टॉक ({unit}):", "camps.minPrompt": "{item} का न्यूनतम स्तर ({unit}):",
  "camps.delConfirm": "इस शिविर से {item} हटाएँ?", "camps.occSaved": "भराव सहेजा गया।",
  "sos.title": "SOS अनुरोध", "sos.active": "सक्रिय", "sos.closed": "बंद", "sos.all": "सभी", "sos.log": "कॉल दर्ज करें",
  "sos.priority": "प्राथमिकता", "sos.request": "अनुरोध", "sos.needs": "ज़रूरतें", "sos.contact": "संपर्क", "sos.nearest": "निकटतम शिविर",
  "sos.status": "स्थिति", "sos.none": "यहाँ कोई SOS अनुरोध नहीं।",
  "sos.st.open": "खुला", "sos.st.acknowledged": "देखा गया", "sos.st.dispatched": "दल भेजा गया",
  "sos.st.resolved": "हल हुआ", "sos.st.cancelled": "रद्द / सुरक्षित",
  "sos.p.critical": "अति गंभीर", "sos.p.high": "उच्च", "sos.p.normal": "सामान्य",
  "sos.peopleN": "{n} लोग", "sos.vuln": "संवेदनशील", "sos.fromPublic": "सार्वजनिक SOS पेज से भेजा गया",
  "sos.fromStaff": "कर्मचारी द्वारा दर्ज", "sos.why": "यह प्राथमिकता क्यों", "sos.setStatus": "स्थिति:",
  "sos.team": "नियुक्त दल", "sos.publicNote": "व्यक्ति के लिए संदेश (उनके फ़ोन पर दिखेगा)", "sos.notes": "आंतरिक टिप्पणी",
  "sos.needTeam": "भेजे जा रहे दल का नाम लिखें।", "sos.saved": "{ref} अपडेट हुआ।",
  "sos.logTitle": "फ़ोन या रेडियो से मिला SOS दर्ज करें", "sos.pick": "नक्शे पर चुनें", "sos.people": "लोग",
  "sos.phone": "फ़ोन", "sos.name": "नाम", "sos.message": "विवरण", "sos.vulnerable": "बुज़ुर्ग, बच्चे, दिव्यांग या गर्भवती लोग",
  "sos.logSave": "कतार में जोड़ें", "sos.logged": "{ref} कतार में जोड़ा गया।", "sos.pickHint": "जगह चुनने के लिए नक्शे पर क्लिक करें।",
  "sos.new": "{n} नए SOS अनुरोध!", "sos.badgeTitle": "SOS: {open} खुले, {active} सक्रिय",
  "sos.linkCopied": "सार्वजनिक SOS लिंक कॉपी हुआ: {url}",
  "em.title": "आपातकालीन चेतावनियाँ", "em.new": "नई चेतावनी भेजें", "em.titleField": "शीर्षक", "em.message": "लोगों को क्या करना चाहिए?",
  "em.area": "क्षेत्र", "em.everywhere": "हर जगह", "em.aroundPlace": "चुनी गई जगह के आसपास", "em.aroundPoint": "नक्शे के बिंदु के आसपास",
  "em.radius": "दायरा (किमी)", "em.expires": "कितनी देर सक्रिय", "em.send": "इनसे भी भेजें:", "em.broadcast": "चेतावनी प्रसारित करें",
  "em.hint": "डैशबोर्ड और सार्वजनिक SOS पेज पर तुरंत दिखती है।", "em.recent": "हाल की चेतावनियाँ",
  "em.level.advisory": "सलाह", "em.level.warning": "चेतावनी", "em.level.evacuate": "तुरंत निकलें", "em.level.all_clear": "सब सुरक्षित",
  "em.allText": "हर जगह लागू।", "em.areaText": "{place} से {km} किमी के भीतर", "em.until": "{time} तक",
  "em.preview": "पूर्वावलोकन", "em.confirm": "“{title}” अभी प्रसारित करें?", "em.sent": "आपातकालीन चेतावनी प्रसारित हुई।",
  "em.end": "समाप्त", "em.endConfirm": "चेतावनी “{title}” समाप्त करें?", "em.allClearConfirm": "“सब सुरक्षित” संदेश भी भेजें?",
  "em.ended": "चेतावनी समाप्त।", "em.active": "सक्रिय", "em.over": "समाप्त", "em.delivered": "{n} चैनल पर भेजी गई",
  "em.none": "अभी कोई आपातकालीन चेतावनी नहीं।",
  "locate.title": "निकटतम राहत शिविर", "locate.finding": "आपकी जगह खोजी जा रही है…",
  "locate.fromGps": "आपकी जगह से (±{m} मी)", "locate.fromMap": "नक्शे के केंद्र से",
  "locate.denied": "जगह की अनुमति नहीं: नक्शे का केंद्र इस्तेमाल हो रहा है।", "locate.none": "150 किमी के भीतर कोई खुला शिविर नहीं।",
  "locate.you": "आप",
});
Object.assign(I18N.ta, {
  "shelters.title": "அருகிலுள்ள நிவாரண முகாம்கள்", "map.locateCamp": "முகாம் தேடு",
  "menu.camps": "நிவாரண முகாம்கள் & பொருட்கள்", "menu.publicSos": "பொது SOS பக்கம்",
  "camp.open": "திறந்துள்ளது", "camp.nearly_full": "கிட்டத்தட்ட நிரம்பியது", "camp.full": "நிரம்பியது", "camp.closed": "மூடப்பட்டது",
  "stock.ok": "சரி", "stock.low": "குறைவு", "stock.out": "இல்லை",
  "cat.water": "தண்ணீர்", "cat.food": "உணவு", "cat.medical": "மருத்துவம்", "cat.shelter": "தங்குமிடம் & படுக்கை",
  "cat.hygiene": "சுகாதாரம்", "cat.rescue": "மீட்புக் கருவிகள்", "cat.other": "பிற",
  "fac.medical": "மருத்துவ உதவி", "fac.food": "சமைத்த உணவு", "fac.water": "குடிநீர்", "fac.power": "மின்சாரம் / சார்ஜ்",
  "fac.toilets": "கழிப்பறை", "fac.women_children": "பெண்கள் & குழந்தைகள் இடம்", "fac.accessible": "சக்கர நாற்காலி வசதி", "fac.pets": "செல்லப்பிராணிகள் அனுமதி",
  "need.rescue": "மீட்பு", "need.medical": "மருத்துவம்", "need.evacuation": "வெளியேற்றம்", "need.food": "உணவு",
  "need.water": "தண்ணீர்", "need.shelter": "தங்குமிடம்", "need.other": "பிற",
  "camps.title": "நிவாரண முகாம்கள் & பொருட்கள்", "camps.camps": "முகாம்கள்", "camps.camp": "முகாம்", "camps.occupancy": "நிரம்பல்",
  "camps.facilities": "வசதிகள்", "camps.short": "பற்றாக்குறை", "camps.shortOf": "பற்றாக்குறை", "camps.totals": "அனைத்து முகாம்களின் பொருட்கள்",
  "camps.item": "பொருள்", "camps.total": "மொத்தம்", "camps.in": "முகாம்கள்", "camps.lowAt": "குறைவான இடம்", "camps.supplies": "பொருட்கள்",
  "camps.open": "திறந்த முகாம்கள்", "camps.sheltered": "தங்கியுள்ளோர்", "camps.ofCapacity": "{cap} இடங்களில் {pct}%",
  "camps.freePlaces": "காலி இடங்கள்", "camps.shortCamps": "பற்றாக்குறை உள்ள முகாம்கள்", "camps.free": "{n} காலி",
  "camps.people": "பேர்", "camps.peopleNow": "இப்போது முகாமில் உள்ளோர்", "camps.updatedAgo": "{ago} புதுப்பிப்பு",
  "camps.noStock": "இன்னும் பொருட்கள் பதிவு இல்லை.", "camps.stock": "இருப்பு", "camps.min": "குறைந்தபட்சம்", "camps.updated": "புதுப்பிப்பு",
  "camps.set": "அமை", "camps.add": "பொருட்கள் சேர்", "camps.addBtn": "சேர்", "camps.category": "வகை", "camps.unit": "அலகு",
  "camps.notes": "குறிப்பு", "camps.kit": "நிலையான நிவாரணக் கிட் சேர்",
  "camps.kitHint": "முகாம் கொள்ளளவுக்கு ஏற்ற குறைந்தபட்ச அளவுடன் வழக்கமான பொருட்களைச் சேர்க்கும்.",
  "camps.kitConfirm": "{n} நிலையான பொருட்களைச் சேர்க்கவா (இருப்பு 0, குறைந்தபட்ச அளவுடன்)? பின்னர் உண்மை இருப்பை உள்ளிடவும்.",
  "camps.kitAdded": "{n} பொருட்கள் சேர்க்கப்பட்டன. இருப்பை உள்ளிடவும்.", "camps.kitHave": "இந்த முகாமில் எல்லா நிலையான பொருட்களும் உள்ளன.",
  "camps.adjustPrompt": "{item} எவ்வளவு ({unit})? (பொத்தான் இந்த அளவைச் சேர்க்கும் அல்லது குறைக்கும்)",
  "camps.setPrompt": "{item} இப்போதைய இருப்பு ({unit}):", "camps.minPrompt": "{item} குறைந்தபட்ச அளவு ({unit}):",
  "camps.delConfirm": "இந்த முகாமிலிருந்து {item}-ஐ நீக்கவா?", "camps.occSaved": "நிரம்பல் சேமிக்கப்பட்டது.",
  "sos.title": "SOS கோரிக்கைகள்", "sos.active": "செயலில்", "sos.closed": "மூடியவை", "sos.all": "அனைத்தும்", "sos.log": "அழைப்பைப் பதிவு செய்",
  "sos.priority": "முன்னுரிமை", "sos.request": "கோரிக்கை", "sos.needs": "தேவைகள்", "sos.contact": "தொடர்பு", "sos.nearest": "அருகிலுள்ள முகாம்",
  "sos.status": "நிலை", "sos.none": "இங்கு SOS கோரிக்கைகள் இல்லை.",
  "sos.st.open": "திறந்தது", "sos.st.acknowledged": "பார்க்கப்பட்டது", "sos.st.dispatched": "குழு அனுப்பப்பட்டது",
  "sos.st.resolved": "தீர்க்கப்பட்டது", "sos.st.cancelled": "ரத்து / பாதுகாப்பு",
  "sos.p.critical": "மிக அவசரம்", "sos.p.high": "அதிகம்", "sos.p.normal": "சாதாரணம்",
  "sos.peopleN": "{n} பேர்", "sos.vuln": "பாதிக்கப்படக்கூடியோர்", "sos.fromPublic": "பொது SOS பக்கத்திலிருந்து அனுப்பப்பட்டது",
  "sos.fromStaff": "பணியாளர் பதிவு செய்தது", "sos.why": "இந்த முன்னுரிமை ஏன்", "sos.setStatus": "நிலை:",
  "sos.team": "ஒதுக்கப்பட்ட குழு", "sos.publicNote": "நபருக்கான செய்தி (அவர் தொலைபேசியில் தெரியும்)", "sos.notes": "உள் குறிப்புகள்",
  "sos.needTeam": "அனுப்பும் குழுவின் பெயரை எழுதவும்.", "sos.saved": "{ref} புதுப்பிக்கப்பட்டது.",
  "sos.logTitle": "தொலைபேசி அல்லது ரேடியோவில் வந்த SOS-ஐப் பதிவு செய்", "sos.pick": "வரைபடத்தில் தேர்வு செய்", "sos.people": "பேர்",
  "sos.phone": "தொலைபேசி", "sos.name": "பெயர்", "sos.message": "விவரம்", "sos.vulnerable": "முதியோர், குழந்தைகள், மாற்றுத்திறனாளிகள் அல்லது கர்ப்பிணிகள்",
  "sos.logSave": "வரிசையில் சேர்", "sos.logged": "{ref} வரிசையில் சேர்க்கப்பட்டது.", "sos.pickHint": "இடத்தைத் தேர்வு செய்ய வரைபடத்தில் கிளிக் செய்யவும்.",
  "sos.new": "{n} புதிய SOS கோரிக்கை(கள்)!", "sos.badgeTitle": "SOS: {open} திறந்தவை, {active} செயலில்",
  "sos.linkCopied": "பொது SOS இணைப்பு நகலெடுக்கப்பட்டது: {url}",
  "em.title": "அவசர எச்சரிக்கைகள்", "em.new": "புதிய எச்சரிக்கை அனுப்பு", "em.titleField": "தலைப்பு", "em.message": "மக்கள் என்ன செய்ய வேண்டும்?",
  "em.area": "பகுதி", "em.everywhere": "எல்லா இடங்களிலும்", "em.aroundPlace": "தேர்ந்தெடுத்த இடத்தைச் சுற்றி", "em.aroundPoint": "வரைபடப் புள்ளியைச் சுற்றி",
  "em.radius": "ஆரம் (கிமீ)", "em.expires": "செயலில் இருக்கும் நேரம்", "em.send": "இவற்றிலும் அனுப்பு:", "em.broadcast": "எச்சரிக்கையை ஒளிபரப்பு",
  "em.hint": "டாஷ்போர்டிலும் பொது SOS பக்கத்திலும் உடனே தெரியும்.", "em.recent": "சமீபத்திய எச்சரிக்கைகள்",
  "em.level.advisory": "அறிவுரை", "em.level.warning": "எச்சரிக்கை", "em.level.evacuate": "உடனே வெளியேறு", "em.level.all_clear": "அபாயம் நீங்கியது",
  "em.allText": "எல்லா இடங்களுக்கும் பொருந்தும்.", "em.areaText": "{place}-இலிருந்து {km} கிமீ-க்குள்", "em.until": "{time} வரை",
  "em.preview": "முன்னோட்டம்", "em.confirm": "“{title}” இப்போது ஒளிபரப்பவா?", "em.sent": "அவசர எச்சரிக்கை ஒளிபரப்பப்பட்டது.",
  "em.end": "முடி", "em.endConfirm": "“{title}” எச்சரிக்கையை முடிக்கவா?", "em.allClearConfirm": "“அபாயம் நீங்கியது” செய்தியும் அனுப்பவா?",
  "em.ended": "எச்சரிக்கை முடிந்தது.", "em.active": "செயலில்", "em.over": "முடிந்தது", "em.delivered": "{n} வழிகளில் அனுப்பப்பட்டது",
  "em.none": "இன்னும் அவசர எச்சரிக்கைகள் இல்லை.",
  "locate.title": "அருகிலுள்ள நிவாரண முகாம்கள்", "locate.finding": "உங்கள் இருப்பிடத்தைத் தேடுகிறது…",
  "locate.fromGps": "உங்கள் இருப்பிடத்திலிருந்து (±{m} மீ)", "locate.fromMap": "வரைபட மையத்திலிருந்து",
  "locate.denied": "இருப்பிட அனுமதி இல்லை: வரைபட மையம் பயன்படுத்தப்படுகிறது.", "locate.none": "150 கிமீ-க்குள் திறந்த முகாம்கள் இல்லை.",
  "locate.you": "நீங்கள்",
});
'''


# ============================================================================
# DASHBOARD STATIC FILE: app.js
# ============================================================================

APP_JS = r'''/* =====================================================================
   FloodGuard AI – dashboard
   Plain JavaScript, no build step. Uses Leaflet (map) and Chart.js.
   Loaded after i18n.js (t(), FG hooks); admin.js, zones.js and ml.js add to it.
   ===================================================================== */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];

const LEVELS = {
  low: { label: "Low", color: "#0aac23" },
  moderate: { label: "Moderate", color: "#fbb315" },
  high: { label: "High", color: "#f18a59" },
  severe: { label: "Severe", color: "#dc3c3d" },
};

const SUGGESTIONS = [
  { name: "Chennai", admin1: "Tamil Nadu", country: "India", lat: 13.0827, lon: 80.2707 },
  { name: "Mumbai", admin1: "Maharashtra", country: "India", lat: 19.076, lon: 72.8777 },
  { name: "Kochi", admin1: "Kerala", country: "India", lat: 9.9399, lon: 76.2602 },
  { name: "Guwahati", admin1: "Assam", country: "India", lat: 26.1445, lon: 91.7362 },
  { name: "Patna", admin1: "Bihar", country: "India", lat: 25.5941, lon: 85.1376 },
  { name: "Kolkata", admin1: "West Bengal", country: "India", lat: 22.5726, lon: 88.3639 },
  { name: "Dhaka", admin1: "Dhaka Division", country: "Bangladesh", lat: 23.8103, lon: 90.4125 },
  { name: "Jakarta", admin1: "DKI Jakarta", country: "Indonesia", lat: -6.2088, lon: 106.8456 },
];

const state = {
  locations: [],
  selectedId: Number(localStorage.getItem("fg-selected")) || null,
  analysis: null,
  payload: null,              // full analysis response (shelters, ML forecast)
  analysisFor: null,          // last_checked value the shown analysis belongs to
  loading: false,
  sort: localStorage.getItem("fg-sort") || "risk",
  rainView: "daily",
  historyDays: 30,
  history: [],
  charts: {},
  map: null,
  tiles: null,
  markers: new Map(),
  riverMarker: null,
  lastAlertId: null,
  status: null,
  simTimer: null,
  simSeq: 0,
};

/* ------------------------------------------------------------------ utils */
async function api(path, options = {}) {
  const opts = { ...options, headers: { "X-Requested-With": "FloodGuard", ...(options.headers || {}) } };
  if (opts.body && typeof opts.body !== "string" && !(opts.body instanceof FormData)) {
    opts.body = JSON.stringify(opts.body);
    opts.headers["Content-Type"] = "application/json";
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new Error(t("error.offline"));
  }
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && data.login) {
    location.href = "/login";   // session expired or signed out elsewhere
    throw new Error(data.error);
  }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function fmt(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return Number(value).toLocaleString(locale(), { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function relTime(iso) {
  if (!iso) return t("time.never");
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 45) return t("time.now");
  if (seconds < 3600) return t("time.min", { n: Math.round(seconds / 60) });
  if (seconds < 86400) return t("time.hours", { n: Math.round(seconds / 3600) });
  return new Date(iso).toLocaleDateString(locale(), { day: "numeric", month: "short" });
}

function parseDay(dateStr) {
  const [y, m, d] = dateStr.split("-").map(Number);
  return new Date(y, m - 1, d);
}
const dayShort = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "short" });
const dayLabel = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "short", day: "numeric" });
const dateLong = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "long", day: "numeric", month: "long" });

const chip = (level, text) => `<span class="chip ${esc(level)}">${esc(text || levelLabel(level))}</span>`;
const placeName = (loc) => [loc.admin1, loc.country].filter(Boolean).join(", ");

function toast(message, type = "info", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 300); }, ms);
}

const progress = (() => {
  const bar = document.createElement("div");
  bar.className = "loading-bar";
  let active = 0;
  return {
    start() {
      if (!bar.isConnected) document.body.append(bar);
      active += 1;
      bar.style.opacity = "1";
      bar.style.width = "35%";
      setTimeout(() => { if (active) bar.style.width = "75%"; }, 400);
    },
    done() {
      active = Math.max(0, active - 1);
      if (active) return;
      bar.style.width = "100%";
      setTimeout(() => { bar.style.opacity = "0"; bar.style.width = "0"; }, 300);
    },
  };
})();

/* ---------------------------------------------------------- weather icons */
const CLOUD = '<path d="M7 18h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 11 3.5 3.5 0 0 0 7 18z"/>';
const ICONS = {
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  partly: '<path d="M8 3v1.5M3.6 4.6l1 1M2 9h1.5M12.4 4.6l-1 1"/><path d="M5.3 11.3A3.5 3.5 0 1 1 11 7.6"/>' +
          '<path d="M9 20h8a3.5 3.5 0 0 0 .5-6.96A5 5 0 0 0 8 14a3 3 0 0 0 1 6z"/>',
  cloud: CLOUD,
  fog: '<path d="M4 9h16M3 13h18M5 17h14"/>',
  drizzle: '<path d="M7 15h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 8 3.5 3.5 0 0 0 7 15z"/><path d="M9 18v1M13 18v1M17 18v1"/>',
  rain: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M8 17l-1 3M12 17l-1 3M16 17l-1 3"/>',
  storm: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M12.5 14l-2 4h3l-2 4"/>',
  snow: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M8 18h.01M12 20h.01M16 18h.01M10 22h.01M14 22h.01"/>',
};
function weatherIcon(code) {
  let key = "cloud", text = "Cloudy";
  if (code === 0) [key, text] = ["sun", "Clear"];
  else if (code <= 2) [key, text] = ["partly", "Partly cloudy"];
  else if (code === 3) [key, text] = ["cloud", "Overcast"];
  else if (code === 45 || code === 48) [key, text] = ["fog", "Fog"];
  else if (code >= 51 && code <= 57) [key, text] = ["drizzle", "Drizzle"];
  else if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) [key, text] = ["rain", code >= 65 || code === 82 ? "Heavy rain" : "Rain"];
  else if ((code >= 71 && code <= 77) || code === 85 || code === 86) [key, text] = ["snow", "Snow"];
  else if (code >= 95) [key, text] = ["storm", "Thunderstorm"];
  return { text, svg: `<svg class="d-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" role="img" aria-label="${text}">${ICONS[key]}</svg>` };
}

/* ------------------------------------------------------------------ theme */
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("fg-theme", theme);
  applyMapTiles();
  if (state.analysis) renderCharts(state.analysis);
  renderHistory();
}

/* ----------------------------------------------------------------- status */
async function loadStatus() {
  let status;
  try {
    status = await api("/api/status");
  } catch (err) {
    setMonitor("err", t("monitor.offline"));
    return;
  }
  state.status = status;
  state.locations = status.locations;
  FG.emit("status", status);

  const m = status.monitor;
  if (m.running) setMonitor("busy", t("monitor.checking"));
  else if (m.error) setMonitor("err", t("monitor.failed"));
  else setMonitor("ok", m.last_cycle ? t("monitor.liveAgo", { ago: relTime(m.last_cycle) }) : t("monitor.live"));
  $("#monitor-pill").title = m.error || `Re-checks every ${m.refresh_minutes} min` +
    (m.next_cycle ? ` · next ${new Date(m.next_cycle).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` : "");

  const badge = $("#alert-badge");
  badge.hidden = !status.unacknowledged_alerts;
  badge.textContent = status.unacknowledged_alerts > 99 ? "99+" : status.unacknowledged_alerts;

  renderTelegram(status.telegram);
  renderWatchlist();
  updateMapMarkers();

  if (!state.locations.length) {
    showEmpty();
    return;
  }
  const selected = state.locations.find((l) => l.id === state.selectedId);
  if (!selected) {
    selectLocation(sortedLocations()[0].id);
  } else if ($("#dashboard").hidden) {
    selectLocation(selected.id);     // page just loaded with a remembered place
  } else if (state.analysis && selected.last_checked && selected.last_checked !== state.analysisFor && !state.loading) {
    loadAnalysis({ quiet: true });   // the background monitor has newer data
  }
}

function setMonitor(kind, text) {
  $("#monitor-pill").className = `pill ${kind}`;
  $("#monitor-text").textContent = text;
}

function renderTelegram(tg) {
  const logo = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.9 4.3 18.7 19.4c-.2 1-.9 1.3-1.7.8l-4.8-3.5-2.3 2.2c-.3.3-.5.5-1 .5l.3-4.9 8.9-8c.4-.3-.1-.5-.6-.2L6.5 13.2l-4.7-1.5c-1-.3-1-1 .2-1.5l18.4-7.1c.9-.3 1.6.2 1.5 1.2z"/></svg>';
  let body;
  if (tg.connected) {
    body = `<div class="t-head">${logo}${t("tg.on")}</div>
      <p><a href="${esc(tg.link)}" target="_blank" rel="noopener">@${esc(tg.username)}</a> ·
      ${t("tg.subscribers", { n: tg.subscribers })} ${t("tg.howto")}</p>`;
  } else if (tg.enabled) {
    body = `<div class="t-head">${logo}${t("tg.notConnected")}</div><p>${esc(tg.error || t("tg.connecting"))}</p>`;
  } else {
    body = `<div class="t-head">${logo}${t("tg.off")}</div>
      <p>${t("tg.offHint")} ${FG.can("admin") ? `<a href="#" data-open-settings>${t("tg.setup")}</a>` : ""}</p>`;
  }
  if ("Notification" in window && Notification.permission === "default") {
    body += `<p style="margin-top:6px"><a href="#" data-enable-notify>${t("notify.enable")}</a></p>`;
  }
  $("#telegram-card").innerHTML = body;
}

/* -------------------------------------------------------------- watchlist */
function sortedLocations() {
  const list = [...state.locations];
  if (state.sort === "risk") list.sort((a, b) => (b.last_score ?? -1) - (a.last_score ?? -1) || a.name.localeCompare(b.name));
  else list.sort((a, b) => a.name.localeCompare(b.name));
  return list;
}

function renderWatchlist() {
  const el = $("#watchlist");
  if (!state.locations.length) {
    el.innerHTML = `<div class="watch-empty">${t("watchlist.empty")}</div>`;
    return;
  }
  el.innerHTML = sortedLocations().map((loc) => `
    <button class="watch-item ${loc.id === state.selectedId ? "active" : ""}" data-id="${loc.id}">
      <span class="w-name">${esc(loc.name)}</span>
      <span class="w-score">
        <span class="w-num">${loc.last_score ?? "–"}</span>
        ${loc.last_level ? chip(loc.last_level) : `<span class="chip">${t("pending")}</span>`}
      </span>
      <span class="w-sub">${esc(placeName(loc) || `${loc.lat.toFixed(2)}, ${loc.lon.toFixed(2)}`)}</span>
    </button>`).join("");
}

async function addLocation(place) {
  progress.start();
  try {
    const res = await api("/api/locations", { method: "POST", body: place });
    toast(res.created ? t("toast.watching", { name: place.name }) : t("toast.already", { name: place.name }), "success");
    await loadStatus();
    selectLocation(res.location.id);
  } catch (err) {
    toast(err.message, "error");
  } finally {
    progress.done();
  }
}

async function removeLocation() {
  const loc = state.locations.find((l) => l.id === state.selectedId);
  if (!loc || !confirm(t("confirm.remove", { name: loc.name }))) return;
  try {
    await api(`/api/locations/${loc.id}`, { method: "DELETE" });
    toast(t("toast.removed", { name: loc.name }));
    state.selectedId = null;
    state.analysis = null;
    await loadStatus();
    loadAlerts();
  } catch (err) {
    toast(err.message, "error");
  }
}

function showEmpty() {
  $("#dashboard").hidden = true;
  $("#empty-state").hidden = false;
  $("#suggestions").innerHTML = SUGGESTIONS.map((s, i) =>
    `<button class="btn" data-suggest="${i}">${esc(s.name)}<span class="muted small">${esc(s.country)}</span></button>`).join("");
}

function selectLocation(id) {
  if (state.selectedId !== id) {
    state.analysis = null;
    state.payload = null;
    state.history = [];
  }
  state.selectedId = id;
  localStorage.setItem("fg-selected", id);
  $("#empty-state").hidden = true;
  $("#dashboard").hidden = false;
  renderWatchlist();
  resetSimulator();
  initMap();
  loadAnalysis();
  loadHistory();
  $("#main").scrollTo({ top: 0 });
  $("#alerts-panel").classList.remove("open");
  FG.emit("select", id);
}

/* --------------------------------------------------------------- analysis */
async function loadAnalysis({ refresh = false, quiet = false } = {}) {
  const id = state.selectedId;
  if (!id) return;
  const loc = state.locations.find((l) => l.id === id);
  if (loc && !state.analysis) renderPlaceholder(loc);
  state.loading = true;
  if (!quiet) progress.start();
  try {
    const res = await api(`/api/locations/${id}/analysis?lang=${FG.lang}${refresh ? "&refresh=1" : ""}`);
    if (id !== state.selectedId) return;   // user switched place meanwhile
    state.analysis = res.analysis;
    state.payload = res;
    state.analysisFor = res.location.last_checked;
    const i = state.locations.findIndex((l) => l.id === id);
    if (i >= 0) state.locations[i] = res.location;
    renderWatchlist();
    updateMapMarkers();
    renderAnalysis(res.location, res.analysis);
    FG.emit("analysis", res);
    loadBriefing();
    if (refresh) { toast(t("toast.updated", { name: res.location.name }), "success", 2500); loadAlerts(); loadHistory(); }
  } catch (err) {
    if (!quiet) toast(err.message, "error", 6000);
    if (!state.analysis) $("#headline").textContent = err.message;
  } finally {
    state.loading = false;
    if (!quiet) progress.done();
  }
}

function renderPlaceholder(loc) {
  $("#loc-name").textContent = loc.name;
  $("#loc-meta").textContent = placeName(loc);
  $("#gauge-score").textContent = "…";
  $("#gauge-value").setAttribute("stroke-dasharray", "0 100");
  $("#risk-chip").className = "chip big";
  $("#risk-chip").textContent = t("analysing");
  $("#confidence").textContent = "–";
  $("#headline").textContent = t("fetching");
  $("#zone-note").hidden = true;
  $("#updated").textContent = "";
  $("#factors").innerHTML = Array.from({ length: 6 }, () => '<li><span class="skeleton"></span></li>').join("");
  $("#kpis").innerHTML = "";
  $("#timeline").innerHTML = "";
  $("#actions").innerHTML = "";
  $("#briefing").innerHTML = '<span class="skeleton"></span><span class="skeleton"></span><span class="skeleton" style="width:60%"></span>';
  $("#briefing-source").textContent = "";
}

function renderAnalysis(loc, a) {
  $("#loc-name").textContent = loc.name;
  const coords = `${Math.abs(loc.lat).toFixed(3)}°${loc.lat >= 0 ? "N" : "S"} ${Math.abs(loc.lon).toFixed(3)}°${loc.lon >= 0 ? "E" : "W"}`;
  const elev = a.metrics.elevation != null ? ` · ${t("elevation", { m: fmt(a.metrics.elevation) })}` : "";
  $("#loc-meta").textContent = [placeName(loc), coords].filter(Boolean).join(" · ") + elev;
  $("#report-btn").href = `/api/locations/${loc.id}/report.csv`;
  $("#pdf-btn").href = `/api/locations/${loc.id}/report.pdf`;
  $("#print-btn").href = `/print/${loc.id}`;

  // gauge
  $("#gauge-score").textContent = a.score;
  const arc = $("#gauge-value");
  arc.style.stroke = a.color;
  requestAnimationFrame(() => arc.setAttribute("stroke-dasharray", `${Math.max(a.score, 1)} 100`));
  $("#gauge-label").textContent = t("gauge.label", { score: a.score, level: levelLabel(a.level) });
  $("#gauge-cap").textContent = t("gauge.cap");
  const riskChip = $("#risk-chip");
  riskChip.className = `chip big ${a.level}`;
  riskChip.textContent = t("risk.chip", { level: levelLabel(a.level) });
  $("#confidence").textContent = t("confidence", { c: t(`conf.${a.confidence.toLowerCase()}`) });
  $("#headline").textContent = a.headline;
  const tz = a.timezone_abbr ? ` · ${t("localTime", { tz: a.timezone_abbr })}` : "";
  $("#updated").textContent = t("updated", { time: new Date(a.generated_at).toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" }) }) + tz;

  renderFactors(a.factors);
  renderKpis(a);
  renderTimeline(a.timeline);
  renderCharts(a);
  $("#actions").innerHTML = a.actions.map((t) => `<li>${esc(t)}</li>`).join("");
  focusMap(loc, a);
}

function renderFactors(factors) {
  $("#factors").innerHTML = factors.map((f) => {
    const width = f.available ? Math.round((f.sub ?? 0) * 100) : 0;
    return `<li class="factor ${f.available ? "" : "na"} ${f.key === "compound" ? "compound" : ""}" title="${esc(f.detail)}">
      <span class="f-label">${esc(f.label)} <span class="f-value">${esc(f.value_text)}</span></span>
      <span class="f-pts">${f.available ? `+${fmt(f.contribution, 1)}` : "n/a"}</span>
      <span class="f-bar" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${width}"
            aria-label="${esc(f.label)} severity"><span style="width:${width}%"></span></span>
    </li>`;
  }).join("");
}

function renderKpis(a) {
  const m = a.metrics;
  const soilState = m.soil_moisture == null ? "" : t(m.soil_moisture >= 0.4 ? "soil.saturated" : m.soil_moisture >= 0.3 ? "soil.wet" : m.soil_moisture >= 0.2 ? "soil.moist" : "soil.dry");
  const rp = m.return_period;
  const items = [
    { label: t("kpi.rain24"), value: fmt(m.rain_24h, 1), unit: "mm", sub: m.max_prob_72h != null ? t("kpi.rain24sub", { p: m.max_prob_72h }) : "" },
    { label: t("kpi.rain72"), value: fmt(m.rain_72h, 1), unit: "mm", sub: m.max_daily_date ? t("kpi.rain72sub", { mm: fmt(m.max_daily), day: dayShort(m.max_daily_date) }) : "" },
    { label: t("kpi.past7"), value: fmt(m.rain_past_7d, 1), unit: "mm", sub: t("kpi.past7sub") },
    { label: t("kpi.soil"), value: m.soil_moisture == null ? "–" : fmt(m.soil_moisture * 100), unit: m.soil_moisture == null ? "" : "%", sub: soilState },
    m.river_significant
      ? { label: t("kpi.river"), value: fmt(m.river_peak, m.river_peak < 10 ? 1 : 0), unit: "m³/s", sub: m.river_peak_date ? t("kpi.riverSub", { day: dayShort(m.river_peak_date), now: fmt(m.river_current, m.river_current < 10 ? 1 : 0) }) : "" }
      : { label: t("kpi.riverNone"), value: t("kpi.none"), unit: "", sub: t("kpi.noRiver") },
    { label: t("kpi.return"), value: rp == null ? "–" : rp >= 100 ? "100+" : rp < 2 ? "<2" : fmt(rp), unit: rp == null ? "" : t("unit.yr"), sub: rp == null ? t("kpi.returnNone") : t("kpi.returnSub") },
  ];
  $("#kpis").innerHTML = items.map((k) => `
    <div class="kpi"><div class="k-label">${esc(k.label)}</div>
      <div class="k-value">${esc(k.value)}${k.unit ? `<small>${esc(k.unit)}</small>` : ""}</div>
      <div class="k-sub" title="${esc(k.sub)}">${esc(k.sub)}</div></div>`).join("");
}

function renderTimeline(days) {
  $("#timeline").innerHTML = days.map((d, i) => {
    const icon = weatherIcon(d.code);
    return `<div class="day ${i === 0 ? "today" : ""}" style="--lvl:${d.color}"
                 title="${esc(dateLong(d.date))}: ${esc(icon.text)}, ${esc(t("risk.chip", { level: levelLabel(d.level) }))} (${d.score}/100)">
      <span class="d-name">${i === 0 ? t("today") : esc(dayShort(d.date))}</span>
      <span class="d-date">${esc(parseDay(d.date).toLocaleDateString(locale(), { day: "numeric", month: "short" }))}</span>
      ${icon.svg}
      <span class="d-rain">${fmt(d.rain, d.rain < 10 ? 1 : 0)}<small> mm</small></span>
      <span class="d-meta">${d.prob != null ? t("chance", { p: d.prob }) : "&nbsp;"}</span>
      <span class="d-meta">${d.tmax != null ? `${fmt(d.tmax)}° / ${fmt(d.tmin)}°` : ""}</span>
      ${chip(d.level, `${levelLabel(d.level)} ${d.score}`)}
    </div>`;
  }).join("");
}

/* ----------------------------------------------------------------- charts */
function chartTheme() {
  return {
    text: cssVar("--text-2"),
    grid: cssVar("--grid"),
    accent: cssVar("--accent"),
    past: cssVar("--past"),
    surface: cssVar("--surface"),
    textMain: cssVar("--text"),
    border: cssVar("--border"),
    ml: cssVar("--ml"),
  };
}

function baseOptions(t, extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 500 },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false, labels: { color: t.text, boxWidth: 12, boxHeight: 12, usePointStyle: true, pointStyle: "rectRounded" } },
      tooltip: {
        backgroundColor: t.surface, titleColor: t.textMain, bodyColor: t.textMain, borderColor: t.border,
        borderWidth: 1, padding: 10, cornerRadius: 8, displayColors: true, boxPadding: 4,
      },
    },
    scales: {
      x: { grid: { display: false }, border: { color: t.border }, ticks: { color: t.text, maxRotation: 0, autoSkipPadding: 12 } },
      y: { beginAtZero: true, grid: { color: t.grid }, border: { display: false }, ticks: { color: t.text, maxTicksLimit: 6 } },
    },
    ...extra,
  };
}

// Dashed "Today" divider between measured and forecast values.
const todayLine = {
  id: "todayLine",
  afterDatasetsDraw(chart, _args, opts) {
    if (opts.index == null || opts.index < 0) return;
    const x = chart.scales.x;
    const pos = opts.between ? (x.getPixelForValue(opts.index - 1) + x.getPixelForValue(opts.index)) / 2 : x.getPixelForValue(opts.index);
    if (!Number.isFinite(pos)) return;
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = opts.color;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pos, top); ctx.lineTo(pos, bottom); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = opts.color;
    ctx.font = "600 11px " + getComputedStyle(document.body).fontFamily;
    ctx.fillText("Forecast →", pos + 6, top + 11);
    ctx.restore();
  },
};

// Horizontal reference lines with direct labels (risk thresholds, river levels).
const refLines = {
  id: "refLines",
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts.lines?.length) return;
    const y = chart.scales.y;
    const { left, right, top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.font = "600 11px " + getComputedStyle(document.body).fontFamily;
    for (const line of opts.lines) {
      const py = y.getPixelForValue(line.value);
      if (py < top - 1 || py > bottom + 1) continue;
      ctx.strokeStyle = line.color;
      ctx.setLineDash(line.dash || [5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(right, py); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.textColor;
      ctx.textAlign = "right";
      ctx.fillText(line.label, right - 4, py - 5);
    }
    ctx.restore();
  },
};

function makeChart(key, canvasId, config) {
  if (!window.Chart) return;
  state.charts[key]?.destroy();
  state.charts[key] = new Chart($(canvasId), config);
}

function renderCharts(a) {
  renderRainChart(a);
  renderRiverChart(a);
}

function renderRainChart(a) {
  const t = chartTheme();
  if (state.rainView === "hourly") {
    const h = a.series.hourly;
    $("#rain-title").textContent = t2("rain.hourlyTitle");
    $("#rain-note").textContent = t2("rain.hourlyNote");
    makeChart("rain", "#rain-chart", {
      type: "bar",
      data: {
        labels: h.times.map((s) => {
          const d = new Date(s);
          return d.getHours() === 0 ? d.toLocaleDateString(locale(), { weekday: "short" }) : `${String(d.getHours()).padStart(2, "0")}:00`;
        }),
        datasets: [{ label: "Rain", data: h.rain, backgroundColor: t.accent, borderRadius: 3, borderSkipped: "start", barPercentage: 0.9, categoryPercentage: 0.9 }],
      },
      options: baseOptions(t, {
        plugins: {
          ...baseOptions(t).plugins,
          tooltip: {
            ...baseOptions(t).plugins.tooltip,
            callbacks: {
              title: (items) => new Date(h.times[items[0].dataIndex]).toLocaleString(locale(), { weekday: "short", hour: "2-digit", minute: "2-digit" }),
              label: (item) => ` ${fmt(item.raw, 1)} mm` + (h.prob[item.dataIndex] != null ? ` · ${t2("chance", { p: h.prob[item.dataIndex] })}` : ""),
            },
          },
        },
        scales: { ...baseOptions(t).scales, x: { ...baseOptions(t).scales.x, ticks: { color: t.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } } },
      }),
    });
    return;
  }
  const d = a.series.daily;
  $("#rain-title").textContent = t2("rain.dailyTitle");
  $("#rain-note").textContent = t2("rain.dailyNote");
  makeChart("rain", "#rain-chart", {
    type: "bar",
    data: {
      labels: d.dates.map(dayLabel),
      datasets: [{
        label: "Rain",
        data: d.rain,
        backgroundColor: d.dates.map((_, i) => (i < d.today_index ? t.past : t.accent)),
        borderRadius: 4, borderSkipped: "start", barPercentage: 0.8, categoryPercentage: 0.85,
      }],
    },
    plugins: [todayLine, refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        todayLine: { index: d.today_index, between: true, color: t.text },
        refLines: {
          textColor: t.text,
          lines: Math.max(...d.rain) >= 40 ? [{ value: 64.5, label: t2("rain.heavyLine"), color: t.text, dash: [3, 4] }] : [],
        },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          callbacks: {
            title: (items) => dateLong(d.dates[items[0].dataIndex]),
            label: (item) => ` ${fmt(item.raw, 1)} mm ${item.dataIndex < d.today_index ? t2("rain.measured") : t2("rain.forecast")}`,
            afterLabel: (item) => (item.dataIndex >= d.today_index && d.prob[item.dataIndex] != null ? ` ${t2("chance", { p: d.prob[item.dataIndex] })}` : ""),
          },
        },
      },
    }),
  });
}

// The ML forecast as an extra line, aligned to the river chart's dates.
function mlDataset(r, theme) {
  const ml = state.payload?.ml;
  if (!ml) return [];
  const byDate = Object.fromEntries(ml.dates.map((d, i) => [d, ml.q[i]]));
  // start the line at today's flow so it joins the GloFAS line
  const data = r.dates.map((d) => (d === r.today ? ml.today_q : byDate[d] ?? null));
  return [{
    label: t2("ml.series"), data, borderColor: theme.ml, backgroundColor: theme.ml,
    borderWidth: 2, borderDash: [6, 4], pointRadius: 0, pointHoverRadius: 5, tension: 0.3, spanGaps: false,
  }];
}

function renderRiverChart(a) {
  const r = a.series.river;
  const m = a.metrics;
  const canvas = $("#river-chart");
  const note = $("#river-note");
  const badge = $("#river-badge");
  if (!r || !m.river_significant) {
    state.charts.river?.destroy();
    delete state.charts.river;
    canvas.parentElement.hidden = true;
    badge.hidden = true;
    note.textContent = r ? t2("river.noneNote") : t2("river.unavailable");
    return;
  }
  canvas.parentElement.hidden = false;
  const t = chartTheme();
  const todayIdx = r.dates.indexOf(r.today);
  const bandFill = getComputedStyle(document.documentElement).getPropertyValue("--accent-soft").trim();
  const flows = r.discharge.filter((v) => v != null);
  const mlValues = state.payload?.ml?.q || [];
  const maxFlow = Math.max(...flows, ...(r.max.filter((v) => v != null)), ...mlValues);
  const lines = [];
  if (r.clim_p90) lines.push({ value: r.clim_p90, label: t2("river.p90"), color: LEVELS.high.color });
  if (r.clim_p99 && r.clim_p99 <= maxFlow * 1.6) lines.push({ value: r.clim_p99, label: t2("river.p99"), color: LEVELS.severe.color });

  makeChart("river", "#river-chart", {
    type: "line",
    data: {
      labels: r.dates.map(dayLabel),
      datasets: [
        { label: "Likely range low", data: r.p25, borderWidth: 0, pointRadius: 0, fill: false, spanGaps: false },
        { label: t2("river.band"), data: r.p75, borderWidth: 0, pointRadius: 0, backgroundColor: bandFill, fill: "-1", spanGaps: false },
        ...mlDataset(r, t),
        {
          label: t2("river.series"), data: r.discharge, borderColor: t.accent, backgroundColor: t.accent,
          borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, pointHoverBorderWidth: 2, pointHoverBorderColor: t.surface,
          tension: 0.3, spanGaps: true,
        },
      ],
    },
    plugins: [todayLine, refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        legend: {
          display: true, position: "bottom",
          labels: { ...baseOptions(t).plugins.legend.labels, filter: (item) => item.datasetIndex !== 0 },
        },
        todayLine: { index: todayIdx, between: false, color: t.text },
        refLines: { textColor: t.text, lines },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          filter: (item) => item.datasetIndex !== 0 && item.raw != null,
          callbacks: {
            title: (items) => dateLong(r.dates[items[0].dataIndex]),
            label: (item) => item.datasetIndex === 1
              ? ` ${t2("river.range")}: ${fmt(r.p25[item.dataIndex], 0)}–${fmt(item.raw, 0)} m³/s`
              : ` ${item.dataset.label}: ${fmt(item.raw, item.raw < 10 ? 1 : 0)} m³/s`,
          },
        },
      },
      scales: {
        ...baseOptions(t).scales,
        y: { ...baseOptions(t).scales.y, suggestedMax: Math.max(maxFlow, r.clim_p90 || 0) * 1.1 },
      },
    }),
  });

  if (m.return_period != null) {
    badge.hidden = false;
    badge.textContent = m.return_period >= 2 ? t2("river.badge", { n: m.return_period >= 100 ? "100+" : fmt(m.return_period) }) : t2("river.normal");
  } else badge.hidden = true;
  const pct = m.river_ratio != null ? ` ${t2("river.pct", { p: fmt(m.river_ratio * 100) })}` : "";
  const mlNote = state.payload?.ml ? ` ${t2("river.mlNote")}` : "";
  note.textContent = t2("river.note") + pct + mlNote;
}

/* ---------------------------------------------------------------- history */
async function loadHistory() {
  const id = state.selectedId;
  if (!id) return;
  try {
    const rows = await api(`/api/locations/${id}/history?days=${state.historyDays}`);
    if (id !== state.selectedId) return;
    state.history = rows;
    renderHistory();
  } catch { /* history is optional */ }
}

function renderHistory() {
  const rows = state.history;
  const note = $("#history-note");
  const box = $("#history-chart").parentElement;
  const minutes = state.status?.monitor.refresh_minutes ?? 30;
  if (!rows || rows.length < 2) {
    state.charts.history?.destroy();
    delete state.charts.history;
    box.hidden = true;
    note.textContent = t2("history.empty", { n: minutes });
    return;
  }
  box.hidden = false;
  const t = chartTheme();
  const multiDay = (Date.parse(rows.at(-1).created_at) - Date.parse(rows[0].created_at)) > 36 * 3600e3;
  makeChart("history", "#history-chart", {
    type: "line",
    data: {
      labels: rows.map((r) => new Date(r.created_at).toLocaleString(locale(), multiDay ? { day: "numeric", month: "short" } : { hour: "2-digit", minute: "2-digit" })),
      datasets: [{
        label: "Risk score", data: rows.map((r) => r.score), borderColor: t.accent, borderWidth: 2,
        pointRadius: rows.length > 60 ? 0 : 3, pointHoverRadius: 5, pointBackgroundColor: t.accent,
        pointBorderColor: t.surface, tension: 0.25, fill: false,
      }],
    },
    plugins: [refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        refLines: {
          textColor: t.text,
          lines: [
            { value: 25, label: levelLabel("moderate"), color: LEVELS.moderate.color, dash: [2, 4] },
            { value: 50, label: levelLabel("high"), color: LEVELS.high.color, dash: [2, 4] },
            { value: 75, label: levelLabel("severe"), color: LEVELS.severe.color, dash: [2, 4] },
          ],
        },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          callbacks: {
            title: (items) => new Date(rows[items[0].dataIndex].created_at).toLocaleString(),
            label: (item) => {
              const r = rows[item.dataIndex];
              return [` ${t2("history.risk", { score: r.score, level: levelLabel(r.level) })}`, ` ${t2("kpi.rain24")}: ${fmt(r.rain_24h, 1)} mm`];
            },
          },
        },
      },
      scales: {
        x: { ...baseOptions(t).scales.x, ticks: { color: t.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
        y: { ...baseOptions(t).scales.y, min: 0, max: 100, ticks: { color: t.text, stepSize: 25 } },
      },
    }),
  });
  const peak = rows.reduce((best, r) => (r.score > best.score ? r : best), rows[0]);
  note.textContent = t2("history.note", { n: rows.length, days: state.historyDays, score: peak.score,
    when: new Date(peak.created_at).toLocaleString(locale(), { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) });
}

/* --------------------------------------------------------------- briefing */
async function loadBriefing(refresh = false) {
  const id = state.selectedId;
  const el = $("#briefing");
  const btn = $("#briefing-btn");
  el.innerHTML = '<span class="skeleton"></span><span class="skeleton"></span><span class="skeleton" style="width:60%"></span>';
  $("#briefing-source").textContent = t("briefing.writing");
  btn.disabled = true;
  try {
    const res = await api(`/api/locations/${id}/briefing?lang=${FG.lang}${refresh ? "&refresh=1" : ""}`);
    if (id !== state.selectedId) return;
    el.textContent = res.text;
    $("#briefing-source").textContent = t("briefing.source", { source: res.source });
  } catch (err) {
    el.textContent = t("briefing.failed");
    $("#briefing-source").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

/* -------------------------------------------------------------- simulator */
function resetSimulator() {
  $("#sim-range").value = 0;
  $("#sim-value").textContent = "0 mm";
  $("#sim-result").textContent = t("sim.hint");
}

function onSimulate() {
  const extra = Number($("#sim-range").value);
  $("#sim-value").textContent = `${extra} mm`;
  clearTimeout(state.simTimer);
  if (!extra) { resetSimulator(); return; }
  $("#sim-result").innerHTML = '<span class="skeleton"></span><span class="skeleton" style="width:70%"></span>';
  state.simTimer = setTimeout(async () => {
    const seq = ++state.simSeq;
    try {
      const res = await api(`/api/locations/${state.selectedId}/simulate?lang=${FG.lang}`, { method: "POST", body: { extra_rain_mm: extra } });
      if (seq !== state.simSeq) return;  // a newer slider value is on its way
      const base = state.analysis?.score ?? 0;
      const delta = res.score - base;
      $("#sim-result").innerHTML = `
        <div class="sim-line"><span class="sim-num">${res.score}</span>${chip(res.level, t("risk.chip", { level: levelLabel(res.level) }))}
          <span class="sim-delta">${delta > 0 ? "▲ +" : delta < 0 ? "▼ " : "± "}${delta} pts</span></div>
        <p>${esc(res.headline)}</p>
        <p class="small">${t("sim.note", { mm: extra })}</p>`;
    } catch (err) {
      $("#sim-result").textContent = err.message;
    }
  }, 350);
}

/* ----------------------------------------------------------------- alerts */
async function loadAlerts() {
  let alerts;
  try {
    alerts = await api("/api/alerts?limit=100");
  } catch { return; }
  const el = $("#alerts");
  if (!alerts.length) {
    el.innerHTML = `<div class="alerts-empty">
      <svg viewBox="0 0 24 24"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.9 1.9 0 0 0 3.4 0"/></svg>
      <div>${t("alerts.none")}</div><div class="small">${t("alerts.noneHint")}</div></div>`;
  } else {
    el.innerHTML = alerts.map((a) => {
      const level = a.kind === "all_clear" ? "low" : a.level;
      const label = a.kind === "all_clear" ? t("alerts.allClear") : levelLabel(a.level);
      return `<div class="alert ${a.acknowledged ? "" : "unread"}" style="--lvl:${LEVELS[level]?.color}">
        <div class="a-top">${chip(level, label)}<span class="a-time" title="${esc(new Date(a.created_at).toLocaleString())}">${esc(relTime(a.created_at))}</span></div>
        <div class="a-title" data-loc="${a.location_id}">${esc(a.title)}</div>
        <p class="a-msg">${esc(a.message)}</p>
        ${a.acknowledged || !FG.can("operator") ? "" : `<button class="btn ghost small a-ack" data-ack="${a.id}">${t("alerts.markRead")}</button>`}
      </div>`;
    }).join("");
  }
  // announce new alerts that arrived since the last poll
  const newest = alerts[0]?.id ?? 0;
  if (state.lastAlertId !== null && newest > state.lastAlertId) {
    alerts.filter((a) => a.id > state.lastAlertId).reverse().forEach((a) => {
      toast(a.title, a.kind === "all_clear" ? "success" : "error", 8000);
      if ("Notification" in window && Notification.permission === "granted") {
        new Notification(`FloodGuard AI: ${a.title}`, { body: a.message });
      }
    });
  }
  state.lastAlertId = newest;
}

/* -------------------------------------------------------------------- map */
function initMap() {
  if (state.map || !window.L) return;
  state.map = L.map("map", { zoomControl: true, worldCopyJump: true }).setView([20.6, 78.9], 4);
  applyMapTiles();
  state.map.on("click", (e) => checkPoint(e.latlng));
  new ResizeObserver(() => state.map.invalidateSize()).observe($("#map"));
  updateMapMarkers();
}

function applyMapTiles() {
  if (!state.map) return;
  // OpenStreetMap tiles (free, no key). Dark mode darkens them with a CSS filter.
  if (!state.tiles) {
    state.tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, className: "map-tiles",
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(state.map);
  }
  updateMapMarkers();
}

function updateMapMarkers() {
  if (!state.map) return;
  const seen = new Set();
  const ring = cssVar("--surface") || "#fff";
  for (const loc of state.locations) {
    seen.add(loc.id);
    const color = LEVELS[loc.last_level]?.color ?? "#8a919d";
    const selected = loc.id === state.selectedId;
    const style = { radius: selected ? 11 : 8, color: ring, weight: 2, fillColor: color, fillOpacity: 1 };
    let marker = state.markers.get(loc.id);
    if (!marker) {
      marker = L.circleMarker([loc.lat, loc.lon], style).addTo(state.map);
      marker.on("click", (e) => { L.DomEvent.stopPropagation(e); selectLocation(loc.id); });
      state.markers.set(loc.id, marker);
    }
    marker.setStyle(style);
    marker.bindTooltip(`${esc(loc.name)} · ${loc.last_level ? `${levelLabel(loc.last_level)} ${loc.last_score}` : t("pending")}`,
      { className: "map-label", direction: "top", offset: [0, -8], permanent: selected });
    if (selected) marker.bringToFront();
  }
  for (const [id, marker] of state.markers) {
    if (!seen.has(id)) { marker.remove(); state.markers.delete(id); }
  }
}

function focusMap(loc, a) {
  if (!state.map) return;
  state.map.setView([loc.lat, loc.lon], 10, { animate: true });
  state.riverMarker?.remove();
  state.riverMarker = null;
  const rp = a.river_point;
  if (rp && a.metrics.river_significant && (Math.abs(rp.lat - loc.lat) > 1e-3 || Math.abs(rp.lon - loc.lon) > 1e-3)) {
    state.riverMarker = L.circleMarker([rp.lat, rp.lon], {
      radius: 6, color: cssVar("--accent"), weight: 2, fillColor: cssVar("--surface"), fillOpacity: 1, dashArray: "3 3",
    }).addTo(state.map).bindTooltip("River data point (nearest major river)", { className: "map-label", direction: "top" });
  }
  updateMapMarkers();
}

async function checkPoint(latlng) {
  const lat = Number(latlng.lat.toFixed(4));
  const lon = Number(((latlng.lng + 540) % 360 - 180).toFixed(4));
  if (FG.mapClickHandler && FG.mapClickHandler(latlng)) return;   // zone drawing / shelter placing
  const popup = L.popup().setLatLng(latlng).setContent(`<div class="popup-title">${t("map.checking")}</div><span class="skeleton"></span>`).openOn(state.map);
  try {
    const a = await api(`/api/point?lat=${lat}&lon=${lon}&lang=${FG.lang}`);
    const name = `Pin ${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}`;
    const div = document.createElement("div");
    div.innerHTML = `<div class="popup-title">${esc(name)}</div>
      <div class="popup-row"><b style="font-size:20px">${a.score}</b>${chip(a.level, t("risk.chip", { level: levelLabel(a.level) }))}</div>
      <div class="small muted" style="margin-bottom:10px">${esc(a.headline)}</div>
      ${FG.can("operator") ? `<button class="btn primary small">${t("map.addWatch")}</button>` : ""}`;
    div.querySelector("button")?.addEventListener("click", () => {
      state.map.closePopup();
      addLocation({ name, lat, lon });
    });
    popup.setContent(div);
  } catch (err) {
    popup.setContent(`<div class="popup-title">${t("map.checkFailed")}</div><div class="small muted">${esc(err.message)}</div>`);
  }
}

/* ----------------------------------------------------------------- search */
const search = { results: [], index: -1 };

const runSearch = debounce(async (query) => {
  const list = $("#search-results");
  if (query.trim().length < 2) { list.hidden = true; return; }
  try {
    search.results = await api(`/api/geocode?q=${encodeURIComponent(query)}`);
  } catch (err) {
    search.results = [];
    list.innerHTML = `<li class="r-empty">${esc(err.message)}</li>`;
    list.hidden = false;
    return;
  }
  search.index = search.results.length ? 0 : -1;
  renderSearch();
}, 250);

function renderSearch() {
  const list = $("#search-results");
  if (!search.results.length) {
    list.innerHTML = '<li class="r-empty">No places found. Try another spelling.</li>';
  } else {
    list.innerHTML = search.results.map((r, i) => `
      <li role="option" data-i="${i}" aria-selected="${i === search.index}">
        <div><div class="r-name">${esc(r.name)}</div>
        <div class="r-sub">${esc([r.admin1, r.country].filter(Boolean).join(", "))}${r.population ? ` · pop. ${fmt(r.population)}` : ""}</div></div>
        <span class="r-add">+ Watch</span>
      </li>`).join("");
  }
  list.hidden = false;
}

function pickSearch(i) {
  const r = search.results[i];
  if (!r) return;
  $("#search").value = "";
  $("#search-results").hidden = true;
  $("#search").blur();
  addLocation({ name: r.name, admin1: r.admin1, country: r.country, lat: r.lat, lon: r.lon });
}

/* ----------------------------------------------------------------- events */
function bindEvents() {
  const input = $("#search");
  input.addEventListener("input", () => runSearch(input.value));
  input.addEventListener("keydown", (e) => {
    const list = $("#search-results");
    if (list.hidden || !search.results.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const n = search.results.length;
      search.index = (search.index + (e.key === "ArrowDown" ? 1 : n - 1)) % n;
      renderSearch();
    } else if (e.key === "Enter") {
      e.preventDefault();
      pickSearch(search.index);
    }
  });
  $("#search-results").addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) { e.preventDefault(); pickSearch(Number(li.dataset.i)); }
  });
  input.addEventListener("blur", () => setTimeout(() => { $("#search-results").hidden = true; }, 120));
  input.addEventListener("focus", () => { if (input.value.trim().length >= 2 && search.results.length) renderSearch(); });

  document.addEventListener("keydown", (e) => {
    const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName);
    if (e.key === "/" && !typing) { e.preventDefault(); input.focus(); }
    if (e.key === "Escape") {
      $("#search-results").hidden = true;
      $("#alerts-panel").classList.remove("open");
    }
  });

  $("#watchlist").addEventListener("click", (e) => {
    const item = e.target.closest(".watch-item");
    if (item) selectLocation(Number(item.dataset.id));
  });
  $$(".sidebar .seg button").forEach((b) => b.addEventListener("click", () => {
    state.sort = b.dataset.sort;
    localStorage.setItem("fg-sort", state.sort);
    $$(".sidebar .seg button").forEach((x) => x.classList.toggle("on", x === b));
    renderWatchlist();
  }));
  $$(".sidebar .seg button").forEach((x) => x.classList.toggle("on", x.dataset.sort === state.sort));

  $("#suggestions").addEventListener("click", (e) => {
    const b = e.target.closest("[data-suggest]");
    if (b) addLocation(SUGGESTIONS[Number(b.dataset.suggest)]);
  });

  $("#theme-btn").addEventListener("click", () =>
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  $("#refresh-btn").addEventListener("click", async () => {
    const btn = $("#refresh-btn");
    btn.classList.add("spinning");
    try {
      await api("/api/refresh", { method: "POST" });
      toast(t("toast.rechecking"));
      setTimeout(async () => {
        await loadStatus();
        await loadAlerts();
        btn.classList.remove("spinning");
      }, 5000);
    } catch (err) {
      btn.classList.remove("spinning");
      toast(err.message, "error");
    }
  });

  $("#reload-btn").addEventListener("click", () => loadAnalysis({ refresh: true }));
  $("#remove-btn").addEventListener("click", removeLocation);
  $("#briefing-btn").addEventListener("click", () => loadBriefing(true));
  $("#sim-range").addEventListener("input", onSimulate);

  $$("[data-rain]").forEach((b) => b.addEventListener("click", () => {
    state.rainView = b.dataset.rain;
    $$("[data-rain]").forEach((x) => x.classList.toggle("on", x === b));
    if (state.analysis) renderRainChart(state.analysis);
  }));
  $$("[data-days]").forEach((b) => b.addEventListener("click", () => {
    state.historyDays = Number(b.dataset.days);
    $$("[data-days]").forEach((x) => x.classList.toggle("on", x === b));
    loadHistory();
  }));

  // alerts panel
  $("#alerts-toggle").addEventListener("click", () => $("#alerts-panel").classList.toggle("open"));
  $("#alerts").addEventListener("click", async (e) => {
    const ack = e.target.closest("[data-ack]");
    const title = e.target.closest("[data-loc]");
    if (ack) {
      await api(`/api/alerts/${ack.dataset.ack}/ack`, { method: "POST" }).catch((err) => toast(err.message, "error"));
      loadAlerts(); loadStatus();
    } else if (title && state.locations.some((l) => l.id === Number(title.dataset.loc))) {
      selectLocation(Number(title.dataset.loc));
    }
  });
  $("#ack-all").addEventListener("click", async () => {
    await api("/api/alerts/ack-all", { method: "POST" }).catch((err) => toast(err.message, "error"));
    loadAlerts(); loadStatus();
  });
  $("#telegram-card").addEventListener("click", async (e) => {
    if (e.target.closest("[data-open-settings]")) { e.preventDefault(); openSettings(); }
    if (e.target.closest("[data-enable-notify]")) {
      e.preventDefault();
      const result = await Notification.requestPermission();
      toast(result === "granted" ? t("notify.on") : t("notify.denied"), result === "granted" ? "success" : "info");
      if (state.status) renderTelegram(state.status.telegram);
    }
  });
}

/* --------------------------------------------------------------- language */
FG.on("lang", () => {
  applyI18n();
  renderWatchlist();
  updateMapMarkers();
  if (state.status) renderTelegram(state.status.telegram);
  if (state.selectedId && state.analysis) {
    loadAnalysis({ quiet: true });
    renderHistory();
  } else if (!state.locations.length) {
    showEmpty();
  }
  loadAlerts();
  resetSimulator();
});

/* ------------------------------------------------------------------- boot */
async function boot() {
  applyI18n();
  bindEvents();
  if (window.Chart) {
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.font.size = 11.5;
  } else {
    toast(t("error.charts"), "error", 8000);
  }
  if (!window.L) toast(t("error.map"), "error", 8000);
  await loadStatus();
  await loadAlerts();
  setInterval(loadStatus, 30_000);
  setInterval(loadAlerts, 30_000);
  setInterval(() => { if (state.analysis) $("#updated").title = relTime(state.analysis.generated_at); }, 60_000);
  FG.emit("boot");
}

document.addEventListener("DOMContentLoaded", boot);
'''


# ============================================================================
# DASHBOARD STATIC FILE: admin.js
# ============================================================================

ADMIN_JS = r'''/* =====================================================================
   FloodGuard AI – accounts, roles and admin tools
   User menu, role-based visibility, users, audit log, system health,
   settings (monitoring, Telegram, email, SMS, AI, backup).
   ===================================================================== */
"use strict";

const ROLE_ORDER = ["viewer", "operator", "admin"];

/* ------------------------------------------------------------- roles */
function applyRoles() {
  $$("[data-role-min]").forEach((el) => {
    el.hidden = !FG.can(el.dataset.roleMin);
  });
  if (!FG.can("operator")) $("#search").placeholder = t("search.viewerPlaceholder");
}

function renderUserMenu(user) {
  if (!user) return;
  const initials = user.username.slice(0, 2).toUpperCase();
  $("#user-avatar").textContent = initials;
  $("#user-btn").title = `${user.username} (${t(`role.${user.role}`)})`;
  $("#user-name").textContent = user.username;
  $("#user-role").textContent = t(`role.${user.role}`);
}

FG.on("status", (status) => {
  const changed = !FG.user || FG.user.role !== status.user?.role;
  FG.user = status.user;
  renderUserMenu(status.user);
  if (changed) applyRoles();
});
FG.on("lang", () => { renderUserMenu(FG.user); applyRoles(); });

/* ------------------------------------------------------------- dialogs */
function openDialog(id) {
  const dlg = $(id);
  dlg.querySelectorAll(".form-error").forEach((e) => { e.hidden = true; });
  if (!dlg.open) dlg.showModal();
  return dlg;
}

function formError(form, message) {
  const box = form.querySelector(".form-error") || form.closest("dialog")?.querySelector(".form-error");
  if (!box) { toast(message, "error"); return; }
  box.textContent = message;
  box.hidden = !message;
}

document.addEventListener("click", (e) => {
  const closer = e.target.closest("[data-close]");
  if (closer) closer.closest("dialog")?.close();
});

/* ------------------------------------------------------------- user menu */
function toggleUserMenu(open) {
  const menu = $("#user-dropdown");
  const show = open ?? menu.hidden;
  menu.hidden = !show;
  $("#user-btn").setAttribute("aria-expanded", String(show));
}

const MENU_ACTIONS = {
  password: () => { $("#password-form").reset(); openDialog("#password-dialog"); },
  zones: () => openZonesManager(),
  users: () => openUsers(),
  audit: () => openAudit(),
  health: () => openHealth(),
  logout: async () => {
    try { await api("/api/auth/logout", { method: "POST" }); } catch { /* signing out anyway */ }
    location.href = "/login";
  },
};

/* ------------------------------------------------------------- password */
async function changePassword(e) {
  e.preventDefault();
  const form = e.target;
  const data = Object.fromEntries(new FormData(form));
  if (data.new_password !== data.confirm) { formError(form, t("pw.mismatch")); return; }
  try {
    await api("/api/auth/password", { method: "POST", body: data });
    $("#password-dialog").close();
    toast(t("pw.changed"), "success");
  } catch (err) { formError(form, err.message); }
}

/* ------------------------------------------------------------- users */
async function openUsers() {
  openDialog("#users-dialog");
  await loadUsers();
}

async function loadUsers() {
  const body = $("#users-table");
  body.innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  let users;
  try { users = await api("/api/users"); } catch (err) { body.innerHTML = `<tr><td colspan="5">${esc(err.message)}</td></tr>`; return; }
  body.innerHTML = users.map((u) => {
    const me = u.id === FG.user?.id;
    return `<tr data-id="${u.id}">
      <td><b>${esc(u.username)}</b>${me ? ` <span class="pill subtle">${t("users.you")}</span>` : ""}</td>
      <td><select class="input-sm" data-field="role" ${me ? "disabled" : ""}>
        ${ROLE_ORDER.map((r) => `<option value="${r}" ${u.role === r ? "selected" : ""}>${t(`role.${r}`)}</option>`).join("")}
      </select></td>
      <td>${u.active ? `<span class="chip low">${t("users.active")}</span>` : `<span class="chip">${t("users.disabled")}</span>`}</td>
      <td class="muted small">${u.last_login ? esc(new Date(u.last_login).toLocaleString(locale())) : t("time.never")}</td>
      <td class="row-actions">
        <button class="btn ghost small" data-act="reset">${t("users.reset")}</button>
        ${me ? "" : `<button class="btn ghost small" data-act="toggle">${u.active ? t("users.disable") : t("users.enable")}</button>
        <button class="btn ghost small danger" data-act="delete">${t("action.delete")}</button>`}
      </td></tr>`;
  }).join("");
}

async function onUsersTable(e) {
  const row = e.target.closest("tr[data-id]");
  if (!row) return;
  const id = Number(row.dataset.id);
  const name = row.querySelector("b").textContent;
  const act = e.target.closest("[data-act]")?.dataset.act;
  try {
    if (e.type === "change" && e.target.dataset.field === "role") {
      await api(`/api/users/${id}`, { method: "PATCH", body: { role: e.target.value } });
      toast(t("users.roleChanged", { name }), "success");
    } else if (act === "reset") {
      const pw = prompt(t("users.resetPrompt", { name }));
      if (!pw) return;
      await api(`/api/users/${id}`, { method: "PATCH", body: { password: pw } });
      toast(t("users.resetDone", { name }), "success");
    } else if (act === "toggle") {
      const disable = e.target.textContent === t("users.disable");
      await api(`/api/users/${id}`, { method: "PATCH", body: { active: !disable } });
    } else if (act === "delete") {
      if (!confirm(t("users.deleteConfirm", { name }))) return;
      await api(`/api/users/${id}`, { method: "DELETE" });
      toast(t("users.deleted", { name }));
    } else {
      return;
    }
  } catch (err) {
    toast(err.message, "error", 6000);
  }
  loadUsers();
}

async function addUser(e) {
  e.preventDefault();
  const form = e.target;
  try {
    const user = await api("/api/users", { method: "POST", body: Object.fromEntries(new FormData(form)) });
    form.reset();
    formError(form, "");
    toast(t("users.added", { name: user.username }), "success");
    loadUsers();
  } catch (err) { formError(form, err.message); }
}

/* ------------------------------------------------------------- audit log */
let auditRows = [];

const AUDIT_LABELS = {
  login: "Signed in", logout: "Signed out", login_failed: "Failed sign-in", setup: "First-run setup",
  password_changed: "Changed password", password_reset: "Password reset", user_created: "Added user",
  user_role: "Changed role", user_enabled: "Enabled user", user_disabled: "Disabled user", user_deleted: "Deleted user",
  settings_changed: "Changed settings", alert_test: "Sent test alert", location_added: "Added place",
  location_removed: "Removed place", zone_added: "Added zone", zone_updated: "Edited zone", zone_deleted: "Deleted zone",
  zones_imported: "Imported zones", shelter_added: "Added shelter", shelter_updated: "Edited shelter",
  shelter_deleted: "Deleted shelter", alerts_acknowledged: "Acknowledged alerts", model_training: "Trained river model",
  model_deleted: "Deleted river model", report_pdf: "Downloaded PDF report", backup_downloaded: "Downloaded backup",
};

async function openAudit() {
  openDialog("#audit-dialog");
  $("#audit-table").innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  try { auditRows = await api("/api/admin/audit?limit=500"); } catch (err) { toast(err.message, "error"); return; }
  renderAudit();
}

function renderAudit() {
  const q = $("#audit-filter").value.trim().toLowerCase();
  const rows = auditRows.filter((r) => !q || [r.username, r.action, AUDIT_LABELS[r.action], r.detail, r.ip]
    .some((v) => String(v || "").toLowerCase().includes(q)));
  $("#audit-table").innerHTML = rows.length ? rows.map((r) => `
    <tr class="${r.action === "login_failed" ? "warn-row" : ""}">
      <td class="nowrap small">${esc(new Date(r.ts).toLocaleString(locale()))}</td>
      <td>${esc(r.username || "–")}</td>
      <td>${esc(AUDIT_LABELS[r.action] || r.action)}</td>
      <td class="muted small">${esc(r.detail || "")}</td>
      <td class="muted small nowrap">${esc(r.ip || "")}</td></tr>`).join("")
    : `<tr><td colspan="5" class="muted">${t("audit.none")}</td></tr>`;
}

/* ------------------------------------------------------------- health */
function bytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 ** 2).toFixed(1)} MB`;
}

function duration(seconds) {
  const d = Math.floor(seconds / 86400), h = Math.floor((seconds % 86400) / 3600), m = Math.floor((seconds % 3600) / 60);
  return d ? `${d} d ${h} h` : h ? `${h} h ${m} min` : `${m} min`;
}

async function openHealth(ping = false) {
  openDialog("#health-dialog");
  const box = $("#health-body");
  box.innerHTML = '<span class="skeleton"></span><span class="skeleton"></span>';
  let h;
  try { h = await api(`/api/admin/health${ping ? "?ping=1" : ""}`); } catch (err) { box.textContent = err.message; return; }
  const ok = (good) => `<span class="chip ${good ? "low" : "severe"}">${good ? "OK" : t("health.problem")}</span>`;
  const channelRows = Object.entries(h.channels).map(([name, c]) => `
    <tr><td>${esc(name)}</td><td>${c.enabled ? `<span class="chip low">${t("health.on")}</span>` : `<span class="chip">${t("health.off")}</span>`}</td>
      <td>${c.sent ?? 0}</td><td class="muted small">${esc(c.last_error || "")}</td></tr>`).join("");
  const upstream = Object.entries(h.upstream);
  box.innerHTML = `
    <div class="health-grid">
      <div class="kpi"><div class="k-label">${t("health.version")}</div><div class="k-value">${esc(h.version)}</div><div class="k-sub">Python ${esc(h.python)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.uptime")}</div><div class="k-value">${duration(h.uptime_s)}</div><div class="k-sub">${esc(h.platform)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.database")}</div><div class="k-value">${bytes(h.database_bytes)}</div><div class="k-sub" title="${esc(h.data_dir)}">${esc(h.data_dir)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.monitor")}</div><div class="k-value">${h.monitor.cycles}</div><div class="k-sub">${t("health.cycles")} · ${h.monitor.last_cycle ? relTime(h.monitor.last_cycle) : "–"}</div></div>
    </div>
    ${h.monitor.error ? `<p class="form-error">${esc(h.monitor.error)}</p>` : ""}
    <h3 class="section-title">${t("health.upstream")}</h3>
    ${upstream.length ? `<table class="table compact"><thead><tr><th>API</th><th>Status</th><th>${t("health.latency")}</th><th></th></tr></thead><tbody>
      ${upstream.map(([name, c]) => `<tr><td>${esc(name)}</td><td>${ok(c.ok)}</td><td>${c.ms} ms</td><td class="muted small">${esc(c.error || "")}</td></tr>`).join("")}
    </tbody></table>` : `<p class="muted small">${t("health.pingHint")}</p>`}
    <h3 class="section-title">${t("health.channels")}</h3>
    <table class="table compact"><thead><tr><th>Channel</th><th>Status</th><th>${t("health.sent")}</th><th>${t("health.lastError")}</th></tr></thead><tbody>${channelRows}</tbody></table>
    <h3 class="section-title">${t("health.data")}</h3>
    <table class="table compact"><tbody>
      ${Object.entries(h.tables).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.toLocaleString()}</td></tr>`).join("")}
      <tr><td>cache entries</td><td class="num">${h.cache.entries}</td></tr>
    </tbody></table>
    <h3 class="section-title">${t("health.models")}</h3>
    ${h.models.length ? `<table class="table compact"><thead><tr><th>River point</th><th>${t("health.trained")}</th><th>${t("health.samples")}</th><th>${t("health.duration")}</th></tr></thead><tbody>
      ${h.models.map((m) => `<tr><td>${m.lat.toFixed(3)}, ${m.lon.toFixed(3)}</td><td>${esc(new Date(m.trained_at).toLocaleString(locale()))}</td><td class="num">${m.n_samples.toLocaleString()}</td><td>${m.duration_s} s</td></tr>`).join("")}
    </tbody></table>` : `<p class="muted small">${t("health.noModels")}</p>`}`;
}

/* ------------------------------------------------------------- settings */
const SECRET_FIELDS = {
  telegram_bot_token: { keep: "settings.keepToken", none: "123456789:AA…" },
  smtp_password: { keep: "settings.keepPassword", none: "" },
  twilio_token: { keep: "settings.keepToken", none: "" },
};

function showSettingsTab(name) {
  $$("#settings-dialog .tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  $$("#settings-dialog [data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== name; });
}

async function openSettings() {
  const form = $("#settings-form");
  $("#settings-error").hidden = true;
  let s;
  try { s = await api("/api/settings"); } catch (err) { toast(err.message, "error"); return; }
  for (const [key, value] of Object.entries(s)) {
    const field = form.elements[key];
    if (!field || key in SECRET_FIELDS) continue;
    if (field.type === "checkbox") field.checked = !!value;
    else if (field.tagName === "SELECT") {
      if (![...field.options].some((o) => o.value === String(value))) field.add(new Option(String(value), String(value)));
      field.value = String(value);
    } else field.value = value ?? "";
  }
  for (const [key, text] of Object.entries(SECRET_FIELDS)) {
    const field = form.elements[key];
    field.value = "";
    field.placeholder = s[`${key}_from_env`] ? t("settings.fromEnv") : s[`${key}_set`] ? t(text.keep) : text.none;
    const clear = form.querySelector(`[data-clear="${key}"]`);
    if (clear) clear.hidden = !s[`${key}_set`] || s[`${key}_from_env`];
  }
  const tg = state.status?.telegram;
  $("#tg-status").innerHTML = tg?.connected
    ? `${t("settings.connectedAs")} <a href="${esc(tg.link)}" target="_blank" rel="noopener">@${esc(tg.username)}</a>`
    : s.telegram_bot_token_set ? esc(tg?.error || t("tg.connecting")) : t("settings.notSet");
  const channels = state.status?.channels || {};
  for (const name of ["email", "sms"]) {
    const c = channels[name];
    $(`#${name}-status`).textContent = c?.last_error ? `${t("health.lastError")}: ${c.last_error}` : c?.enabled ? t("health.on") : t("health.off");
  }
  showSettingsTab("monitoring");
  openDialog("#settings-dialog");
}

function collectSettings(form) {
  const body = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    if (el.type === "checkbox") body[el.name] = el.checked;
    else if (el.type === "number" || el.name === "refresh_minutes" || el.name === "alert_cooldown_hours") body[el.name] = Number(el.value);
    else body[el.name] = el.value.trim();
  }
  return body;
}

async function saveSettings(e) {
  e.preventDefault();
  try {
    await api("/api/settings", { method: "POST", body: collectSettings(e.target) });
    $("#settings-dialog").close();
    toast(t("settings.saved"), "success");
    setTimeout(loadStatus, 1500);
  } catch (err) {
    const box = $("#settings-error");
    box.textContent = err.message;
    box.hidden = false;
  }
}

async function testChannel(name) {
  const form = $("#settings-form");
  try {
    // save first so the test uses what is on screen
    await api("/api/settings", { method: "POST", body: collectSettings(form) });
    await api(`/api/alerts/test/${name}`, { method: "POST" });
    toast(t("settings.testSent", { channel: name }), "success");
    $("#settings-error").hidden = true;
  } catch (err) {
    const box = $("#settings-error");
    box.textContent = err.message;
    box.hidden = false;
  }
}

async function clearSecret(key) {
  if (!confirm(t("settings.clearConfirm"))) return;
  try {
    await api("/api/settings", { method: "POST", body: { [`clear_${key}`]: true } });
    toast(t("settings.cleared"));
    openSettings();
    setTimeout(loadStatus, 1000);
  } catch (err) { toast(err.message, "error"); }
}

/* ------------------------------------------------------------- wiring */
FG.on("boot", () => {
  $("#user-btn").addEventListener("click", (e) => { e.stopPropagation(); toggleUserMenu(); });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".user-menu")) toggleUserMenu(false);
  });
  $("#user-dropdown").addEventListener("click", (e) => {
    const item = e.target.closest("[data-action]");
    if (!item) return;
    toggleUserMenu(false);
    MENU_ACTIONS[item.dataset.action]?.();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleUserMenu(false); });

  $("#password-form").addEventListener("submit", changePassword);
  $("#users-table").addEventListener("click", onUsersTable);
  $("#users-table").addEventListener("change", onUsersTable);
  $("#user-add-form").addEventListener("submit", addUser);
  $("#audit-filter").addEventListener("input", debounce(renderAudit, 150));
  $("#health-ping").addEventListener("click", () => openHealth(true));

  $("#settings-btn").addEventListener("click", openSettings);
  $("#settings-form").addEventListener("submit", saveSettings);
  $$("#settings-dialog .tabs button").forEach((b) => b.addEventListener("click", () => showSettingsTab(b.dataset.tab)));
  $$("#settings-dialog [data-test]").forEach((b) => b.addEventListener("click", () => testChannel(b.dataset.test)));
  $$("#settings-dialog [data-clear]").forEach((b) => b.addEventListener("click", () => clearSecret(b.dataset.clear)));
  applyRoles();
});
'''


# ============================================================================
# DASHBOARD STATIC FILE: zones.js
# ============================================================================

ZONES_JS = r'''/* =====================================================================
   FloodGuard AI – flood zones and evacuation shelters
   Draw zones on the map, place shelters, edit them, nearest-shelter
   list, GeoJSON import/export.
   ===================================================================== */
"use strict";

const zoneState = {
  zones: [],
  shelters: [],
  kinds: {},
  zoneLayer: null,
  shelterLayer: null,
  mode: null,             // null | "draw" | "shelter"
  draft: [],              // [[lat, lon], ...] while drawing
  draftLayer: null,
  editingZone: null,      // zone being edited (or {polygon} for a new one)
  editingShelter: null,
};

const SHELTER_ICON_HTML = `<div class="shelter-pin"><svg viewBox="0 0 24 24"><path d="M3 11 12 4l9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-5h4v5"/></svg></div>`;

/* ------------------------------------------------------------- data */
async function loadZones() {
  try {
    const data = await api("/api/zones");
    zoneState.zones = data.zones;
    zoneState.shelters = data.shelters;
    zoneState.kinds = data.kinds;
  } catch (err) {
    return;  // zones are optional; the dashboard works without them
  }
  renderZoneKinds();
  renderZoneLayers();
  if ($("#zones-dialog").open) renderZonesManager();
}

function renderZoneKinds() {
  $("#zone-kind").innerHTML = Object.entries(zoneState.kinds).map(([key, k]) =>
    `<option value="${key}">${esc(t(`zone.kind.${key}`) || k.label)} (${k.points > 0 ? "+" : ""}${k.points} ${t("zone.points")})</option>`).join("");
}

/* ------------------------------------------------------------- map layers */
function ensureZoneLayers() {
  if (!state.map || zoneState.zoneLayer) return;
  zoneState.zoneLayer = L.layerGroup().addTo(state.map);
  zoneState.shelterLayer = L.layerGroup().addTo(state.map);
  state.map.on("dblclick", (e) => {
    if (zoneState.mode === "draw") { L.DomEvent.stop(e); finishDrawing(); }
  });
  renderZoneLayers();
}

function renderZoneLayers() {
  if (!zoneState.zoneLayer) return;
  zoneState.zoneLayer.clearLayers();
  zoneState.shelterLayer.clearLayers();
  for (const z of zoneState.zones) {
    const poly = L.polygon(z.polygon, {
      color: z.color, weight: 2, fillColor: z.color, fillOpacity: 0.16, dashArray: z.kind === "restricted" ? "6 5" : null,
    });
    poly.bindTooltip(`<b>${esc(z.name)}</b><br>${esc(t(`zone.kind.${z.kind}`) || z.kind_label)}`, { className: "map-label", sticky: true });
    poly.on("click", (e) => {
      if (zoneState.mode) return;               // let drawing clicks through
      L.DomEvent.stopPropagation(e);
      if (FG.can("operator")) openZoneEditor(z);
      else L.popup().setLatLng(e.latlng).setContent(zonePopup(z)).openOn(state.map);
    });
    zoneState.zoneLayer.addLayer(poly);
  }
  for (const s of zoneState.shelters) {
    const marker = L.marker([s.lat, s.lon], {
      icon: L.divIcon({ className: `shelter-icon ${s.active ? "" : "closed"}`, html: SHELTER_ICON_HTML, iconSize: [28, 28], iconAnchor: [14, 14] }),
      keyboard: true, title: s.name,
    });
    marker.bindTooltip(esc(s.name), { className: "map-label", direction: "top", offset: [0, -12] });
    marker.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      L.popup({ offset: [0, -8] }).setLatLng([s.lat, s.lon]).setContent(shelterPopup(s)).openOn(state.map);
    });
    zoneState.shelterLayer.addLayer(marker);
  }
  applyLayerToggles();
}

function applyLayerToggles() {
  if (!state.map || !zoneState.zoneLayer) return;
  for (const [id, layer] of [["#layer-zones", zoneState.zoneLayer], ["#layer-shelters", zoneState.shelterLayer]]) {
    const on = $(id).checked;
    if (on && !state.map.hasLayer(layer)) layer.addTo(state.map);
    if (!on && state.map.hasLayer(layer)) layer.remove();
  }
}

function zonePopup(z) {
  return `<div class="popup-title">${esc(z.name)}</div>
    <div class="small muted">${esc(t(`zone.kind.${z.kind}`) || z.kind_label)} · ${z.area_km2.toLocaleString(locale(), { maximumFractionDigits: 2 })} km²</div>
    ${z.notes ? `<p class="small" style="margin:6px 0 0">${esc(z.notes)}</p>` : ""}`;
}

function shelterPopup(s) {
  const loc = state.locations.find((l) => l.id === state.selectedId);
  const directions = loc
    ? `https://www.openstreetmap.org/directions?engine=fossgis_osrm_foot&route=${loc.lat}%2C${loc.lon}%3B${s.lat}%2C${s.lon}`
    : `https://www.openstreetmap.org/?mlat=${s.lat}&mlon=${s.lon}#map=16/${s.lat}/${s.lon}`;
  const div = document.createElement("div");
  div.innerHTML = `<div class="popup-title">${esc(s.name)} ${s.active ? "" : `<span class="chip">${t("shelter.closed")}</span>`}</div>
    <div class="small muted">${[s.capacity ? t("shelter.capacity", { n: s.capacity.toLocaleString(locale()) }) : "", s.contact, s.address]
      .filter(Boolean).map(esc).join(" · ")}</div>
    ${s.notes ? `<p class="small" style="margin:6px 0 0">${esc(s.notes)}</p>` : ""}
    <div class="popup-row" style="margin-bottom:0">
      <a class="btn ghost small" href="${directions}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
      ${FG.can("operator") ? `<button class="btn ghost small" data-edit>${t("action.edit")}</button>` : ""}
    </div>`;
  div.querySelector("[data-edit]")?.addEventListener("click", () => { state.map.closePopup(); openShelterEditor(s); });
  return div;
}

/* ------------------------------------------------------------- drawing */
function setMapMode(mode) {
  zoneState.mode = mode;
  const drawing = mode === "draw";
  $("#draw-banner").hidden = !mode;
  $("#map-hint").hidden = !!mode;
  $("#draw-undo").hidden = !drawing;
  $("#draw-finish").hidden = !drawing;
  $("#draw-text").textContent = drawing ? t("map.drawHint") : mode === "shelter" ? t("map.shelterHint") : "";
  $(".map-card").classList.toggle("drawing", !!mode);
  if (state.map) {
    if (drawing) state.map.doubleClickZoom.disable();
    else state.map.doubleClickZoom.enable();
    state.map.closePopup();
  }
  if (!drawing) {
    zoneState.draft = [];
    zoneState.draftLayer?.remove();
    zoneState.draftLayer = null;
  }
}

function redrawDraft() {
  zoneState.draftLayer?.remove();
  const pts = zoneState.draft;
  const group = L.layerGroup();
  if (pts.length >= 2) {
    L.polygon(pts, { color: cssVar("--accent"), weight: 2, dashArray: "5 5", fillOpacity: 0.12 }).addTo(group);
  }
  pts.forEach((p, i) => L.circleMarker(p, {
    radius: i === 0 ? 7 : 5, color: cssVar("--accent"), weight: 2, fillColor: cssVar("--surface"), fillOpacity: 1,
  }).addTo(group));
  zoneState.draftLayer = group.addTo(state.map);
  $("#draw-text").textContent = pts.length < 3 ? t("map.drawHint") : t("map.drawCount", { n: pts.length });
}

function finishDrawing() {
  if (zoneState.draft.length < 3) { toast(t("map.needThree"), "error"); return; }
  const polygon = zoneState.draft.map(([a, b]) => [Number(a.toFixed(6)), Number(b.toFixed(6))]);
  setMapMode(null);
  openZoneEditor({ id: null, name: "", kind: "flood_prone", notes: "", polygon });
}

// Called by app.js for every map click: returns true when this module used the click.
FG.mapClickHandler = (latlng) => {
  if (zoneState.mode === "draw") {
    const pts = zoneState.draft;
    // clicking the first point again closes the shape
    if (pts.length >= 3 && state.map.distance(latlng, L.latLng(pts[0])) < 25 * (156543 / 2 ** state.map.getZoom())) {
      finishDrawing();
      return true;
    }
    pts.push([latlng.lat, ((latlng.lng + 540) % 360) - 180]);
    redrawDraft();
    return true;
  }
  if (zoneState.mode === "shelter") {
    setMapMode(null);
    openShelterEditor({ id: null, name: "", lat: Number(latlng.lat.toFixed(6)), lon: Number((((latlng.lng + 540) % 360) - 180).toFixed(6)), capacity: 0, active: true });
    return true;
  }
  return false;
};

/* ------------------------------------------------------------- zone editor */
function openZoneEditor(zone) {
  zoneState.editingZone = zone;
  const form = $("#zone-form");
  form.reset();
  form.elements.name.value = zone.name || "";
  form.elements.kind.value = zone.kind || "flood_prone";
  form.elements.notes.value = zone.notes || "";
  $("#zone-dialog-title").textContent = zone.id ? t("zone.edit") : t("zone.new");
  $("#zone-delete").hidden = !zone.id;
  updateZoneInfo();
  openDialog("#zone-dialog");
  setTimeout(() => form.elements.name.focus(), 50);
}

function updateZoneInfo() {
  const zone = zoneState.editingZone;
  if (!zone) return;
  const kind = zoneState.kinds[$("#zone-form").elements.kind.value];
  const area = zone.area_km2 ?? polygonAreaKm2(zone.polygon);
  $("#zone-info").textContent = t("zone.info", {
    n: zone.polygon.length,
    area: area.toLocaleString(locale(), { maximumFractionDigits: 2 }),
    effect: kind ? (kind.points === 0 ? t("zone.noEffect") : t(kind.points > 0 ? "zone.raises" : "zone.lowers", { n: Math.abs(kind.points) })) : "",
  });
}

function polygonAreaKm2(poly) {
  const R = 6371.0088, rad = Math.PI / 180;
  let total = 0;
  for (let i = 0; i < poly.length; i++) {
    const [lat1, lon1] = poly[i], [lat2, lon2] = poly[(i + 1) % poly.length];
    total += (lon2 - lon1) * rad * (2 + Math.sin(lat1 * rad) + Math.sin(lat2 * rad));
  }
  return Math.abs((total * R * R) / 2);
}

async function saveZone(e) {
  e.preventDefault();
  const form = e.target;
  const zone = zoneState.editingZone;
  const body = { ...Object.fromEntries(new FormData(form)), polygon: zone.polygon };
  try {
    await api(zone.id ? `/api/zones/${zone.id}` : "/api/zones", { method: zone.id ? "PUT" : "POST", body });
    $("#zone-dialog").close();
    toast(t("zone.saved", { name: body.name }), "success");
    await zonesChanged();
  } catch (err) { formError(form, err.message); }
}

async function deleteZone() {
  const zone = zoneState.editingZone;
  if (!zone?.id || !confirm(t("zone.deleteConfirm", { name: zone.name }))) return;
  try {
    await api(`/api/zones/${zone.id}`, { method: "DELETE" });
    $("#zone-dialog").close();
    toast(t("zone.deleted", { name: zone.name }));
    await zonesChanged();
  } catch (err) { toast(err.message, "error"); }
}

/* ------------------------------------------------------------- shelter editor */
function openShelterEditor(shelter) {
  zoneState.editingShelter = shelter;
  const form = $("#shelter-form");
  form.reset();
  for (const key of ["name", "lat", "lon", "capacity", "contact", "address", "notes"]) {
    form.elements[key].value = shelter[key] ?? "";
  }
  form.elements.active.checked = shelter.active !== false;
  const chosen = new Set(shelter.facilities || []);
  $("#shelter-facilities").innerHTML = Object.keys(reliefMeta.facilities).map((k) =>
    `<label class="check"><input type="checkbox" name="facility" value="${k}" ${chosen.has(k) ? "checked" : ""}> ${esc(facilityLabel(k))}</label>`).join("");
  $("#shelter-dialog-title").textContent = shelter.id ? t("shelter.edit") : t("shelter.new");
  $("#shelter-delete").hidden = !shelter.id;
  openDialog("#shelter-dialog");
  setTimeout(() => form.elements.name.focus(), 50);
}

async function saveShelter(e) {
  e.preventDefault();
  const form = e.target;
  const shelter = zoneState.editingShelter;
  const body = Object.fromEntries(new FormData(form));
  delete body.facility;
  body.facilities = [...form.querySelectorAll("input[name=facility]:checked")].map((i) => i.value);
  body.active = form.elements.active.checked;
  body.capacity = Number(body.capacity || 0);
  try {
    await api(shelter.id ? `/api/shelters/${shelter.id}` : "/api/shelters", { method: shelter.id ? "PUT" : "POST", body });
    $("#shelter-dialog").close();
    toast(t("shelter.saved", { name: body.name }), "success");
    await zonesChanged();
  } catch (err) { formError(form, err.message); }
}

async function deleteShelter() {
  const shelter = zoneState.editingShelter;
  if (!shelter?.id || !confirm(t("shelter.deleteConfirm", { name: shelter.name }))) return;
  try {
    await api(`/api/shelters/${shelter.id}`, { method: "DELETE" });
    $("#shelter-dialog").close();
    toast(t("shelter.deleted", { name: shelter.name }));
    await zonesChanged();
  } catch (err) { toast(err.message, "error"); }
}

// Zones change risk scores and shelters change the nearest-shelter list: refresh both.
async function zonesChanged() {
  await loadZones();
  if (state.selectedId) loadAnalysis({ quiet: true });
}

/* ------------------------------------------------------------- manager */
function openZonesManager() {
  renderZonesManager();
  openDialog("#zones-dialog");
}

function renderZonesManager() {
  const canEdit = FG.can("operator");
  $("#zones-table").innerHTML = zoneState.zones.length ? zoneState.zones.map((z) => `
    <tr data-zone="${z.id}">
      <td><span class="swatch" style="background:${z.color}"></span><b>${esc(z.name)}</b>${z.notes ? `<div class="muted small">${esc(z.notes)}</div>` : ""}</td>
      <td>${esc(t(`zone.kind.${z.kind}`) || z.kind_label)}</td>
      <td>${z.risk_points > 0 ? "+" : ""}${z.risk_points} ${t("zone.points")}</td>
      <td class="nowrap">${z.area_km2.toLocaleString(locale(), { maximumFractionDigits: 2 })} km²</td>
      <td class="row-actions"><button class="btn ghost small" data-act="zoom">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn ghost small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("zone.none")}</td></tr>`;
  $("#shelters-table").innerHTML = zoneState.shelters.length ? zoneState.shelters.map((s) => `
    <tr data-shelter="${s.id}">
      <td><b>${esc(s.name)}</b>${s.address ? `<div class="muted small">${esc(s.address)}</div>` : ""}</td>
      <td class="num">${s.capacity ? s.capacity.toLocaleString(locale()) : "–"}</td>
      <td>${esc(s.contact || "–")}</td>
      <td>${s.active ? `<span class="chip low">${t("shelter.open")}</span>` : `<span class="chip">${t("shelter.closed")}</span>`}</td>
      <td class="row-actions"><button class="btn ghost small" data-act="zoom">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn ghost small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("shelter.none")}</td></tr>`;
}

function onManagerClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (!act) return;
  const zoneRow = e.target.closest("[data-zone]");
  const shelterRow = e.target.closest("[data-shelter]");
  if (zoneRow) {
    const z = zoneState.zones.find((x) => x.id === Number(zoneRow.dataset.zone));
    if (act === "edit") openZoneEditor(z);
    if (act === "zoom" && state.map) { $("#zones-dialog").close(); state.map.fitBounds(z.polygon, { padding: [30, 30] }); }
  } else if (shelterRow) {
    const s = zoneState.shelters.find((x) => x.id === Number(shelterRow.dataset.shelter));
    if (act === "edit") openShelterEditor(s);
    if (act === "zoom" && state.map) { $("#zones-dialog").close(); state.map.setView([s.lat, s.lon], 15); }
  }
}

async function importGeoJSON(e) {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await api("/api/zones/import", { method: "POST", body: form });
    toast(t("zone.imported", { z: res.zones, s: res.shelters }), "success", 6000);
    if (res.problems.length) toast(res.problems.slice(0, 3).join(" · "), "error", 9000);
    await zonesChanged();
  } catch (err) { toast(err.message, "error", 7000); }
}

/* ------------------------------------------------------------- dashboard cards */
function renderShelterCard(payload) {
  const list = $("#shelter-list");
  const shelters = payload.shelters || [];
  if (!shelters.length) {
    list.innerHTML = `<li class="muted small">${t("shelter.noneNear")}${FG.can("operator") ? ` ${t("shelter.addHint")}` : ""}</li>`;
    return;
  }
  list.innerHTML = shelters.map((s, i) => `
    <li>
      <span class="shelter-rank">${i + 1}</span>
      <div class="shelter-main">
        <div class="shelter-name">${esc(s.name)} ${s.state && s.state !== "open" ? campStateChip(s.state) : ""}</div>
        <div class="muted small">${t("shelter.distance", { km: s.distance_km.toLocaleString(locale(), { maximumFractionDigits: 1 }), dir: s.compass, min: s.walk_minutes })}${s.contact ? ` · ${esc(s.contact)}` : ""}</div>
        ${s.capacity ? `<div class="small">${t("camps.free", { n: (s.free_places ?? 0).toLocaleString(locale()) })} / ${s.capacity.toLocaleString(locale())}</div>` : ""}
        ${s.short_items?.length ? `<div class="small short-line">⚠ ${t("camps.shortOf")}: ${esc(s.short_items.slice(0, 4).join(", "))}${s.short_items.length > 4 ? "…" : ""}</div>` : ""}
      </div>
      <div class="shelter-actions">
        <button class="btn ghost small" data-supplies="${s.id}">${t("camps.supplies")}</button>
        <a class="btn ghost small" href="${esc(s.directions_url)}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
      </div>
    </li>`).join("");
}

function renderZoneNote(analysis) {
  const note = $("#zone-note");
  if (!analysis.zones?.length) { note.hidden = true; return; }
  const names = analysis.zones.map((z) => `${z.name} (${t(`zone.kind.${z.kind}`) || z.kind_label})`).join(", ");
  note.textContent = t("zone.inside", { names }) + (analysis.score_before_zones != null
    ? ` ${t("zone.before", { score: analysis.score_before_zones })}` : "");
  note.hidden = false;
}

FG.on("analysis", (payload) => {
  ensureZoneLayers();
  renderShelterCard(payload);
  renderZoneNote(payload.analysis);
});
FG.on("select", () => { ensureZoneLayers(); setMapMode(null); });
FG.on("lang", () => { renderZoneKinds(); renderZoneLayers(); if ($("#zones-dialog").open) renderZonesManager(); });

FG.on("boot", () => {
  loadZones();
  $("#layer-zones").addEventListener("change", applyLayerToggles);
  $("#layer-shelters").addEventListener("change", applyLayerToggles);
  $("#draw-zone-btn").addEventListener("click", () => {
    if (!state.map) return;
    setMapMode(zoneState.mode === "draw" ? null : "draw");
    if (zoneState.mode) toast(t("map.drawHint"), "info", 5000);
  });
  $("#add-shelter-btn").addEventListener("click", () => setMapMode(zoneState.mode === "shelter" ? null : "shelter"));
  $("#draw-undo").addEventListener("click", () => { zoneState.draft.pop(); redrawDraft(); });
  $("#draw-finish").addEventListener("click", finishDrawing);
  $("#draw-cancel").addEventListener("click", () => setMapMode(null));
  document.addEventListener("keydown", (e) => {
    if (!zoneState.mode) return;
    if (e.key === "Escape") setMapMode(null);
    if (e.key === "Enter" && zoneState.mode === "draw") finishDrawing();
    if ((e.key === "z" && (e.ctrlKey || e.metaKey)) || e.key === "Backspace") {
      if (zoneState.mode === "draw" && !/INPUT|TEXTAREA/.test(document.activeElement?.tagName)) {
        e.preventDefault(); zoneState.draft.pop(); redrawDraft();
      }
    }
  });
  $("#zone-form").addEventListener("submit", saveZone);
  $("#zone-form").elements.kind.addEventListener("change", updateZoneInfo);
  $("#zone-delete").addEventListener("click", deleteZone);
  $("#shelter-form").addEventListener("submit", saveShelter);
  $("#shelter-delete").addEventListener("click", deleteShelter);
  $("#shelter-manage").addEventListener("click", openZonesManager);
  $("#zones-dialog").addEventListener("click", onManagerClick);
  $("#zones-import").addEventListener("change", importGeoJSON);
});
'''


# ============================================================================
# DASHBOARD STATIC FILE: ml.js
# ============================================================================

ML_JS = r'''/* =====================================================================
   FloodGuard AI – machine-learning river model card
   Train a gradient-boosting model on 10 years of this river's history,
   show its backtest scores, what it relies on, and its forecast.
   ===================================================================== */
"use strict";

const mlState = { locationId: null, info: null, poll: null };

function pct(value, digits = 0) {
  return value == null ? "–" : `${(value * 100).toLocaleString(locale(), { maximumFractionDigits: digits })}%`;
}

async function loadModel() {
  const id = state.selectedId;
  if (!id) return;
  mlState.locationId = id;
  let res;
  try { res = await api(`/api/locations/${id}/model`); } catch (err) {
    $("#ml-body").innerHTML = `<p class="muted small">${esc(err.message)}</p>`;
    return;
  }
  if (id !== state.selectedId) return;
  mlState.info = res;
  renderModel(res);
  const training = res.job?.state === "training";
  clearTimeout(mlState.poll);
  if (training) mlState.poll = setTimeout(loadModel, 2000);
  else if (res.job?.state === "done" && mlState.wasTraining) {
    toast(t("ml.ready"), "success");
    loadAnalysis({ quiet: true });   // show the new forecast line on the river chart
  }
  mlState.wasTraining = training;
}

function renderModel(res) {
  const body = $("#ml-body");
  const trainBtn = $("#ml-train");
  const delBtn = $("#ml-delete");
  const info = res.info;
  const job = res.job;
  trainBtn.hidden = !FG.can("operator") || !res.significant;
  trainBtn.disabled = job?.state === "training";
  trainBtn.textContent = info ? t("ml.retrain") : t("ml.train");
  delBtn.hidden = !FG.can("admin") || !info;

  if (!res.significant) {
    body.innerHTML = `<p class="muted">${t("ml.noRiver")}</p>`;
    return;
  }
  let html = "";
  if (job?.state === "training") {
    html += `<div class="ml-progress"><div class="ml-progress-head"><span>${esc(job.message || t("ml.training"))}</span>
      <b>${Math.round((job.progress || 0) * 100)}%</b></div>
      <div class="progress"><span style="width:${Math.round((job.progress || 0) * 100)}%"></span></div>
      <p class="muted small">${t("ml.trainingHint")}</p></div>`;
  } else if (job?.state === "error") {
    html += `<p class="form-error">${esc(job.message)}</p>`;
  }
  if (!info) {
    if (job?.state !== "training") {
      html += `<div class="ml-empty"><p>${t("ml.explain")}</p>
        <ul class="muted small"><li>${t("ml.bullet1")}</li><li>${t("ml.bullet2")}</li><li>${t("ml.bullet3")}</li></ul>
        ${FG.can("operator") ? "" : `<p class="muted small">${t("ml.askOperator")}</p>`}</div>`;
    }
    body.innerHTML = html;
    return;
  }

  const m3 = info.metrics["3"];
  const skill = m3.skill;
  const verdict = skill == null ? "" : skill >= 0.3 ? t("ml.verdictGood") : skill > 0 ? t("ml.verdictOk") : t("ml.verdictPoor");
  html += `
    <div class="ml-metrics">
      <div class="kpi"><div class="k-label">${t("ml.skill")}</div><div class="k-value">${skill == null ? "–" : (skill > 0 ? "+" : "") + pct(skill)}</div>
        <div class="k-sub">${t("ml.skillSub")}</div></div>
      <div class="kpi"><div class="k-label">${t("ml.nse")}</div><div class="k-value">${m3.nse.toFixed(2)}</div>
        <div class="k-sub">${t("ml.nseSub", { p: m3.nse_persistence.toFixed(2) })}</div></div>
      <div class="kpi"><div class="k-label">${t("ml.detect")}</div><div class="k-value">${pct(m3.detection_rate)}</div>
        <div class="k-sub">${t("ml.detectSub", { n: m3.high_flow_days })}</div></div>
    </div>
    <p class="small">${verdict}</p>
    <div class="ml-grid">
      <div>
        <h4>${t("ml.byHorizon")}</h4>
        <table class="table compact">
          <thead><tr><th>${t("ml.ahead")}</th><th>NSE</th><th>${t("ml.vsPersist")}</th><th>${t("ml.mae")}</th></tr></thead>
          <tbody>${info.horizons.map((h) => {
            const m = info.metrics[String(h)];
            return `<tr><td>${t("ml.days", { n: h })}</td><td class="num">${m.nse.toFixed(3)}</td>
              <td class="num">${m.skill == null ? "–" : (m.skill > 0 ? "+" : "") + pct(m.skill)}</td>
              <td class="num">${m.mae.toLocaleString(locale(), { maximumFractionDigits: 1 })}</td></tr>`;
          }).join("")}</tbody>
        </table>
      </div>
      <div>
        <h4>${t("ml.reliesOn")}</h4>
        <ul class="importance">${info.importance.slice(0, 6).map((f) => `
          <li><span class="imp-label">${esc(t(`feat.${f.feature}`) || f.label)}</span>
            <span class="imp-bar"><span style="width:${Math.max(2, f.share / info.importance[0].share * 100)}%"></span></span>
            <span class="imp-val">${pct(f.share)}</span></li>`).join("")}</ul>
      </div>
    </div>
    ${info.backtest ? `<h4>${t("ml.backtest")}</h4><div class="chart-box short"><canvas id="ml-chart" role="img" aria-label="${t("ml.backtest")}"></canvas></div>` : ""}
    <p class="muted small">${t("ml.footer", {
      when: new Date(info.trained_at).toLocaleString(locale(), { day: "numeric", month: "short", year: "numeric" }),
      from: info.data_start.slice(0, 4), to: info.data_end.slice(0, 4), test: info.test_start, s: info.duration_s,
    })}</p>`;
  body.innerHTML = html;
  if (info.backtest) renderBacktest(info.backtest);
}

function renderBacktest(bt) {
  if (!window.Chart) return;
  const theme = chartTheme();
  makeChart("ml", "#ml-chart", {
    type: "line",
    data: {
      labels: bt.dates.map((d) => parseDay(d).toLocaleDateString(locale(), { day: "numeric", month: "short" })),
      datasets: [
        { label: t("ml.observed"), data: bt.observed, borderColor: theme.accent, backgroundColor: theme.accent, borderWidth: 2, pointRadius: 0, tension: 0.2 },
        { label: t("ml.predicted"), data: bt.predicted, borderColor: theme.ml, backgroundColor: theme.ml, borderWidth: 2, borderDash: [6, 4], pointRadius: 0, tension: 0.2 },
      ],
    },
    options: baseOptions(theme, {
      plugins: {
        ...baseOptions(theme).plugins,
        legend: { display: true, position: "bottom", labels: baseOptions(theme).plugins.legend.labels },
        tooltip: {
          ...baseOptions(theme).plugins.tooltip,
          callbacks: {
            title: (items) => dateLong(bt.dates[items[0].dataIndex]),
            label: (item) => ` ${item.dataset.label}: ${fmt(item.raw, item.raw < 10 ? 1 : 0)} m³/s`,
          },
        },
      },
      scales: {
        x: { ...baseOptions(theme).scales.x, ticks: { color: theme.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
        y: baseOptions(theme).scales.y,
      },
    }),
  });
}

async function trainModel() {
  const id = state.selectedId;
  $("#ml-train").disabled = true;
  try {
    await api(`/api/locations/${id}/model/train`, { method: "POST" });
    toast(t("ml.started"), "info", 5000);
    mlState.wasTraining = true;
    loadModel();
  } catch (err) {
    toast(err.message, "error", 7000);
    $("#ml-train").disabled = false;
  }
}

async function deleteModel() {
  if (!confirm(t("ml.deleteConfirm"))) return;
  try {
    await api(`/api/locations/${state.selectedId}/model`, { method: "DELETE" });
    toast(t("ml.deleted"));
    loadAnalysis({ quiet: true });
    loadModel();
  } catch (err) { toast(err.message, "error"); }
}

FG.on("analysis", (payload) => {
  if (payload.location.id !== mlState.locationId || !mlState.info) loadModel();
  else if (mlState.info) renderModel(mlState.info);
});
FG.on("select", () => {
  clearTimeout(mlState.poll);
  mlState.info = null;
  mlState.wasTraining = false;
  $("#ml-body").innerHTML = '<span class="skeleton"></span><span class="skeleton" style="width:70%"></span>';
});
FG.on("lang", () => { if (mlState.info) renderModel(mlState.info); });
FG.on("boot", () => {
  $("#ml-train").addEventListener("click", trainModel);
  $("#ml-delete").addEventListener("click", deleteModel);
});
'''


# ============================================================================
# DASHBOARD STATIC FILE: relief.js
# ============================================================================

RELIEF_JS = r'''/* =====================================================================
   FloodGuard AI – relief operations
   SOS queue and map layer, emergency alerts, relief camps with
   occupancy and supplies, and "locate the nearest camp".
   ===================================================================== */
"use strict";

let reliefMeta = { facilities: {}, categories: {}, needs: {}, statuses: [], presets: [], levels: {} };
const reliefState = {
  sos: [], filter: "active", counts: {}, layer: null, lastOpen: null, editing: null,
  camps: null, camp: null, locateLayer: null, emergencies: [],
};
const NEED_ICONS = { rescue: "🛟", medical: "🚑", evacuation: "🚶", food: "🍚", water: "💧", shelter: "🏠", other: "❓" };
const PRIORITY_COLORS = { critical: "var(--severe)", high: "var(--high)", normal: "var(--moderate)" };

function fmtNum(n, digits = 0) { return Number(n || 0).toLocaleString(locale(), { maximumFractionDigits: digits }); }
function needLabel(k) { return t(`need.${k}`) || reliefMeta.needs[k] || k; }
function facilityLabel(k) { return t(`fac.${k}`) || reliefMeta.facilities[k] || k; }
function categoryLabel(k) { return t(`cat.${k}`) || reliefMeta.categories[k] || k; }
function levelInfo(k) { return reliefMeta.levels[k] || { label: k, color: "#338ced" }; }
function campStateChip(state) {
  const cls = { open: "low", nearly_full: "moderate", full: "severe", closed: "" }[state] ?? "";
  return `<span class="chip ${cls}">${t(`camp.${state}`)}</span>`;
}
function stockChip(status) {
  const cls = { ok: "low", low: "moderate", out: "severe" }[status];
  return `<span class="chip ${cls}">${t(`stock.${status}`)}</span>`;
}
function occupancyBar(c) {
  if (!c.capacity) return `<span class="muted small">${fmtNum(c.occupancy)} ${t("camps.people")}</span>`;
  const pct = Math.min(100, c.occupancy_pct || 0);
  const color = c.state === "open" ? "var(--low)" : c.state === "nearly_full" ? "var(--moderate)" : "var(--severe)";
  return `<div class="occ"><div class="occ-text"><b>${fmtNum(c.occupancy)}</b> / ${fmtNum(c.capacity)} · ${t("camps.free", { n: fmtNum(c.free_places) })}</div>
    <div class="progress"><span style="width:${pct}%;background:${color}"></span></div></div>`;
}

/* ================================================================ SOS */
async function loadSos() {
  try {
    const res = await api(`/api/sos?status=${reliefState.filter}`);
    reliefState.sos = res.sos;
    reliefState.counts = res.counts;
  } catch (err) { return; }
  renderSosTable();
  renderSosLayer();
}

function sosAge(iso) { return relTime(iso); }

function renderSosTable() {
  if (!$("#sos-dialog").open) return;
  const c = reliefState.counts;
  $("#sos-counts").innerHTML = ["open", "acknowledged", "dispatched", "resolved", "cancelled"].map((s) =>
    `<span class="sos-count ${s}"><b>${c[s] || 0}</b> ${t(`sos.st.${s}`)}</span>`).join("");
  const canEdit = FG.can("operator");
  $("#sos-table").innerHTML = reliefState.sos.length ? reliefState.sos.map((s) => `
    <tr data-sos="${s.id}" class="${s.status === "open" && s.triage.priority === "critical" ? "warn-row" : ""}">
      <td><span class="prio ${s.triage.priority}" title="${esc(s.triage.reasons.join("\n"))}">${t(`sos.p.${s.triage.priority}`)} · ${s.triage.score}</span></td>
      <td><b>${esc(s.reference)}</b><div class="muted small">${sosAge(s.created_at)} · ${t("sos.peopleN", { n: s.people })}${s.vulnerable ? " · ⚠ " + t("sos.vuln") : ""}</div>
        ${s.message ? `<div class="small sos-msg">${esc(s.message)}</div>` : ""}</td>
      <td class="needs-cell">${s.needs.map((n) => `<span title="${esc(needLabel(n))}">${NEED_ICONS[n] || ""} ${esc(needLabel(n))}</span>`).join("<br>")}</td>
      <td>${esc(s.name || "–")}${s.phone ? `<div><a href="tel:${esc(s.phone.replace(/[^+\d]/g, ""))}">${esc(s.phone)}</a></div>` : ""}</td>
      <td>${s.nearest_camp ? `${esc(s.nearest_camp.name)}<div class="muted small">${fmtNum(s.nearest_camp.distance_km, 1)} km ${s.nearest_camp.compass}</div>` : "–"}</td>
      <td><span class="sos-status ${s.status}">${t(`sos.st.${s.status}`)}</span>${s.assigned_to ? `<div class="muted small">${esc(s.assigned_to)}</div>` : ""}</td>
      <td class="row-actions"><button class="btn ghost small" data-act="map">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="7" class="muted">${t("sos.none")}</td></tr>`;
}

function renderSosLayer() {
  if (!state.map) return;
  if (!reliefState.layer) reliefState.layer = L.layerGroup().addTo(state.map);
  reliefState.layer.clearLayers();
  const active = reliefState.filter === "active" ? reliefState.sos : reliefState.sos.filter((s) => ["open", "acknowledged", "dispatched"].includes(s.status));
  for (const s of active) {
    const marker = L.marker([s.lat, s.lon], {
      icon: L.divIcon({ className: "", html: `<div class="sos-pin ${s.triage.priority} ${s.status}">SOS</div>`, iconSize: [34, 20], iconAnchor: [17, 10] }),
      zIndexOffset: 1000, title: s.reference,
    });
    marker.bindTooltip(`${esc(s.reference)} · ${t(`sos.p.${s.triage.priority}`)} · ${esc(s.needs.map(needLabel).join(", "))}`, { className: "map-label", direction: "top" });
    marker.on("click", (e) => { L.DomEvent.stopPropagation(e); FG.can("operator") ? openSosEdit(s) : openSosDialog(); });
    reliefState.layer.addLayer(marker);
  }
  applySosLayerToggle();
}

function applySosLayerToggle() {
  if (!state.map || !reliefState.layer) return;
  const on = $("#layer-sos").checked;
  if (on && !state.map.hasLayer(reliefState.layer)) reliefState.layer.addTo(state.map);
  if (!on && state.map.hasLayer(reliefState.layer)) reliefState.layer.remove();
}

function openSosDialog() {
  openDialog("#sos-dialog");
  renderSosTable();
  loadSos();
}

function onSosTableClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-sos]");
  if (!act || !row) return;
  const s = reliefState.sos.find((x) => x.id === Number(row.dataset.sos));
  if (act === "edit") openSosEdit(s);
  if (act === "map") showOnMap(s.lat, s.lon, 16, "#sos-dialog");
}

function showOnMap(lat, lon, zoom, closeDialog) {
  if (closeDialog) $(closeDialog).close();
  if (!state.map) return;
  state.map.setView([lat, lon], zoom);
  $(".map-card").scrollIntoView({ behavior: "smooth", block: "center" });
}

const NEXT_STATUS = {
  open: ["acknowledged", "dispatched", "resolved", "cancelled"],
  acknowledged: ["dispatched", "resolved", "open", "cancelled"],
  dispatched: ["resolved", "acknowledged", "cancelled"],
  resolved: ["open"], cancelled: ["open"],
};

function openSosEdit(s) {
  reliefState.editing = s;
  const form = $("#sos-edit-form");
  form.reset();
  form.elements.assigned_to.value = s.assigned_to || "";
  form.elements.public_note.value = s.public_note || "";
  form.elements.notes.value = s.notes || "";
  form.dataset.status = s.status;
  $("#sos-edit-title").textContent = `${s.reference} · ${t(`sos.st.${s.status}`)}`;
  $("#sos-edit-info").innerHTML = `
    <div class="sos-info">
      <div><span class="prio ${s.triage.priority}">${t(`sos.p.${s.triage.priority}`)} · ${s.triage.score}</span>
        <span class="muted small">${sosAge(s.created_at)} · ${esc(s.source === "public" ? t("sos.fromPublic") : t("sos.fromStaff"))}</span></div>
      <div><b>${t("sos.peopleN", { n: s.people })}</b>${s.vulnerable ? ` · ⚠ ${t("sos.vuln")}` : ""} · ${s.needs.map((n) => `${NEED_ICONS[n] || ""} ${esc(needLabel(n))}`).join(", ")}</div>
      ${s.message ? `<div class="sos-msg">“${esc(s.message)}”</div>` : ""}
      <div>${esc(s.name || "")} ${s.phone ? `<a class="btn small" href="tel:${esc(s.phone.replace(/[^+\d]/g, ""))}">📞 ${esc(s.phone)}</a>` : ""}</div>
      <div class="muted small">${s.lat.toFixed(5)}, ${s.lon.toFixed(5)}${s.accuracy_m ? ` (±${fmtNum(s.accuracy_m)} m)` : ""} ·
        <a href="https://www.openstreetmap.org/?mlat=${s.lat}&mlon=${s.lon}#map=17/${s.lat}/${s.lon}" target="_blank" rel="noopener">OSM</a>
        ${s.nearest_camp ? ` · ${t("sos.nearest")}: ${esc(s.nearest_camp.name)} (${fmtNum(s.nearest_camp.distance_km, 1)} km ${s.nearest_camp.compass})` : ""}</div>
      <details class="small"><summary>${t("sos.why")}</summary><ul>${s.triage.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></details>
    </div>`;
  renderStatusButtons(s.status);
  openDialog("#sos-edit-dialog");
}

function renderStatusButtons(current) {
  const form = $("#sos-edit-form");
  $("#sos-status-buttons").innerHTML = `<span class="small muted">${t("sos.setStatus")}</span>` +
    [current, ...NEXT_STATUS[current]].map((st) =>
      `<button type="button" class="btn small ${form.dataset.status === st ? "primary" : "ghost"}" data-status="${st}">${t(`sos.st.${st}`)}</button>`).join("");
}

async function saveSosEdit(e) {
  e.preventDefault();
  const s = reliefState.editing;
  const form = e.target;
  const body = {
    assigned_to: form.elements.assigned_to.value, public_note: form.elements.public_note.value, notes: form.elements.notes.value,
  };
  if (form.dataset.status !== s.status) body.status = form.dataset.status;
  if (body.status === "dispatched" && !body.assigned_to.trim()) {
    formError(form, t("sos.needTeam")); return;
  }
  try {
    await api(`/api/sos/${s.id}`, { method: "PATCH", body });
    $("#sos-edit-dialog").close();
    toast(t("sos.saved", { ref: s.reference }), "success");
    loadSos();
    loadStatus();
  } catch (err) { formError(form, err.message); }
}

function openSosLog() {
  const form = $("#sos-log-form");
  form.reset();
  $("#sos-log-needs").innerHTML = Object.keys(reliefMeta.needs).map((k) =>
    `<label class="check"><input type="checkbox" name="need" value="${k}"> ${NEED_ICONS[k] || ""} ${esc(needLabel(k))}</label>`).join("");
  const loc = state.locations.find((l) => l.id === state.selectedId);
  const c = state.map ? state.map.getCenter() : loc ? { lat: loc.lat, lng: loc.lon } : null;
  if (c) { form.elements.lat.value = c.lat.toFixed(5); form.elements.lon.value = c.lng.toFixed(5); }
  openDialog("#sos-log-dialog");
}

function pickOnMap(dialogId, onPick) {
  if (!state.map) return;
  $(dialogId).close();
  toast(t("sos.pickHint"), "info", 6000);
  $(".map-card").scrollIntoView({ behavior: "smooth", block: "center" });
  const previous = FG.mapClickHandler;
  FG.mapClickHandler = (latlng) => {
    FG.mapClickHandler = previous;
    onPick(latlng);
    openDialog(dialogId);
    return true;
  };
}

async function saveSosLog(e) {
  e.preventDefault();
  const form = e.target;
  const body = {
    lat: form.elements.lat.value, lon: form.elements.lon.value, people: form.elements.people.value,
    phone: form.elements.phone.value, name: form.elements.name.value, message: form.elements.message.value,
    vulnerable: form.elements.vulnerable.checked,
    needs: [...form.querySelectorAll("input[name=need]:checked")].map((i) => i.value),
  };
  try {
    const res = await api("/api/sos", { method: "POST", body });
    $("#sos-log-dialog").close();
    toast(t("sos.logged", { ref: res.reference }), "success");
    loadSos();
    loadStatus();
  } catch (err) { formError(form, err.message); }
}

function onStatusForSos(status) {
  const badge = $("#sos-badge");
  badge.hidden = !status.open_sos;
  badge.textContent = status.open_sos > 99 ? "99+" : status.open_sos;
  $("#sos-btn").classList.toggle("alarm", status.open_sos > 0);
  $("#sos-btn").title = t("sos.badgeTitle", { open: status.open_sos, active: status.active_sos });
  if (reliefState.lastOpen != null && status.open_sos > reliefState.lastOpen) {
    const n = status.open_sos - reliefState.lastOpen;
    toast(t("sos.new", { n }), "error", 9000);
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("FloodGuard AI · SOS", { body: t("sos.new", { n }), tag: "fg-sos" });
    }
  }
  if (reliefState.lastOpen !== status.open_sos || $("#sos-dialog").open) loadSos();
  reliefState.lastOpen = status.open_sos;
}

/* ================================================================ emergency alerts */
function renderEmergencyBanner(alerts) {
  reliefState.emergencies = alerts || [];
  const banner = $("#emergency-banner");
  banner.hidden = !reliefState.emergencies.length;
  banner.innerHTML = reliefState.emergencies.map((a) => {
    const lv = levelInfo(a.severity);
    return `<div class="em-item" style="--em:${lv.color}">
      <div class="em-main"><b>${esc(t(`em.level.${a.severity}`) || lv.label)}: ${esc(a.title)}</b>
        <span>${esc(a.message)}</span>
        <span class="muted small">${a.area ? esc(t("em.areaText", { km: a.area.radius_km, place: a.area.label || `${a.area.lat}, ${a.area.lon}` })) + " · " : ""}${t("em.until", { time: new Date(a.expires_at).toLocaleString(locale(), { hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" }) })}</span></div>
      ${FG.can("operator") ? `<button class="btn small ghost" data-end="${a.id}">${t("em.end")}</button>` : ""}
    </div>`;
  }).join("");
}

async function endEmergency(id) {
  const alert = reliefState.emergencies.find((a) => a.id === id) || {};
  if (!confirm(t("em.endConfirm", { title: alert.title || "" }))) return;
  const allClear = alert.severity !== "all_clear" && confirm(t("em.allClearConfirm"));
  try {
    await api(`/api/emergency/${id}/end`, { method: "POST", body: { all_clear: allClear } });
    toast(t("em.ended"), "success");
    loadStatus();
    if ($("#emergency-dialog").open) loadEmergencyList();
  } catch (err) { toast(err.message, "error"); }
}

function openEmergency() {
  const form = $("#emergency-form");
  form.reset();
  $("#em-severity").innerHTML = Object.entries(reliefMeta.levels).filter(([k]) => k !== "all_clear").map(([k, v], i) =>
    `<label class="sev" style="--em:${v.color}"><input type="radio" name="severity" value="${k}" ${i === 1 ? "checked" : ""}> ${esc(t(`em.level.${k}`) || v.label)}</label>`).join("");
  updateEmergencyArea();
  updateEmergencyPreview();
  openDialog("#emergency-dialog");
  loadEmergencyList();
}

function updateEmergencyArea() {
  const form = $("#emergency-form");
  const mode = form.elements.area_mode.value;
  form.elements.radius_km.disabled = mode === "all";
  if (mode === "place") {
    const loc = state.locations.find((l) => l.id === state.selectedId);
    if (loc) {
      form.elements.lat.value = loc.lat; form.elements.lon.value = loc.lon; form.elements.area_label.value = loc.name;
    } else { form.elements.area_mode.value = "all"; }
  } else if (mode === "all") {
    form.elements.lat.value = ""; form.elements.lon.value = ""; form.elements.area_label.value = "";
  } else if (mode === "point" && !form.elements.lat.value) {
    pickOnMap("#emergency-dialog", (ll) => {
      form.elements.lat.value = ll.lat.toFixed(5); form.elements.lon.value = ll.lng.toFixed(5);
      form.elements.area_label.value = `${ll.lat.toFixed(4)}, ${ll.lng.toFixed(4)}`;
      updateEmergencyArea(); updateEmergencyPreview();
    });
  }
  $("#em-area-text").textContent = form.elements.area_mode.value === "all" || !form.elements.lat.value ? t("em.allText")
    : t("em.areaText", { km: form.elements.radius_km.value, place: form.elements.area_label.value });
}

function updateEmergencyPreview() {
  const form = $("#emergency-form");
  const sev = form.elements.severity?.value || "warning";
  const lv = levelInfo(sev);
  $("#em-preview").style.setProperty("--em", lv.color);
  $("#em-preview").innerHTML = `<div class="muted small">${t("em.preview")}</div>
    <b>${esc((lv.label || sev).toUpperCase())}: ${esc(form.elements.title.value || "…")}</b>
    <div>${esc(form.elements.message.value || "…")}</div>`;
}

async function sendEmergency(e) {
  e.preventDefault();
  const form = e.target;
  const f = form.elements;
  const body = {
    severity: f.severity.value, title: f.title.value, message: f.message.value, expires_hours: Number(f.expires_hours.value),
    channels: ["telegram", "email", "sms"].filter((c) => f[`ch_${c}`].checked),
  };
  if (f.area_mode.value !== "all" && f.lat.value) Object.assign(body, { lat: f.lat.value, lon: f.lon.value, radius_km: f.radius_km.value, area_label: f.area_label.value });
  if (!confirm(t("em.confirm", { title: body.title }))) return;
  try {
    await api("/api/emergency", { method: "POST", body });
    toast(t("em.sent"), "success", 6000);
    form.reset();
    loadStatus();
    loadEmergencyList();
  } catch (err) { formError(form, err.message); }
}

async function loadEmergencyList() {
  try {
    const res = await api("/api/emergency");
    $("#emergency-list").innerHTML = res.alerts.length ? res.alerts.map((a) => {
      const lv = levelInfo(a.severity);
      return `<div class="em-row" style="--em:${lv.color}">
        <div><b>${esc(t(`em.level.${a.severity}`) || lv.label)}: ${esc(a.title)}</b> ${a.active ? `<span class="chip low">${t("em.active")}</span>` : `<span class="chip">${t("em.over")}</span>`}
          <div class="small">${esc(a.message)}</div>
          <div class="muted small">${new Date(a.created_at).toLocaleString(locale())} · ${esc(a.created_by || "")} · ${a.area ? esc(t("em.areaText", { km: a.area.radius_km, place: a.area.label || "" })) : t("em.allText")} · ${t("em.delivered", { n: a.delivered })}</div></div>
        ${a.active ? `<button class="btn small ghost" data-end="${a.id}">${t("em.end")}</button>` : ""}
      </div>`;
    }).join("") : `<p class="muted small">${t("em.none")}</p>`;
  } catch (err) { $("#emergency-list").textContent = err.message; }
}

/* ================================================================ camps & supplies */
async function openCamps() {
  openDialog("#camps-dialog");
  $("#camps-table").innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  await loadCamps();
}

async function loadCamps() {
  try { reliefState.camps = await api("/api/camps"); } catch (err) { toast(err.message, "error"); return; }
  renderCamps();
}

function renderCamps() {
  const d = reliefState.camps;
  if (!d || !$("#camps-dialog").open) return;
  const s = d.summary;
  $("#camps-kpis").innerHTML = `
    <div class="kpi"><div class="k-label">${t("camps.open")}</div><div class="k-value">${s.open} <small>/ ${s.camps}</small></div></div>
    <div class="kpi"><div class="k-label">${t("camps.sheltered")}</div><div class="k-value">${fmtNum(s.occupancy)}</div>
      <div class="k-sub">${s.capacity ? t("camps.ofCapacity", { pct: Math.round(100 * s.occupancy / s.capacity), cap: fmtNum(s.capacity) }) : ""}</div></div>
    <div class="kpi"><div class="k-label">${t("camps.freePlaces")}</div><div class="k-value">${fmtNum(Math.max(0, s.capacity - s.occupancy))}</div></div>
    <div class="kpi"><div class="k-label">${t("camps.shortCamps")}</div><div class="k-value" style="color:${s.short ? "var(--severe)" : "inherit"}">${s.short}</div></div>`;
  $("#camps-table").innerHTML = d.camps.length ? d.camps.map((c) => `
    <tr data-camp="${c.id}">
      <td><b>${esc(c.name)}</b> ${campStateChip(c.state)}<div class="muted small">${esc(c.contact || "")}${c.updated_at ? ` · ${t("camps.updatedAgo", { ago: relTime(c.updated_at) })}` : ""}</div></td>
      <td style="min-width:170px">${occupancyBar(c)}</td>
      <td class="small">${c.facilities.map((f) => esc(facilityLabel(f))).join(", ") || "–"}</td>
      <td class="small">${c.short_items.length ? `<span style="color:var(--severe)">${esc(c.short_items.join(", "))}</span>` : c.resources.length ? "–" : `<span class="muted">${t("camps.noStock")}</span>`}</td>
      <td class="row-actions"><button class="btn small" data-act="res">${t("camps.supplies")}</button>
        <button class="btn ghost small" data-act="map">${t("zone.show")}</button></td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("shelter.none")} ${t("shelter.addHint")}</td></tr>`;
  $("#totals-table").innerHTML = d.totals.length ? d.totals.map((r) => `
    <tr><td>${esc(r.item)} <span class="muted small">${esc(categoryLabel(r.category))}</span></td>
      <td class="num">${fmtNum(r.quantity, 1)} ${esc(r.unit)}</td><td class="num">${r.camps}</td>
      <td class="small">${r.short_camps.length ? `<span style="color:var(--severe)">${esc(r.short_camps.join(", "))}</span>` : "–"}</td></tr>`).join("")
    : `<tr><td colspan="4" class="muted">${t("camps.noStock")}</td></tr>`;
}

function onCampsClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-camp]");
  if (!act || !row) return;
  const camp = reliefState.camps.camps.find((c) => c.id === Number(row.dataset.camp));
  if (act === "res") openResources(camp.id);
  if (act === "map") showOnMap(camp.lat, camp.lon, 15, "#camps-dialog");
}

async function openResources(shelterId) {
  try { reliefState.camp = await api(`/api/shelters/${shelterId}/resources`); } catch (err) { toast(err.message, "error"); return; }
  $("#res-add-form").reset();
  $("#res-category").innerHTML = Object.keys(reliefMeta.categories).map((k) => `<option value="${k}">${esc(categoryLabel(k))}</option>`).join("");
  $("#res-presets").innerHTML = reliefMeta.presets.map((p) => `<option value="${esc(p.item)}">`).join("");
  renderResources();
  openDialog("#resources-dialog");
}

function renderResources() {
  const c = reliefState.camp;
  const canEdit = FG.can("operator");
  $("#res-title").textContent = c.name;
  $("#res-head").innerHTML = `<div class="row">${campStateChip(c.state)} <span class="muted small">${esc([c.address, c.contact].filter(Boolean).join(" · "))}</span></div>
    <div style="margin-top:8px">${occupancyBar(c)}</div>
    ${c.facilities.length ? `<div class="tags" style="margin-top:8px">${c.facilities.map((f) => `<span class="chip">${esc(facilityLabel(f))}</span>`).join("")}</div>` : ""}`;
  $("#occupancy-form").elements.occupancy.value = c.occupancy || 0;
  $("#res-table").innerHTML = c.resources.length ? c.resources.map((r) => `
    <tr data-res="${r.id}" class="${r.status === "out" ? "warn-row" : ""}">
      <td><b>${esc(r.item)}</b> <span class="muted small">${esc(categoryLabel(r.category))}</span>${r.notes ? `<div class="muted small">${esc(r.notes)}</div>` : ""}</td>
      <td class="num nowrap">${canEdit ? `<button class="qty-btn" data-delta="-1" title="−">−</button>` : ""}
        <b>${fmtNum(r.quantity, 2)}</b> ${esc(r.unit)}
        ${canEdit ? `<button class="qty-btn" data-delta="1" title="+">+</button>` : ""}</td>
      <td class="num">${r.min_level ? fmtNum(r.min_level, 2) : "–"}</td>
      <td>${stockChip(r.status)}</td>
      <td class="muted small">${relTime(r.updated_at)}${r.updated_by ? ` · ${esc(r.updated_by)}` : ""}</td>
      <td class="row-actions">${canEdit ? `<button class="btn ghost small" data-act="set">${t("camps.set")}</button>
        <button class="btn ghost small danger" data-act="del">${t("action.delete")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="6" class="muted">${t("camps.noStock")}</td></tr>`;
}

async function refreshCamp() {
  reliefState.camp = await api(`/api/shelters/${reliefState.camp.id}/resources`);
  renderResources();
  if ($("#camps-dialog").open) loadCamps();
}

async function onResourceClick(e) {
  const row = e.target.closest("[data-res]");
  if (!row) return;
  const r = reliefState.camp.resources.find((x) => x.id === Number(row.dataset.res));
  try {
    const deltaBtn = e.target.closest("[data-delta]");
    if (deltaBtn) {
      const step = Number(prompt(t("camps.adjustPrompt", { item: r.item, unit: r.unit }), "10"));
      if (!step) return;
      await api(`/api/resources/${r.id}/adjust`, { method: "POST", body: { delta: step * Number(deltaBtn.dataset.delta) } });
    } else if (e.target.closest("[data-act=set]")) {
      const value = prompt(t("camps.setPrompt", { item: r.item, unit: r.unit }), r.quantity);
      if (value == null || value === "") return;
      const minimum = prompt(t("camps.minPrompt", { item: r.item, unit: r.unit }), r.min_level);
      await api(`/api/resources/${r.id}`, { method: "PUT", body: { ...r, quantity: value, min_level: minimum ?? r.min_level } });
    } else if (e.target.closest("[data-act=del]")) {
      if (!confirm(t("camps.delConfirm", { item: r.item }))) return;
      await api(`/api/resources/${r.id}`, { method: "DELETE" });
    } else return;
    await refreshCamp();
  } catch (err) { toast(err.message, "error"); }
}

function onPresetPick(e) {
  const p = reliefMeta.presets.find((x) => x.item.toLowerCase() === e.target.value.trim().toLowerCase());
  if (!p) return;
  const form = $("#res-add-form");
  form.elements.category.value = p.category;
  form.elements.unit.value = p.unit;
  if (!form.elements.min_level.value) form.elements.min_level.value = Math.ceil(p.per_100 * Math.max(1, (reliefState.camp.capacity || 100) / 100));
}

async function addResource(e) {
  e.preventDefault();
  const form = e.target;
  try {
    await api(`/api/shelters/${reliefState.camp.id}/resources`, { method: "POST", body: Object.fromEntries(new FormData(form)) });
    form.reset();
    await refreshCamp();
  } catch (err) { formError(form, err.message); }
}

async function addKit() {
  const c = reliefState.camp;
  const have = new Set(c.resources.map((r) => r.item.toLowerCase()));
  const scale = Math.max(1, (c.capacity || 100) / 100);
  const items = reliefMeta.presets.filter((p) => !have.has(p.item.toLowerCase()))
    .map((p) => ({ item: p.item, category: p.category, unit: p.unit, quantity: 0, min_level: Math.ceil(p.per_100 * scale) }));
  if (!items.length) { toast(t("camps.kitHave")); return; }
  if (!confirm(t("camps.kitConfirm", { n: items.length }))) return;
  try {
    await api(`/api/shelters/${c.id}/resources`, { method: "POST", body: { items } });
    toast(t("camps.kitAdded", { n: items.length }), "success");
    await refreshCamp();
  } catch (err) { toast(err.message, "error"); }
}

async function saveOccupancy(e) {
  e.preventDefault();
  try {
    reliefState.camp = await api(`/api/shelters/${reliefState.camp.id}/occupancy`, {
      method: "POST", body: { occupancy: Number(e.target.elements.occupancy.value || 0) },
    });
    renderResources();
    toast(t("camps.occSaved"), "success");
    if ($("#camps-dialog").open) loadCamps();
    if (state.selectedId) loadAnalysis({ quiet: true });
  } catch (err) { toast(err.message, "error"); }
}

/* ================================================================ locate camp */
function locateCamp() {
  const fallback = () => {
    const c = state.map?.getCenter();
    if (c) findCamps(c.lat, c.lng, t("locate.fromMap"));
  };
  if (!navigator.geolocation) { fallback(); return; }
  toast(t("locate.finding"), "info", 4000);
  navigator.geolocation.getCurrentPosition(
    (pos) => findCamps(pos.coords.latitude, pos.coords.longitude, t("locate.fromGps", { m: Math.round(pos.coords.accuracy) })),
    () => { toast(t("locate.denied"), "info", 6000); fallback(); },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 });
}

async function findCamps(lat, lon, fromText) {
  let res;
  try { res = await api(`/api/camps/near?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}`); } catch (err) { toast(err.message, "error"); return; }
  $("#locate-from").textContent = `${fromText} · ${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  const camps = res.camps;
  $("#locate-list").innerHTML = camps.length ? camps.map((c, i) => `
    <div class="locate-camp" data-camp="${c.id}">
      <span class="shelter-rank">${i + 1}</span>
      <div class="shelter-main">
        <div class="shelter-name">${esc(c.name)} ${campStateChip(c.state)}</div>
        <div class="muted small">${t("shelter.distance", { km: fmtNum(c.distance_km, 1), dir: c.compass, min: c.walk_minutes })}${c.contact ? ` · ${esc(c.contact)}` : ""}</div>
        ${occupancyBar(c)}
        <div class="tags">${Object.entries(c.supply_status).map(([cat, st]) => `<span class="tag ${st}">${esc(categoryLabel(cat))}</span>`).join("")}</div>
      </div>
      <div class="locate-actions">
        <a class="btn small primary" href="${esc(c.directions_url)}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
        <button class="btn small ghost" data-act="res">${t("camps.supplies")}</button>
        <button class="btn small ghost" data-act="map">${t("zone.show")}</button>
      </div>
    </div>`).join("") : `<p>${t("locate.none")}</p>`;
  drawLocate(lat, lon, camps[0]);
  openDialog("#locate-dialog");
}

function drawLocate(lat, lon, camp) {
  if (!state.map) return;
  reliefState.locateLayer?.remove();
  const group = L.layerGroup();
  L.marker([lat, lon], { icon: L.divIcon({ className: "", html: '<div class="you-dot"></div>', iconSize: [18, 18], iconAnchor: [9, 9] }) })
    .bindTooltip(t("locate.you"), { className: "map-label", permanent: true, direction: "right", offset: [10, 0] }).addTo(group);
  if (camp) {
    L.polyline([[lat, lon], [camp.lat, camp.lon]], { color: cssVar("--low"), weight: 3, dashArray: "6 6" }).addTo(group);
    state.map.fitBounds([[lat, lon], [camp.lat, camp.lon]], { padding: [40, 40], maxZoom: 15 });
  } else state.map.setView([lat, lon], 13);
  reliefState.locateLayer = group.addTo(state.map);
}

function onLocateClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-camp]");
  if (!act || !row) return;
  const id = Number(row.dataset.camp);
  if (act === "res") openResources(id);
  if (act === "map") {
    const c = zoneState.shelters.find((s) => s.id === id);
    if (c) showOnMap(c.lat, c.lon, 16, "#locate-dialog");
  }
}

/* ================================================================ hooks */
FG.on("status", (status) => {
  onStatusForSos(status);
  renderEmergencyBanner(status.emergencies);
});
FG.on("select", () => setTimeout(renderSosLayer, 0));
FG.on("lang", () => {
  renderSosTable(); renderCamps(); renderEmergencyBanner(reliefState.emergencies);
  if ($("#resources-dialog").open) renderResources();
});

FG.on("boot", async () => {
  try { reliefMeta = await api("/api/relief/meta"); } catch (err) { /* older server or signed out */ }
  $("#sos-btn").addEventListener("click", openSosDialog);
  $("#emergency-btn").addEventListener("click", openEmergency);
  $("#sos-filter").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    if (!b) return;
    reliefState.filter = b.dataset.filter;
    $$("#sos-filter button").forEach((x) => x.classList.toggle("on", x === b));
    loadSos();
  });
  $("#sos-table").addEventListener("click", onSosTableClick);
  $("#sos-log-btn").addEventListener("click", openSosLog);
  $("#sos-log-form").addEventListener("submit", saveSosLog);
  $("#sos-log-pick").addEventListener("click", () => pickOnMap("#sos-log-dialog", (ll) => {
    const f = $("#sos-log-form").elements; f.lat.value = ll.lat.toFixed(5); f.lon.value = ll.lng.toFixed(5);
  }));
  $("#sos-edit-form").addEventListener("submit", saveSosEdit);
  $("#sos-status-buttons").addEventListener("click", (e) => {
    const b = e.target.closest("[data-status]");
    if (!b) return;
    $("#sos-edit-form").dataset.status = b.dataset.status;
    renderStatusButtons(reliefState.editing.status);
  });
  $("#sos-show-map").addEventListener("click", () => {
    const s = reliefState.editing;
    $("#sos-dialog").open && $("#sos-dialog").close();
    showOnMap(s.lat, s.lon, 16, "#sos-edit-dialog");
  });
  $("#layer-sos").addEventListener("change", applySosLayerToggle);
  $("#emergency-banner").addEventListener("click", (e) => { const b = e.target.closest("[data-end]"); if (b) endEmergency(Number(b.dataset.end)); });
  $("#emergency-list").addEventListener("click", (e) => { const b = e.target.closest("[data-end]"); if (b) endEmergency(Number(b.dataset.end)); });
  $("#emergency-form").addEventListener("submit", sendEmergency);
  $("#emergency-form").addEventListener("input", updateEmergencyPreview);
  $("#emergency-form").elements.area_mode.addEventListener("change", () => {
    const f = $("#emergency-form").elements; f.lat.value = ""; updateEmergencyArea();
  });
  $("#emergency-form").elements.radius_km.addEventListener("input", updateEmergencyArea);
  $("#camps-overview").addEventListener("click", openCamps);
  $("#camps-table").addEventListener("click", onCampsClick);
  $("#res-table").addEventListener("click", onResourceClick);
  $("#res-add-form").addEventListener("submit", addResource);
  $("#res-add-form").querySelector("[name=item]").addEventListener("change", onPresetPick);
  $("#res-kit").addEventListener("click", addKit);
  $("#occupancy-form").addEventListener("submit", saveOccupancy);
  $("#locate-camp-btn").addEventListener("click", locateCamp);
  $("#locate-list").addEventListener("click", onLocateClick);
  $("#shelter-list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-supplies]");
    if (b) openResources(Number(b.dataset.supplies));
  });
  MENU_ACTIONS.camps = openCamps;
  MENU_ACTIONS.publicSos = () => {
    const url = `${location.origin}/sos`;
    window.open(url, "_blank", "noopener");
    navigator.clipboard?.writeText(url).then(() => toast(t("sos.linkCopied", { url }), "success", 6000)).catch(() => {});
  };
  if (state.status) { onStatusForSos(state.status); renderEmergencyBanner(state.status.emergencies); }
});
'''


# ============================================================================
# EMBEDDED FILE TABLES
# ============================================================================

TEMPLATES = {
    "index.html": INDEX_HTML,
    "login.html": LOGIN_HTML,
    "print.html": PRINT_HTML,
    "sos.html": SOS_HTML,
}
STATIC = {
    "app.css": APP_CSS,
    "i18n.js": I18N_JS,
    "app.js": APP_JS,
    "admin.js": ADMIN_JS,
    "zones.js": ZONES_JS,
    "ml.js": ML_JS,
    "relief.js": RELIEF_JS,
}


# ============================================================================
# WEB SERVER + REST API
# ============================================================================

HOST = os.environ.get("FLOODGUARD_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLOODGUARD_PORT", "8077"))
MAX_LOCATIONS = 50
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ACTIVE_SOS = 5000          # flood guard for the public SOS form


def render_page(name: str, **context):
    return render_template_string(TEMPLATES[name], **context)


def create_app(start_background: bool = True, data_dir: Path | None = None, fetcher=None) -> Flask:
    data_dir = Path(data_dir or DATA_DIR)
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    settings = Settings(data_dir / "settings.json")
    store = Store(data_dir / "floodguard.db")
    auth = AuthManager(store)
    auth.init_app(app, data_dir / "secret.key")
    telegram = TelegramNotifier(settings, store)
    dispatcher = AlertDispatcher([TelegramChannel(settings, telegram), EmailChannel(settings), SmsChannel(settings)])
    models = ModelManager(data_dir / "models", river_series, rain_history)
    service = FloodService(store, settings, dispatcher, models, fetcher=fetcher)
    telegram.status_provider = service.status_text
    app.config.update(SETTINGS=settings, STORE=store, SERVICE=service, AUTH=auth,
                      NOTIFIER=telegram, DISPATCHER=dispatcher, MODELS=models)
    started = time.time()
    sos_limiter = LoginLimiter(limit=3, window=600)    # 3 SOS per device/IP every 10 minutes

    if start_background:
        telegram.start()
        dispatcher.start()
        service.start()

    # ---- embedded static files (single-file build) -------------------------
    @app.get("/static/<path:filename>", endpoint="static")
    def static_file(filename):
        if filename not in STATIC:
            return Response("Not found", status=404)
        kind = "text/css" if filename.endswith(".css") else "application/javascript"
        return Response(STATIC[filename], mimetype=kind, headers={"Cache-Control": "no-cache"})

    # ---- helpers ----------------------------------------------------------
    def error(message: str, status: int = 400):
        return jsonify({"error": message}), status

    def body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def coords(lat, lon):
        try:
            lat, lon = float(lat), float(lon)
        except (TypeError, ValueError):
            return None
        if math.isnan(lat) or math.isnan(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return lat, lon

    def location_or_404(location_id: int):
        loc = store.get_location(location_id)
        if loc is None:
            return None, error("Location not found.", 404)
        return loc, None

    def lang() -> str:
        value = request.args.get("lang", "en")
        return value if value in LANGUAGES else "en"

    def localize(analysis: dict) -> dict:
        language = lang()
        if language == "en":
            return analysis
        return {**analysis, "actions": localized_actions(analysis["level"], language)}

    def username() -> str | None:
        user = auth.current_user()
        return user["username"] if user else None

    @app.errorhandler(DataSourceError)
    def data_error(exc):
        return error(f"Weather data unavailable: {exc}", 502)

    @app.errorhandler(AuthError)
    def auth_error(exc):
        return error(str(exc), exc.status)

    @app.errorhandler(ReliefError)
    def relief_error(exc):
        return error(str(exc))

    @app.errorhandler(ZoneError)
    def zone_error(exc):
        return error(str(exc))

    @app.errorhandler(404)
    def not_found(_):
        if request.path.startswith("/api/"):
            return error("Not found.", 404)
        return redirect("/")

    @app.errorhandler(413)
    def too_large(_):
        return error(f"File too large (maximum {MAX_UPLOAD_BYTES // 1024 // 1024} MB).", 413)

    @app.errorhandler(500)
    def server_error(_):
        return error("Something went wrong on the server. Check the console for details.", 500)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    # =====================================================================
    # Pages
    # =====================================================================
    @app.get("/")
    @auth.page
    def index():
        return render_page("index.html", version=__version__)

    @app.get("/login")
    def login_page():
        if auth.needs_setup():
            return redirect("/setup")
        if auth.current_user():
            return redirect("/")
        return render_page("login.html", version=__version__, setup=False)

    @app.get("/setup")
    def setup_page():
        if not auth.needs_setup():
            return redirect("/login")
        return render_page("login.html", version=__version__, setup=True)

    @app.get("/sos")
    def sos_page():
        # Public on purpose: people in a flood have no account. Admins can switch it off.
        if not settings.get("public_sos_enabled"):
            return redirect("/login")
        return render_page("sos.html", version=__version__)

    @app.get("/print/<int:location_id>")
    @auth.page
    def print_page(location_id):
        if store.get_location(location_id) is None:
            return redirect("/")
        return render_page("print.html", version=__version__, location_id=location_id)

    # =====================================================================
    # Authentication
    # =====================================================================
    @app.post("/api/auth/setup")
    def auth_setup():
        if not auth.needs_setup():
            return error("Setup is already complete. Please sign in.", 409)
        data = body()
        if data.get("password") != data.get("confirm"):
            return error("The two passwords do not match.")
        user = auth.create_user(data.get("username"), data.get("password"), "admin")
        auth.login(user)
        auth.audit("setup", "created the first administrator", username=user["username"])
        return jsonify({"user": auth.public_user(user)}), 201

    @app.post("/api/auth/login")
    def auth_login():
        data = body()
        user = auth.authenticate(data.get("username"), data.get("password"), request.remote_addr or "")
        auth.login(user)
        auth.audit("login", "", username=user["username"])
        return jsonify({"user": auth.public_user(user)})

    @app.post("/api/auth/logout")
    def auth_logout():
        name = username()
        if name:
            auth.audit("logout", "", username=name)
        auth.logout()
        return jsonify({"ok": True})

    @app.get("/api/auth/me")
    @auth.require("viewer")
    def auth_me():
        return jsonify({"user": auth.public_user(auth.current_user()), "roles": ROLE_LABELS})

    @app.post("/api/auth/password")
    @auth.require("viewer")
    def auth_password():
        data = body()
        if data.get("new_password") != data.get("confirm"):
            return error("The two new passwords do not match.")
        user = auth.current_user()
        auth.change_password(user["id"], data.get("old_password"), data.get("new_password"))
        auth.refresh_session()
        auth.audit("password_changed", "own password")
        return jsonify({"ok": True})

    # ---- user management (admin) ----
    @app.get("/api/users")
    @auth.require("admin")
    def users_list():
        return jsonify([auth.public_user(u) for u in store.list_users()])

    @app.post("/api/users")
    @auth.require("admin")
    def users_add():
        data = body()
        user = auth.create_user(data.get("username"), data.get("password"), data.get("role", "viewer"))
        auth.audit("user_created", f"{user['username']} as {user['role']}")
        return jsonify(auth.public_user(user)), 201

    @app.patch("/api/users/<int:user_id>")
    @auth.require("admin")
    def users_update(user_id):
        data = body()
        me = auth.current_user()
        target = store.get_user(user_id)
        if target is None:
            return error("User not found.", 404)
        if "role" in data:
            if data["role"] not in ROLES:
                return error("Unknown role.")
            auth.set_role(user_id, data["role"])
            auth.audit("user_role", f"{target['username']} -> {data['role']}")
        if "active" in data:
            if user_id == me["id"] and not data["active"]:
                return error("You cannot disable your own account.")
            auth.set_active(user_id, bool(data["active"]))
            auth.audit("user_enabled" if data["active"] else "user_disabled", target["username"])
        if data.get("password"):
            auth.reset_password(user_id, data["password"])
            if user_id == me["id"]:
                auth.refresh_session()
            auth.audit("password_reset", target["username"])
        return jsonify(auth.public_user(store.get_user(user_id)))

    @app.delete("/api/users/<int:user_id>")
    @auth.require("admin")
    def users_delete(user_id):
        if user_id == auth.current_user()["id"]:
            return error("You cannot delete your own account.")
        target = store.get_user(user_id)
        if target is None:
            return error("User not found.", 404)
        auth.delete_user(user_id)
        auth.audit("user_deleted", target["username"])
        return jsonify({"deleted": True})

    # =====================================================================
    # Status + settings
    # =====================================================================
    @app.get("/api/status")
    @auth.require("viewer")
    def status():
        return jsonify({
            "version": __version__,
            "time": iso(time.time()),
            "user": auth.public_user(auth.current_user()),
            "monitor": {
                "last_cycle": iso(service.last_cycle),
                "next_cycle": iso(service.next_cycle),
                "running": service.cycle_running,
                "error": service.last_error,
                "refresh_minutes": settings.get("refresh_minutes"),
            },
            "telegram": telegram.status(),
            "channels": {name: {"enabled": ch["enabled"], "last_error": ch["last_error"]}
                         for name, ch in dispatcher.status().items()},
            "unacknowledged_alerts": store.unacknowledged_count(),
            "open_sos": store.count_sos(("open",)),
            "active_sos": store.count_sos(ACTIVE_SOS),
            "emergencies": store.list_emergencies(active_only=True),
            "public_sos_enabled": settings.get("public_sos_enabled"),
            "locations": store.list_locations(),
        })

    @app.get("/api/settings")
    @auth.require("admin")
    def get_settings():
        return jsonify(settings.public())

    @app.post("/api/settings")
    @auth.require("admin")
    def save_settings():
        data = body()
        try:
            result = settings.update(data)
        except SettingsError as exc:
            return error(str(exc))
        changed = sorted(k for k in data if not k.startswith("clear_") and data.get(k) not in ("", None))
        auth.audit("settings_changed", ", ".join(changed)[:400])
        service.trigger()  # apply a new refresh interval right away
        return jsonify(result)

    @app.post("/api/alerts/test/<channel>")
    @auth.require("admin")
    def channel_test(channel):
        if channel not in dispatcher.channels:
            return error("Unknown channel.", 404)
        if channel == "telegram" and not telegram.token:
            return error("Add a Telegram bot token in Settings first.")
        try:
            dispatcher.send_now(channel, "Test alert", "✅ FloodGuard AI test message. Alerts are working.")
        except RuntimeError as exc:
            if channel == "telegram" and "subscribers" in str(exc):
                link = telegram.status()["link"] or "your bot"
                return error(f"No subscribers yet. Open {link} in Telegram and press Start.")
            return error(str(exc))
        auth.audit("alert_test", channel)
        return jsonify({"sent": True})

    @app.post("/api/telegram/test")
    @auth.require("admin")
    def telegram_test():
        return channel_test("telegram")

    # =====================================================================
    # Search + watchlist + analysis
    # =====================================================================
    @app.get("/api/geocode")
    @auth.require("viewer")
    def geocode_route():
        return jsonify(geocode(request.args.get("q", "")))

    @app.get("/api/point")
    @auth.require("viewer")
    def point():
        c = coords(request.args.get("lat"), request.args.get("lon"))
        if not c:
            return error("Invalid coordinates.")
        return jsonify(localize(service.analyze_point(*c)))

    @app.get("/api/locations")
    @auth.require("viewer")
    def list_locations():
        return jsonify(store.list_locations())

    @app.post("/api/locations")
    @auth.require("operator")
    def add_location():
        data = body()
        c = coords(data.get("lat"), data.get("lon"))
        name = str(data.get("name") or "").strip()[:80]
        if not c or not name:
            return error("A name and valid coordinates are required.")
        if len(store.list_locations()) >= MAX_LOCATIONS:
            return error(f"The watchlist is limited to {MAX_LOCATIONS} places.")
        loc, created = store.add_location(name, *c, admin1=str(data.get("admin1") or "")[:80],
                                          country=str(data.get("country") or "")[:80])
        if created:
            auth.audit("location_added", place_name(loc))
        return jsonify({"location": loc, "created": created}), 201 if created else 200

    @app.delete("/api/locations/<int:location_id>")
    @auth.require("operator")
    def delete_location(location_id):
        loc = store.get_location(location_id)
        if not loc or not store.delete_location(location_id):
            return error("Location not found.", 404)
        service.forget(location_id)
        auth.audit("location_removed", place_name(loc))
        return jsonify({"deleted": True})

    @app.get("/api/locations/<int:location_id>/analysis")
    @auth.require("viewer")
    def location_analysis(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        result = localize(service.analyze_location(loc, force=request.args.get("refresh") == "1"))
        payload = {
            "location": store.get_location(location_id),
            "analysis": result,
            "shelters": service.shelters_near(loc["lat"], loc["lon"]),
            "ml": service.ml_forecast(loc),
        }
        return jsonify(payload)

    @app.post("/api/locations/<int:location_id>/simulate")
    @auth.require("viewer")
    def simulate(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        try:
            extra = float(body().get("extra_rain_mm", 0))
        except (TypeError, ValueError):
            return error("extra_rain_mm must be a number.")
        if math.isnan(extra) or not 0 <= extra <= 500:
            return error("Extra rain must be between 0 and 500 mm.")
        result = localize(service.simulate(loc, extra))
        return jsonify({k: result[k] for k in
                        ("score", "level", "level_label", "color", "headline", "factors", "metrics", "timeline")})

    @app.get("/api/locations/<int:location_id>/history")
    @auth.require("viewer")
    def history(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        days = max(1, min(120, request.args.get("days", 30, type=int)))
        return jsonify(store.history(location_id, days))

    @app.get("/api/locations/<int:location_id>/briefing")
    @auth.require("viewer")
    def briefing_route(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        return jsonify(service.briefing(loc, refresh=request.args.get("refresh") == "1", lang=lang()))

    @app.get("/api/locations/<int:location_id>/report.csv")
    @auth.require("viewer")
    def report_csv(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        a = service.analyze_location(loc)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["FloodGuard AI report", place_name(loc)])
        w.writerow(["Generated (UTC)", a["generated_at"]])
        w.writerow(["Risk score", a["score"], a["level_label"], f"confidence {a['confidence']}"])
        w.writerow(["Summary", a["headline"]])
        w.writerow([])
        w.writerow(["Driver", "Value", "Contribution (points)", "Explanation"])
        for f in a["factors"]:
            w.writerow([f["label"], f["value_text"], f["contribution"], f["detail"]])
        w.writerow([])
        w.writerow(["Date", "Risk score", "Level", "Rain (mm)", "Rain chance (%)", "River (m3/s)"])
        for d in a["timeline"]:
            w.writerow([d["date"], d["score"], d["level_label"], d["rain"], d["prob"], d["discharge"]])
        filename = f"floodguard_{loc['name'].replace(' ', '_')}.csv"
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/locations/<int:location_id>/report.pdf")
    @auth.require("viewer")
    def report_pdf(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        analysis = service.analyze_location(loc)
        pdf_bytes = build_report(loc, analysis, service.shelters_near(loc["lat"], loc["lon"]),
                                 username(), service.ml_forecast(loc))
        auth.audit("report_pdf", place_name(loc))
        filename = f"floodguard_{loc['name'].replace(' ', '_')}.pdf"
        return Response(pdf_bytes, mimetype="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.post("/api/refresh")
    @auth.require("operator")
    def refresh_all():
        service.trigger()
        return jsonify({"started": True})

    # =====================================================================
    # Machine-learning river model
    # =====================================================================
    @app.get("/api/locations/<int:location_id>/model")
    @auth.require("viewer")
    def model_info(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        key = service.river_key(loc)
        return jsonify({"key": key, "info": models.info(key) if key else None,
                        "job": models.status(key) if key else None,
                        "significant": bool(service.analyze_location(loc)["metrics"]["river_significant"])})

    @app.post("/api/locations/<int:location_id>/model/train")
    @auth.require("operator")
    def model_train(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        if not service.analyze_location(loc)["metrics"]["river_significant"]:
            return error("There is no major river near this place to model.")
        job = service.train_model(loc)
        auth.audit("model_training", place_name(loc))
        return jsonify({"job": job}), 202

    @app.delete("/api/locations/<int:location_id>/model")
    @auth.require("admin")
    def model_delete(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        key = service.river_key(loc)
        deleted = models.delete(key) if key else False
        service.forget(location_id)
        if deleted:
            auth.audit("model_deleted", place_name(loc))
        return jsonify({"deleted": deleted})

    # =====================================================================
    # Flood zones + shelters
    # =====================================================================
    @app.get("/api/zones")
    @auth.require("viewer")
    def zones_list():
        return jsonify({"zones": service.zones_payload(), "shelters": store.list_shelters(),
                        "kinds": {k: {"label": v[0], "points": v[1], "color": v[2]} for k, v in ZONE_KINDS.items()}})

    @app.post("/api/zones")
    @auth.require("operator")
    def zones_add():
        zone = validate_zone(body())
        created = store.add_zone(zone["name"], zone["kind"], zone["polygon"], zone["notes"], username() or "")
        auth.audit("zone_added", f"{zone['name']} ({zone['kind']})")
        return jsonify(created), 201

    @app.put("/api/zones/<int:zone_id>")
    @auth.require("operator")
    def zones_update(zone_id):
        if store.get_zone(zone_id) is None:
            return error("Zone not found.", 404)
        zone = validate_zone(body())
        updated = store.update_zone(zone_id, zone["name"], zone["kind"], zone["polygon"], zone["notes"])
        auth.audit("zone_updated", zone["name"])
        return jsonify(updated)

    @app.delete("/api/zones/<int:zone_id>")
    @auth.require("operator")
    def zones_delete(zone_id):
        zone = store.get_zone(zone_id)
        if zone is None or not store.delete_zone(zone_id):
            return error("Zone not found.", 404)
        auth.audit("zone_deleted", zone["name"])
        return jsonify({"deleted": True})

    @app.post("/api/shelters")
    @auth.require("operator")
    def shelters_add():
        data = body()
        shelter = store.add_shelter({**validate_shelter(data), "facilities": validate_facilities(data.get("facilities"))})
        auth.audit("shelter_added", shelter["name"])
        return jsonify(shelter), 201

    @app.put("/api/shelters/<int:shelter_id>")
    @auth.require("operator")
    def shelters_update(shelter_id):
        if store.get_shelter(shelter_id) is None:
            return error("Shelter not found.", 404)
        data = body()
        shelter = store.update_shelter(shelter_id, {**validate_shelter(data),
                                                    "facilities": validate_facilities(data.get("facilities"))})
        auth.audit("shelter_updated", shelter["name"])
        return jsonify(shelter)

    @app.delete("/api/shelters/<int:shelter_id>")
    @auth.require("operator")
    def shelters_delete(shelter_id):
        shelter = store.get_shelter(shelter_id)
        if shelter is None or not store.delete_shelter(shelter_id):
            return error("Shelter not found.", 404)
        auth.audit("shelter_deleted", shelter["name"])
        return jsonify({"deleted": True})

    @app.get("/api/zones.geojson")
    @auth.require("viewer")
    def zones_export():
        data = json.dumps(to_geojson(store.list_zones(), store.list_shelters()), indent=1)
        return Response(data, mimetype="application/geo+json",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_zones.geojson"'})

    @app.post("/api/zones/import")
    @auth.require("operator")
    def zones_import():
        upload = request.files.get("file")
        if upload is None:
            return error("Choose a .geojson file to import.")
        try:
            data = json.loads(upload.read().decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            return error("That file is not valid JSON.")
        default_kind = request.form.get("kind", "flood_prone")
        zones, shelters, problems = from_geojson(data, default_kind if default_kind in ZONE_KINDS else "flood_prone")
        if len(zones) + len(store.list_zones()) > 500:
            return error("Too many zones (maximum 500).")
        for z in zones:
            store.add_zone(z["name"], z["kind"], z["polygon"], z["notes"], username() or "")
        for s in shelters:
            store.add_shelter(s)
        auth.audit("zones_imported", f"{len(zones)} zones, {len(shelters)} shelters")
        return jsonify({"zones": len(zones), "shelters": len(shelters), "problems": problems[:20]})

    # =====================================================================
    # Relief: public endpoints (no account needed)
    # =====================================================================
    def public_enabled():
        return None if settings.get("public_sos_enabled") else error("The public SOS service is switched off.", 403)

    def point_args():
        if request.args.get("lat") in (None, "") or request.args.get("lon") in (None, ""):
            return None
        return coords(request.args.get("lat"), request.args.get("lon"))

    def public_camp(camp: dict) -> dict:
        keep = ("id", "name", "lat", "lon", "capacity", "occupancy", "contact", "address", "facilities",
                "distance_km", "compass", "walk_minutes", "directions_url", "free_places", "occupancy_pct",
                "state", "supply_status", "short_items")
        out = {k: camp.get(k) for k in keep}
        out["resources"] = [{k: r[k] for k in ("item", "category", "quantity", "unit", "status")}
                            for r in camp["resources"]]
        return out

    def public_sos(sos: dict) -> dict:
        return {"reference": sos["reference"], "status": sos["status"], "created_at": sos["created_at"],
                "updated_at": sos["updated_at"], "people": sos["people"], "needs": sos["needs"],
                "lat": sos["lat"], "lon": sos["lon"], "public_note": sos["public_note"],
                "team": sos["assigned_to"] if sos["status"] == "dispatched" else ""}

    @app.get("/api/public/info")
    def public_info():
        return jsonify({"enabled": bool(settings.get("public_sos_enabled")), "needs": SOS_NEEDS,
                        "facilities": FACILITIES, "categories": RESOURCE_CATEGORIES,
                        "levels": {k: {"label": v[0], "color": v[1]} for k, v in EMERGENCY_LEVELS.items()}})

    @app.get("/api/public/camps")
    def public_camps():
        off = public_enabled()
        if off:
            return off
        point = point_args()
        if point is None:
            return error("Location missing or not valid.")
        camps = service.camps_near(*point, limit=6)
        return jsonify({"camps": [public_camp(c) for c in camps],
                        "alerts": service.active_emergencies(*point)})

    @app.get("/api/public/alerts")
    def public_alerts():
        off = public_enabled()
        if off:
            return off
        point = point_args() or (None, None)
        return jsonify({"alerts": service.active_emergencies(*point)})

    @app.post("/api/public/sos")
    def public_sos_create():
        off = public_enabled()
        if off:
            return off
        ip = request.remote_addr or ""
        wait = sos_limiter.retry_after(ip)
        if wait:
            return error(f"Your request was already received. If you need to send another, wait {wait // 60 + 1} "
                         "minutes, or call 112 now.", 429)
        if store.count_sos(ACTIVE_SOS) >= MAX_ACTIVE_SOS:
            return error("The SOS queue is full. Call 112 or the NDMA helpline 1078.", 503)
        data = validate_sos(body())
        sos_limiter.fail(ip)
        sos = store.add_sos(data, secrets.token_urlsafe(18), source="public", ip=ip)
        view = service.sos_view(sos)
        service.notify_sos(view)
        store.add_audit(None, "sos_received", f"{sos['reference']} · {view['triage']['priority']}", ip)
        camps = service.camps_near(sos["lat"], sos["lon"], limit=3)
        return jsonify({"token": sos["token"], "sos": public_sos(sos),
                        "camps": [public_camp(c) for c in camps]}), 201

    @app.get("/api/public/sos/<token>")
    def public_sos_status(token):
        sos = store.get_sos_by_token(token[:64])
        if sos is None:
            return error("Request not found.", 404)
        return jsonify({"sos": public_sos(sos)})

    @app.post("/api/public/sos/<token>/safe")
    def public_sos_safe(token):
        sos = store.get_sos_by_token(token[:64])
        if sos is None:
            return error("Request not found.", 404)
        if sos["status"] in ACTIVE_SOS:
            sos = store.update_sos(sos["id"], status="cancelled",
                                   notes=(sos["notes"] + "\n" if sos["notes"] else "") + "Reporter marked themselves safe.")
            store.add_audit(None, "sos_safe", sos["reference"], request.remote_addr or "")
        return jsonify({"sos": public_sos(sos)})

    # =====================================================================
    # Relief: coordinators (camps, resources, SOS queue, emergency alerts)
    # =====================================================================
    def shelter_or_404(shelter_id: int):
        shelter = store.get_shelter(shelter_id)
        return (shelter, None) if shelter else (None, error("Camp not found.", 404))

    @app.get("/api/relief/meta")
    @auth.require("viewer")
    def relief_meta():
        return jsonify({"facilities": FACILITIES, "categories": RESOURCE_CATEGORIES, "needs": SOS_NEEDS,
                        "statuses": SOS_STATUSES,
                        "presets": [{"item": i, "category": c, "unit": u, "per_100": m} for i, c, u, m in RESOURCE_PRESETS],
                        "levels": {k: {"label": v[0], "color": v[1]} for k, v in EMERGENCY_LEVELS.items()}})

    @app.get("/api/camps")
    @auth.require("viewer")
    def camps_list():
        grouped = store.resources_by_shelter()
        camps = [camp_summary(s, grouped.get(s["id"], [])) for s in store.list_shelters()]
        totals = {}
        for camp in camps:
            for r in camp["resources"]:
                key = (r["item"].lower(), r["unit"].lower())
                entry = totals.setdefault(key, {"item": r["item"], "unit": r["unit"], "category": r["category"],
                                                "quantity": 0, "camps": 0, "short_camps": []})
                entry["quantity"] = round(entry["quantity"] + r["quantity"], 2)
                entry["camps"] += 1
                if r["status"] != "ok":
                    entry["short_camps"].append(camp["name"])
        open_camps = [c for c in camps if c["active"]]
        return jsonify({
            "camps": camps,
            "totals": sorted(totals.values(), key=lambda e: (e["category"], e["item"].lower())),
            "summary": {
                "camps": len(camps), "open": len(open_camps),
                "capacity": sum(c["capacity"] or 0 for c in open_camps),
                "occupancy": sum(c["occupancy"] or 0 for c in open_camps),
                "short": sum(1 for c in camps if c["short_items"]),
            },
        })

    @app.get("/api/camps/near")
    @auth.require("viewer")
    def camps_near():
        point = point_args()
        if point is None:
            return error("Location missing or not valid.")
        return jsonify({"camps": service.camps_near(*point, limit=8, max_km=150)})

    @app.get("/api/shelters/<int:shelter_id>/resources")
    @auth.require("viewer")
    def resources_list(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        return jsonify(camp_summary(shelter, store.list_resources(shelter_id)))

    @app.post("/api/shelters/<int:shelter_id>/resources")
    @auth.require("operator")
    def resources_add(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        data = body()
        items = data.get("items") if isinstance(data.get("items"), list) else [data]
        if len(items) > 50 or len(store.list_resources(shelter_id)) + len(items) > 200:
            return error("Too many resource lines for one camp (maximum 200).")
        clean = [validate_resource(i) for i in items]
        created = [describe_resource(store.add_resource(shelter_id, r, username() or "")) for r in clean]
        auth.audit("resources_added", f"{shelter['name']}: " + ", ".join(r["item"] for r in created)[:200])
        return jsonify({"resources": created}), 201

    @app.put("/api/resources/<int:resource_id>")
    @auth.require("operator")
    def resources_update(resource_id):
        old = store.get_resource(resource_id)
        if old is None:
            return error("Resource not found.", 404)
        res = store.update_resource(resource_id, validate_resource(body()), username() or "")
        auth.audit("resource_updated", f"{res['item']}: {old['quantity']:g} → {res['quantity']:g} {res['unit']}")
        return jsonify(describe_resource(res))

    @app.post("/api/resources/<int:resource_id>/adjust")
    @auth.require("operator")
    def resources_adjust(resource_id):
        old = store.get_resource(resource_id)
        if old is None:
            return error("Resource not found.", 404)
        try:
            delta = float(body().get("delta"))
        except (TypeError, ValueError):
            return error("Delta must be a number.")
        if not -1e9 <= delta <= 1e9 or delta != delta:
            return error("Delta is out of range.")
        res = store.adjust_resource(resource_id, delta, username() or "")
        auth.audit("resource_adjusted", f"{res['item']}: {delta:+g} {res['unit']} (now {res['quantity']:g})")
        return jsonify(describe_resource(res))

    @app.delete("/api/resources/<int:resource_id>")
    @auth.require("operator")
    def resources_delete(resource_id):
        res = store.get_resource(resource_id)
        if res is None or not store.delete_resource(resource_id):
            return error("Resource not found.", 404)
        auth.audit("resource_deleted", res["item"])
        return jsonify({"deleted": True})

    @app.post("/api/shelters/<int:shelter_id>/occupancy")
    @auth.require("operator")
    def shelter_occupancy(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        occupancy = validate_occupancy(body().get("occupancy"), shelter["capacity"])
        shelter = store.set_occupancy(shelter_id, occupancy)
        auth.audit("occupancy_updated", f"{shelter['name']}: {occupancy}/{shelter['capacity'] or '?'}")
        return jsonify(camp_summary(shelter, store.list_resources(shelter_id)))

    @app.get("/api/sos")
    @auth.require("viewer")
    def sos_list():
        which = request.args.get("status", "active")
        statuses = {"active": ACTIVE_SOS, "closed": ("resolved", "cancelled"), "all": None}.get(
            which, (which,) if which in SOS_STATUSES else ACTIVE_SOS)
        queue_ = service.sos_queue(statuses)
        if not auth.current_user() or auth.current_user()["role"] == "viewer":
            for item in queue_:            # viewers see the situation, not people's contact details
                item["phone"] = ""
                item["notes"] = ""
        return jsonify({"sos": queue_, "counts": {s: store.count_sos((s,)) for s in SOS_STATUSES}})

    @app.post("/api/sos")
    @auth.require("operator")
    def sos_create():
        """A coordinator logs an SOS received by phone or radio."""
        sos = store.add_sos(validate_sos(body()), secrets.token_urlsafe(18), source=f"staff:{username()}",
                            ip=request.remote_addr or "")
        view = service.sos_view(sos)
        auth.audit("sos_logged", f"{sos['reference']} · {view['triage']['priority']}")
        return jsonify(view), 201

    @app.patch("/api/sos/<int:sos_id>")
    @auth.require("operator")
    def sos_update(sos_id):
        sos = store.get_sos(sos_id)
        if sos is None:
            return error("SOS request not found.", 404)
        data = body()
        fields = {}
        if "status" in data:
            check_transition(sos["status"], data["status"])
            fields["status"] = data["status"]
        for key, limit in (("assigned_to", 80), ("notes", 1000), ("public_note", 300)):
            if key in data:
                fields[key] = str(data[key] or "").strip()[:limit]
        updated = store.update_sos(sos_id, **fields)
        changes = ", ".join(f"{k}={v}" for k, v in fields.items() if k in ("status", "assigned_to"))
        auth.audit("sos_updated", f"{sos['reference']}: {changes or 'notes'}")
        return jsonify(service.sos_view(updated))

    @app.get("/api/sos.csv")
    @auth.require("operator")
    def sos_csv():
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["reference", "created_utc", "status", "priority", "score", "people", "needs", "vulnerable",
                         "name", "phone", "lat", "lon", "message", "assigned_to", "nearest_camp", "notes"])
        for v in service.sos_queue(None):
            writer.writerow([v["reference"], v["created_at"], v["status"], v["triage"]["priority"], v["triage"]["score"],
                             v["people"], " ".join(v["needs"]), "yes" if v["vulnerable"] else "", v["name"], v["phone"],
                             v["lat"], v["lon"], v["message"], v["assigned_to"],
                             (v["nearest_camp"] or {}).get("name", ""), v["notes"]])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_sos.csv"'})

    @app.get("/api/emergency")
    @auth.require("viewer")
    def emergency_list():
        return jsonify({"alerts": store.list_emergencies(limit=50)})

    @app.post("/api/emergency")
    @auth.require("operator")
    def emergency_create():
        data = validate_emergency(body())
        alert = store.add_emergency(data, username() or "")
        delivered = service.send_emergency(alert)
        auth.audit("emergency_sent", f"{alert['severity']}: {alert['title']} ({delivered} channels)")
        return jsonify({**store.get_emergency(alert["id"]), "preview": emergency_text(alert)}), 201

    @app.post("/api/emergency/<int:alert_id>/end")
    @auth.require("operator")
    def emergency_end(alert_id):
        alert = store.get_emergency(alert_id)
        if alert is None:
            return error("Alert not found.", 404)
        alert = store.end_emergency(alert_id)
        data = body()
        if data.get("all_clear") and alert["severity"] != "all_clear":
            clear = store.add_emergency({"severity": "all_clear", "title": f"All clear: {alert['title']}",
                                         "message": str(data.get("message") or "The emergency has ended. Follow local "
                                                                               "advice before returning home.")[:1000],
                                         "area": alert["area"], "expires_hours": 6,
                                         "channels": alert["channels"]}, username() or "")
            service.send_emergency(clear)
        auth.audit("emergency_ended", alert["title"])
        return jsonify(alert)

    # =====================================================================
    # Alerts
    # =====================================================================
    @app.get("/api/alerts")
    @auth.require("viewer")
    def alerts():
        limit = max(1, min(500, request.args.get("limit", 100, type=int)))
        return jsonify(store.list_alerts(limit, request.args.get("location_id", type=int)))

    @app.post("/api/alerts/<int:alert_id>/ack")
    @auth.require("operator")
    def ack(alert_id):
        return jsonify({"updated": store.acknowledge(alert_id)})

    @app.post("/api/alerts/ack-all")
    @auth.require("operator")
    def ack_all():
        count = store.acknowledge(None)
        if count:
            auth.audit("alerts_acknowledged", f"{count} alerts")
        return jsonify({"updated": count})

    @app.get("/api/alerts.csv")
    @auth.require("viewer")
    def alerts_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["time_utc", "place", "type", "level", "score", "title", "message", "acknowledged"])
        for a in store.list_alerts(5000):
            w.writerow([a["created_at"], a["location_name"], a["kind"], a["level"], a["score"],
                        a["title"], a["message"], "yes" if a["acknowledged"] else "no"])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_alerts.csv"'})

    # =====================================================================
    # Admin tools
    # =====================================================================
    @app.get("/api/admin/audit")
    @auth.require("admin")
    def admin_audit():
        limit = max(1, min(1000, request.args.get("limit", 200, type=int)))
        return jsonify(store.list_audit(limit, request.args.get("user") or None))

    @app.get("/api/admin/health")
    @auth.require("admin")
    def admin_health():
        checks = {}
        if request.args.get("ping") == "1":
            for name in ("forecast", "flood", "geocoding", "archive"):
                checks[name] = ping(name)
        db_path = Path(store.path)
        size = sum(p.stat().st_size for p in db_path.parent.glob(db_path.name + "*") if p.is_file())
        return jsonify({
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
            "uptime_s": round(time.time() - started),
            "data_dir": str(data_dir),
            "database_bytes": size,
            "tables": store.table_counts(),
            "cache": cache_stats(),
            "monitor": {"cycles": service.cycles, "last_cycle": iso(service.last_cycle),
                        "next_cycle": iso(service.next_cycle), "running": service.cycle_running,
                        "error": service.last_error},
            "channels": dispatcher.status(),
            "models": models.list_models(),
            "upstream": checks,
        })

    @app.get("/api/admin/backup")
    @auth.require("admin")
    def admin_backup():
        """Zip of a consistent database copy plus settings (secrets removed)."""
        with tempfile.TemporaryDirectory() as tmp:
            db_copy = Path(tmp) / "floodguard.db"
            store.backup_to(str(db_copy))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(db_copy, "floodguard.db")
                zf.writestr("settings.json", json.dumps(settings.safe_export(), indent=2))
                zf.writestr("README.txt", "FloodGuard AI backup\n\nTo restore: stop FloodGuard, copy floodguard.db "
                            "and settings.json into the data folder, then start it again.\nSecrets (bot token, "
                            "passwords) are not included and must be entered again in Settings.\n")
                for model_file in sorted((data_dir / "models").glob("river_*.json")):
                    zf.write(model_file, f"models/{model_file.name}")
        buf.seek(0)
        auth.audit("backup_downloaded", "")
        return send_file(buf, mimetype="application/zip", as_attachment=True,
                         download_name=f"floodguard_backup_{time.strftime('%Y%m%d_%H%M')}.zip")

    return app


def main() -> None:
    if "--test" in sys.argv:
        sys.exit(0 if run_tests(create_app) else 1)
    app = create_app()
    print(f"FloodGuard AI {__version__}")
    print(f"  data folder : {DATA_DIR}")
    print(f"  dashboard   : http://{'localhost' if HOST in ('127.0.0.1', '0.0.0.0') else HOST}:{PORT}")
    if app.config["AUTH"].needs_setup():
        print("  first run   : open the dashboard to create the administrator account")
    if HOST not in ("127.0.0.1", "localhost"):
        print("  NOTE: reachable from other devices. Use strong passwords, and HTTPS (a reverse proxy) on untrusted networks.")
    try:
        from waitress import serve
        serve(app, host=HOST, port=PORT, threads=8)
    except ImportError:
        app.run(host=HOST, port=PORT, threaded=True)


if __name__ == "__main__":
    main()
