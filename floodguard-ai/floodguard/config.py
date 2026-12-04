"""Paths and user-editable settings (stored in data/settings.json)."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FLOODGUARD_DATA_DIR") or (BASE_DIR / "data")).expanduser()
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
