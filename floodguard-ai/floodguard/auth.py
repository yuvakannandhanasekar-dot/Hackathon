"""Accounts, roles, sessions and the audit log.

Roles (each includes the rights of the ones before it):
  viewer    see dashboards, alerts and reports
  operator  manage the watchlist, zones, shelters and alerts, and train models
  admin     settings, users, audit log, backups and the health page

Passwords are hashed with werkzeug's scrypt/pbkdf2. Sessions are signed Flask cookies
that are invalidated when the password changes or the account is disabled.
Repeated wrong passwords are slowed down per user name and per IP address.
"""

from __future__ import annotations

import functools
import os
import re
import secrets
import threading
import time
from collections import deque
from datetime import timedelta
from pathlib import Path

from flask import jsonify, redirect, request, session
from werkzeug.security import check_password_hash, generate_password_hash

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
