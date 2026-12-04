"""Telegram alerts. Anyone who sends /start to the bot is subscribed to flood warnings.

Commands: /start (subscribe), /stop (unsubscribe), /status (risk for every watched place).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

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
