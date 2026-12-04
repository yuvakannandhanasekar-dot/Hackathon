"""Alert channels besides Telegram: email (SMTP) and SMS (Twilio), plus one dispatcher for all."""

from __future__ import annotations

import base64
import json
import queue
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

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
