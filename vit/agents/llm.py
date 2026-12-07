"""Thin wrapper around the local Ollama server running Qwen3.

* Picks the configured model, or the first fallback model that is pulled.
* Caches the availability check for 30 s so the UI stays fast when Ollama is off.
* Every call has a timeout; callers always have a deterministic fallback.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .base import load_config, log

_cache: dict[str, Any] = {"t": 0.0, "model": None, "host": None}


def _client(host: str, timeout: float):
    import ollama
    return ollama.Client(host=host, timeout=timeout)


def available_model(cfg: dict | None = None, refresh: bool = False) -> str | None:
    """Name of a usable Qwen model, or None if Ollama or the model is missing."""
    cfg = cfg or load_config()
    lc = cfg["llm"]
    if not lc.get("enabled", True):
        return None
    now = time.time()
    if not refresh and _cache["host"] == lc["host"] and now - _cache["t"] < 30:
        return _cache["model"]
    model = None
    try:
        tags = _client(lc["host"], 3).list()
        names = {m.model for m in tags.models}
        names |= {n.split(":")[0] + ":latest" for n in names if n.endswith(":latest")}
        for cand in [lc["model"], *lc.get("fallback_models", [])]:
            if cand in names or (":" not in cand and f"{cand}:latest" in names):
                model = cand
                break
    except Exception as exc:  # Ollama not running / not installed
        log.info("Ollama unavailable: %s", exc)
    _cache.update(t=now, model=model, host=lc["host"])
    return model


def strip_think(text: str) -> str:
    """Remove reasoning: thinking-only Qwen builds may emit it inline, ending in </think>."""
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*", "", text, flags=re.S).strip()


def warm_up(cfg: dict | None = None) -> None:
    """Load the model into memory so the first real request is fast (call in a thread)."""
    try:
        chat([{"role": "user", "content": "Reply with OK."}], cfg=cfg)
    except Exception as exc:
        log.info("Qwen warm-up failed: %s", exc)


def chat(messages: list[dict], *, tools: list | None = None, json_mode: bool = False,
         cfg: dict | None = None, model: str | None = None) -> dict:
    """One chat call. Returns {"content", "tool_calls", "model"}; raises on failure."""
    cfg = cfg or load_config()
    lc = cfg["llm"]
    model = model or available_model(cfg)
    if not model:
        raise RuntimeError("No Qwen model available in Ollama")
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "think": False,
                              "options": {"temperature": lc["temperature"]}}
    if tools:
        kwargs["tools"] = tools
    if json_mode:
        kwargs["format"] = "json"
    resp = _client(lc["host"], lc["timeout_s"]).chat(**kwargs)
    msg = resp.message
    calls = []
    for tc in msg.tool_calls or []:
        calls.append({"name": tc.function.name, "arguments": dict(tc.function.arguments or {})})
    return {"content": strip_think(msg.content or ""), "tool_calls": calls, "model": model}


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and stray text."""
    text = strip_think(text)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1])
