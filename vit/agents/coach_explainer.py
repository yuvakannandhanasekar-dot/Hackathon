"""Agent 12 - Coach Explainer (Qwen3).

Explains each flag in words a 15-year-old understands: what was seen, why it
may increase injury risk, what good looks like. Qwen receives only the
structured risk report (no video). Its JSON reply is validated: unknown flags
are dropped, missing flags and any diagnosis-like wording are replaced by the
deterministic templates, so the output is always complete and safe.
"""
from __future__ import annotations

import json
import re

from . import llm
from .base import BaseAgent
from .templates import explain_flag, lang_key, template_explanation

SYSTEM = (
    "You are a friendly movement coach. Explain the flagged movement patterns in simple words "
    "a 15-year-old understands, with one everyday analogy where it helps. Use only the data given. "
    "Say 'may increase the risk of', never diagnose and never name an injury as certain. "
    "Max 70 words per flag. Write in the requested language. "
    'Reply with JSON only: {"summary": "<1-2 sentences>", '
    '"items": [{"id": "<flag id>", "side": "<L|R|both|->", "text": "<explanation>"}]}'
)

BANNED = ("diagnos", "you have a tear", "you have torn", "you are injured", "you have an injury",
          "निदान", "நோயறிதல்")


def compact_report(report: dict) -> dict:
    """The only data Qwen sees: numbers and labels, no video, no identity."""
    return {
        "movement": report.get("movement"), "view": report.get("view"),
        "risk_level": report.get("risk_level"), "score": report.get("score"),
        "flags": [{"id": f["id"], "side": f["side"], "pattern": f["label"], "measured": f["value"],
                   "reps": f["reps"], "severity": f["severity"]} for f in report.get("flags", [])],
        "not_checked": [f"{s['label']}: {s['reason']}" for s in report.get("skipped", []) if s.get("hint")],
        "cadence_steps_per_min": report.get("cadence_spm"),
    }


_CERTAIN = re.compile(
    r"\b(?:will |does |can |could )?(?<!may )(?:increases?|raises?|causes?|leads? to|results? in)\s+"
    r"(?:the\s+|your\s+|a\s+)?(risk|injur)", re.I)


def soften(text: str) -> str:
    """Enforce hedged wording: 'increases risk' -> 'may increase the risk'."""
    out = _CERTAIN.sub(lambda m: "may increase the risk" if m.group(1).lower() == "risk"
                       else "may increase the chance of injur", text)
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


class CoachExplainerAgent(BaseAgent):
    name = "coach_explainer"

    def run(self, report: dict, lang: str = "English", pain: bool = False, age_group: str = "teen") -> dict:
        lk = lang_key(lang)
        base = template_explanation(report, lk, pain)
        if not llm.available_model(self.config):
            return base
        if lk != "English" and not self.config["llm"].get("qwen_for_tamil_hindi", False):
            base["source"] = "templates (curated translation)"
            return base
        msg = (f"Language: {lk}\nAudience: {age_group} athlete\n"
               f"Results: {json.dumps(compact_report(report), ensure_ascii=False)}")
        try:
            r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
                         json_mode=True, cfg=self.config)
            data = llm.parse_json(r["content"])
        except Exception as exc:
            base["error"] = f"Qwen unavailable, used templates ({exc.__class__.__name__})"
            return base
        return self.validate(data, report, base, r["model"])

    @staticmethod
    def validate(data: dict, report: dict, base: dict, model: str) -> dict:
        flags = {(f["id"], f["side"]): f for f in report.get("flags", [])}
        by_key = {}
        for it in (data.get("items") or []) if isinstance(data, dict) else []:
            if not isinstance(it, dict):
                continue
            key = (it.get("id"), it.get("side", "-"))
            if key not in flags:      # allow the model to omit or vary the side
                key = next((k for k in flags if k[0] == it.get("id") and k not in by_key), None)
            text = str(it.get("text", "")).strip()
            if key and text and len(text) < 900 and not any(b in text.lower() for b in BANNED):
                by_key[key] = soften(text)
        items = []
        for key, f in flags.items():
            t = explain_flag(f, base["language"])
            if key in by_key:
                t["text"] = by_key[key]
                t["source"] = "qwen"
            items.append(t)
        summary = str(data.get("summary", "")).strip() if isinstance(data, dict) else ""
        if not summary or any(b in summary.lower() for b in BANNED) or len(summary) > 600:
            summary = base["summary"]
        summary = soften(summary)
        used_qwen = any(i.get("source") == "qwen" for i in items) or summary != base["summary"]
        return {**base, "summary": summary, "items": items,
                "source": f"qwen ({model})" if used_qwen else "templates"}

    def mock_output(self, report=None, lang="English", pain=False, age_group="teen") -> dict:
        return template_explanation(report or {"risk_level": "LOW", "flags": []}, lang, pain)
