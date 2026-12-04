"""Plain-language risk briefing: a local LLM through Ollama, or a built-in writer as fallback."""

from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .risk_model import localized_actions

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


def briefing(place: str, analysis: dict, settings, lang: str = "en") -> dict:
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
