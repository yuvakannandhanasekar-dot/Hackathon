"""Explainable flood-risk engine.

Six risk drivers are each scored 0..1, then combined into a 0..100 risk score:

  rain_intensity  heaviest forecast day (IMD heavy-rain thresholds: 64.5 / 115.6 / 204.5 mm)
  rain_accum      rain expected in the next 72 hours
  antecedent      rain in the past 7 days (wet catchment)
  soil            current soil moisture (saturated soil cannot absorb more)
  river           forecast river discharge against 10 years of history (Gumbel return period)
  terrain         elevation (low-lying land floods first)

Rain falling on saturated ground is amplified (the "compound" term), and one extreme
driver (a 25-year river peak, or >200 mm in a day) can never be averaged away.
Every number in the result is explained, so the user can see *why* the risk is high.
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone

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
