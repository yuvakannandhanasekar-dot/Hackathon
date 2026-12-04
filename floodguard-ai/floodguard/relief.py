"""Relief operations: camp facilities and resources, SOS requests with triage,
and emergency alerts for an area.

Everything here is plain validation and arithmetic, so it is easy to test.
"""

from __future__ import annotations

import re
import time

from .zones import ZoneError, haversine_km, nearest_shelters, zones_containing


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
