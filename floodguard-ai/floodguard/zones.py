"""Flood zones and evacuation shelters: geometry, risk adjustment, nearest shelter, GeoJSON."""

from __future__ import annotations

import copy
import math

from .risk_model import ACTIONS, level_for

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
