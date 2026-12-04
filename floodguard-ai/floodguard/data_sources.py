"""Live data from the free Open-Meteo APIs (no API key needed).

- Forecast API: past 7 days + next 7 days of rain, rain probability, soil moisture.
- Flood API: GloFAS river discharge forecast (ensemble statistics) and 10 years of history,
  used to work out how unusual the forecast river level is (return period).
- Archive API: 10 years of ERA5 daily rainfall (training data for the ML river model).
- Geocoding and elevation APIs.
"""

from __future__ import annotations

import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "FloodGuardAI/1.0"

CLIMATOLOGY_YEARS = 10


class DataSourceError(RuntimeError):
    pass


# ---- HTTP + cache -----------------------------------------------------------
class TTLCache:
    def __init__(self):
        self._items: dict = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._items.get(key)
            if item and item[0] > time.time():
                return item[1]
            self._items.pop(key, None)
            return None

    def put(self, key, value, ttl: float):
        with self._lock:
            self._items[key] = (time.time() + ttl, value)
            if len(self._items) > 500:  # drop expired entries now and then
                now = time.time()
                for k in [k for k, (exp, _) in self._items.items() if exp <= now]:
                    del self._items[k]


_cache = TTLCache()


def get_json(url: str, params: dict, timeout: float = 20, retries: int = 2) -> dict:
    full_url = f"{url}?{urlencode(params)}"
    last_error = None
    for attempt in range(retries + 1):
        try:
            request = Request(full_url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                reason = json.loads(exc.read().decode("utf-8")).get("reason")
            except (ValueError, OSError, AttributeError):
                reason = None
            if 400 <= exc.code < 500 and exc.code != 429:
                raise DataSourceError(reason or f"HTTP {exc.code} from {url}") from exc
            last_error = exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise DataSourceError(f"Could not reach {url.split('/')[2]}: {last_error}")


def cached(key, ttl: float, fetch):
    value = _cache.get(key)
    if value is None:
        value = fetch()
        _cache.put(key, value, ttl)
    return value


def _key(lat: float, lon: float) -> tuple:
    return round(lat, 3), round(lon, 3)


# ---- Geocoding + elevation ---------------------------------------------------
def geocode(query: str, count: int = 8) -> list[dict]:
    query = (query or "").strip()
    if len(query) < 2:
        return []

    def fetch():
        data = get_json(GEOCODE_URL, {"name": query, "count": count, "language": "en", "format": "json"})
        results = []
        for r in data.get("results") or []:
            results.append({
                "name": r.get("name", ""),
                "admin1": r.get("admin1", "") or "",
                "country": r.get("country", "") or "",
                "country_code": r.get("country_code", "") or "",
                "lat": r.get("latitude"),
                "lon": r.get("longitude"),
                "elevation": r.get("elevation"),
                "population": r.get("population"),
                "feature": r.get("feature_code", ""),
            })
        return results

    return cached(("geo", query.lower(), count), 3600, fetch)


def elevation(lat: float, lon: float) -> float | None:
    def fetch():
        data = get_json(ELEVATION_URL, {"latitude": lat, "longitude": lon})
        values = data.get("elevation") or []
        value = values[0] if values else None
        return value if isinstance(value, (int, float)) and not math.isnan(value) else None

    try:
        return cached(("elev",) + _key(lat, lon), 30 * 86400, fetch)
    except DataSourceError:
        return None


# ---- Weather ------------------------------------------------------------------
def weather(lat: float, lon: float) -> dict:
    def fetch():
        data = get_json(FORECAST_URL, {
            "latitude": lat,
            "longitude": lon,
            "hourly": "precipitation,precipitation_probability,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm",
            "daily": "precipitation_sum,precipitation_probability_max,weather_code,"
                     "temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "past_days": 7,
            "forecast_days": 7,
            "timezone": "auto",
        })
        offset = int(data.get("utc_offset_seconds") or 0)
        local_now = datetime.now(timezone.utc) + timedelta(seconds=offset)
        hourly = data.get("hourly") or {}
        times = hourly.get("time") or []
        now_key = local_now.strftime("%Y-%m-%dT%H:00")
        now_index = next((i for i, t in enumerate(times) if t >= now_key), max(len(times) - 1, 0))
        return {
            "timezone": data.get("timezone", "UTC"),
            "timezone_abbr": data.get("timezone_abbreviation", ""),
            "utc_offset_seconds": offset,
            "today": local_now.strftime("%Y-%m-%d"),
            "now_index": now_index,
            "current": data.get("current") or {},
            "hourly": hourly,
            "daily": data.get("daily") or {},
            "model_elevation": data.get("elevation"),
        }

    return cached(("wx",) + _key(lat, lon), 15 * 60, fetch)


# ---- Rivers -------------------------------------------------------------------
def river_forecast(lat: float, lon: float) -> dict | None:
    def fetch():
        data = get_json(FLOOD_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "river_discharge,river_discharge_mean,river_discharge_median,"
                     "river_discharge_max,river_discharge_min,river_discharge_p25,river_discharge_p75",
            "past_days": 7,
            "forecast_days": 16,
        })
        return data.get("daily") or None

    try:
        return cached(("river",) + _key(lat, lon), 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] river forecast unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def river_series(lat: float, lon: float) -> dict | None:
    """Raw daily river discharge for the last 10 years: {"dates": [...], "q": [...]}."""
    def fetch():
        end = date.today() - timedelta(days=1)
        start = date(end.year - CLIMATOLOGY_YEARS, end.month, 1)
        data = get_json(FLOOD_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "river_discharge",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }, timeout=40)
        daily = data.get("daily") or {}
        dates = daily.get("time") or []
        values = daily.get("river_discharge") or []
        if sum(isinstance(v, (int, float)) for v in values) < 365:
            return None
        return {"dates": dates, "q": [v if isinstance(v, (int, float)) else None for v in values]}

    try:
        return cached(("rseries",) + _key(lat, lon), 24 * 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] river history unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def river_climatology(lat: float, lon: float) -> dict | None:
    """Percentiles and yearly peaks of the last 10 years of river discharge."""
    def compute():
        series = river_series(lat, lon)
        if not series:
            return None
        pairs = [(t, v) for t, v in zip(series["dates"], series["q"]) if v is not None]
        values = [v for _, v in pairs]
        by_year: dict[str, list[float]] = {}
        for t, v in pairs:
            by_year.setdefault(t[:4], []).append(v)
        annual_max = [max(vs) for vs in by_year.values() if len(vs) >= 300]
        return {
            "p50": percentile(values, 50),
            "p90": percentile(values, 90),
            "p99": percentile(values, 99),
            "max": max(values),
            "mean": statistics.fmean(values),
            "annual_max": annual_max,
            "years": len(annual_max),
            "start": pairs[0][0],
            "end": pairs[-1][0],
        }

    return cached(("clim",) + _key(lat, lon), 24 * 3600, compute)


def rain_history(lat: float, lon: float, years: int = CLIMATOLOGY_YEARS) -> dict | None:
    """Daily rainfall (ERA5 reanalysis) for the last `years` years: {"dates": [...], "rain": [...]}.
    The archive runs about 5 days behind real time; recent days come from the forecast API."""
    def fetch():
        end = date.today() - timedelta(days=2)
        start = date(end.year - years, end.month, 1)
        data = get_json(ARCHIVE_URL, {
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "timezone": "auto",
        }, timeout=60)
        daily = data.get("daily") or {}
        values = daily.get("precipitation_sum") or []
        return {"dates": daily.get("time") or [],
                "rain": [v if isinstance(v, (int, float)) else None for v in values]}

    try:
        return cached(("rainhist",) + _key(lat, lon) + (years,), 24 * 3600, fetch)
    except DataSourceError as exc:
        print(f"[data] rain history unavailable at {lat:.3f},{lon:.3f}: {exc}")
        return None


def ping(name: str) -> dict:
    """Health check for one upstream API: {ok, ms, error}."""
    urls = {
        "forecast": (FORECAST_URL, {"latitude": 0, "longitude": 0, "daily": "precipitation_sum", "forecast_days": 1}),
        "flood": (FLOOD_URL, {"latitude": 25.6, "longitude": 85.2, "daily": "river_discharge", "forecast_days": 1}),
        "geocoding": (GEOCODE_URL, {"name": "Delhi", "count": 1}),
        "archive": (ARCHIVE_URL, {"latitude": 0, "longitude": 0, "daily": "precipitation_sum",
                                  "start_date": (date.today() - timedelta(days=30)).isoformat(),
                                  "end_date": (date.today() - timedelta(days=29)).isoformat()}),
    }
    url, params = urls[name]
    started = time.perf_counter()
    try:
        get_json(url, params, timeout=10, retries=0)
        return {"ok": True, "ms": round((time.perf_counter() - started) * 1000), "error": None}
    except DataSourceError as exc:
        return {"ok": False, "ms": round((time.perf_counter() - started) * 1000), "error": str(exc)}


def cache_stats() -> dict:
    with _cache._lock:
        now = time.time()
        live = sum(1 for exp, _ in _cache._items.values() if exp > now)
        return {"entries": live, "total": len(_cache._items)}


SNAP_OFFSET = 0.05  # degrees (~5 km): one GloFAS grid cell


def nearest_major_river(lat: float, lon: float) -> tuple[float, float]:
    """River snapping: the GloFAS grid is ~5 km, so a town's own cell often holds only a
    small stream while the main river runs through the next cell. Check the 3x3 block
    of cells around the point and return the one with the largest average flow."""
    def fetch():
        points = [(round(lat + dy, 4), round(lon + dx, 4))
                  for dy in (-SNAP_OFFSET, 0, SNAP_OFFSET) for dx in (-SNAP_OFFSET, 0, SNAP_OFFSET)]
        end = date.today() - timedelta(days=1)
        data = get_json(FLOOD_URL, {
            "latitude": ",".join(str(p[0]) for p in points),
            "longitude": ",".join(str(p[1]) for p in points),
            "daily": "river_discharge",
            "start_date": (end - timedelta(days=365)).isoformat(),
            "end_date": end.isoformat(),
        }, timeout=40)
        results = data if isinstance(data, list) else [data]
        best, best_mean = (lat, lon), -1.0
        for point, result in zip(points, results):
            values = [v for v in ((result.get("daily") or {}).get("river_discharge") or [])
                      if isinstance(v, (int, float))]
            mean = statistics.fmean(values) if values else -1.0
            if mean > best_mean:
                best, best_mean = point, mean
        return best

    try:
        return cached(("snap",) + _key(lat, lon), 30 * 86400, fetch)
    except DataSourceError as exc:
        print(f"[data] river snapping failed at {lat:.3f},{lon:.3f}: {exc}")
        return lat, lon


def fetch_bundle(lat: float, lon: float) -> dict:
    """Fetch everything for one place in parallel. Only the weather is mandatory."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        wx = pool.submit(weather, lat, lon)
        elev = pool.submit(elevation, lat, lon)
        river_lat, river_lon = nearest_major_river(lat, lon)
        river = pool.submit(river_forecast, river_lat, river_lon)
        clim = pool.submit(river_climatology, river_lat, river_lon)
        bundle = {
            "lat": lat,
            "lon": lon,
            "river_point": {"lat": river_lat, "lon": river_lon},
            "weather": wx.result(),
            "river": river.result(),
            "climatology": clim.result(),
            "elevation": elev.result(),
        }
    if bundle["elevation"] is None:
        bundle["elevation"] = bundle["weather"].get("model_elevation")
    return bundle
