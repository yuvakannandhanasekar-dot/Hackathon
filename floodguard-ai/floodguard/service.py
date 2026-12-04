"""Monitoring service: analyses places, caches results, raises alerts and keeps history.
Also coordinates relief work: camp search, SOS triage and emergency broadcasts."""

from __future__ import annotations

import threading
import time

from . import assistant, data_sources
from .relief import (EMERGENCY_LEVELS, alert_applies, camp_summary, emergency_text, locate_camps, sos_text,
                     triage)
from .risk_model import LEVEL_RANK, analyze
from .zones import apply_zones, describe_zone, nearest_shelters

ANALYSIS_MAX_AGE = 10 * 60    # seconds before a cached analysis is refreshed
SNAPSHOT_EVERY = 20 * 60      # minimum gap between history points per place


def place_name(loc: dict) -> str:
    return ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p)


class FloodService:
    def __init__(self, store, settings, dispatcher=None, models=None, fetcher=None):
        self.store = store
        self.settings = settings
        self.dispatcher = dispatcher
        self.models = models
        self.fetch = fetcher or data_sources.fetch_bundle
        self._cache: dict[int, tuple[float, dict, dict]] = {}   # id -> (time, raw analysis, bundle)
        self._briefings: dict[tuple, dict] = {}
        self._ml_cache: dict[tuple, dict | None] = {}
        self._lock = threading.Lock()
        self._alert_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.started_at = time.time()
        self.last_cycle = None
        self.next_cycle = None
        self.cycle_running = False
        self.last_error = None
        self.cycles = 0

    # ---- zones -------------------------------------------------------------
    def _zones(self) -> list:
        return self.store.list_zones() if self.settings.get("use_zones") else []

    def _adjust(self, lat: float, lon: float, raw: dict) -> dict:
        zones = self._zones()
        return apply_zones(raw, lat, lon, zones) if zones else raw

    def shelters_near(self, lat: float, lon: float, limit: int = 3) -> list:
        """Nearest open camps with live occupancy and supply status (distance order)."""
        grouped = self.store.resources_by_shelter()
        return [camp_summary(s, grouped.get(s["id"], []))
                for s in nearest_shelters(lat, lon, self.store.list_shelters(active_only=True), limit=limit)]

    def zones_payload(self) -> list:
        return [describe_zone(z) for z in self.store.list_zones()]

    # ---- relief: camps, SOS, emergency alerts --------------------------------
    def camps_near(self, lat: float, lon: float, limit: int = 5, max_km: float = 100.0) -> list:
        return locate_camps(lat, lon, self.store.list_shelters(active_only=True),
                            self.store.resources_by_shelter(), limit=limit, max_km=max_km)

    def sos_view(self, sos: dict, zones: list | None = None, camps: list | None = None) -> dict:
        """SOS record + triage + nearest camp, for the coordinators' queue."""
        zones = self.zones_payload() if zones is None else zones
        nearest = locate_camps(sos["lat"], sos["lon"], camps if camps is not None else
                               self.store.list_shelters(active_only=True), {}, limit=1, include_full=False)
        view = {k: v for k, v in sos.items() if k not in ("token", "ip")}
        view["triage"] = triage(sos, zones)
        view["nearest_camp"] = ({"id": nearest[0]["id"], "name": nearest[0]["name"],
                                 "distance_km": nearest[0]["distance_km"], "compass": nearest[0]["compass"]}
                                if nearest else None)
        return view

    def sos_queue(self, statuses) -> list:
        zones = self.zones_payload()
        shelters = self.store.list_shelters(active_only=True)
        views = [self.sos_view(s, zones, shelters) for s in self.store.list_sos(statuses)]
        active_first = {"open": 0, "acknowledged": 1, "dispatched": 2}
        views.sort(key=lambda v: (active_first.get(v["status"], 3), -v["triage"]["score"], v["created_at"]))
        return views

    def notify_sos(self, sos_view: dict) -> int:
        """Tell coordinators about a new SOS. Email and SMS only: those go to the configured
        coordinator addresses, while Telegram reaches every public subscriber, and an SOS
        contains the reporter's phone number."""
        if not self.dispatcher:
            return 0
        try:
            return self.dispatcher.broadcast(sos_text(sos_view, sos_view.get("nearest_camp")),
                                             title=f"SOS {sos_view['reference']} ({sos_view['triage']['priority']})",
                                             only=("email", "sms"))
        except Exception as exc:
            print(f"[sos] notification failed: {exc}")
            return 0

    def send_emergency(self, alert: dict) -> int:
        if not self.dispatcher or not alert.get("channels"):
            return 0
        try:
            count = self.dispatcher.broadcast(emergency_text(alert),
                                              title=f"{EMERGENCY_LEVELS[alert['severity']][0]}: {alert['title']}",
                                              only=alert["channels"])
        except Exception as exc:
            print(f"[emergency] broadcast failed: {exc}")
            return 0
        self.store.set_emergency_delivered(alert["id"], count)
        return count

    def active_emergencies(self, lat: float | None = None, lon: float | None = None) -> list:
        return [a for a in self.store.list_emergencies(active_only=True) if alert_applies(a, lat, lon)]

    # ---- analysis ----------------------------------------------------------
    def _cached(self, location_id: int):
        with self._lock:
            return self._cache.get(location_id)

    def analyze_location(self, loc: dict, force: bool = False) -> dict:
        hit = self._cached(loc["id"])
        if hit and not force and time.time() - hit[0] < ANALYSIS_MAX_AGE:
            return self._adjust(loc["lat"], loc["lon"], hit[1])
        bundle = self.fetch(loc["lat"], loc["lon"])
        raw = analyze(bundle)
        with self._lock:
            self._cache[loc["id"]] = (time.time(), raw, bundle)
        result = self._adjust(loc["lat"], loc["lon"], raw)
        self._record(loc, result)
        return result

    def bundle_for(self, loc: dict) -> dict:
        hit = self._cached(loc["id"])
        if hit:
            return hit[2]
        self.analyze_location(loc)
        return self._cached(loc["id"])[2]

    def simulate(self, loc: dict, extra_rain_mm: float) -> dict:
        bundle = self.bundle_for(loc)
        return self._adjust(loc["lat"], loc["lon"], analyze(bundle, extra_rain_mm=extra_rain_mm))

    def analyze_point(self, lat: float, lon: float) -> dict:
        return self._adjust(lat, lon, analyze(self.fetch(lat, lon)))

    def forget(self, location_id: int) -> None:
        with self._lock:
            self._cache.pop(location_id, None)
            for key in [k for k in self._briefings if k[0] == location_id]:
                del self._briefings[key]
            for key in [k for k in self._ml_cache if k[0] == location_id]:
                del self._ml_cache[key]

    def briefing(self, loc: dict, refresh: bool = False, lang: str = "en") -> dict:
        analysis = self.analyze_location(loc)
        key = (loc["id"], analysis["generated_at"], analysis["score"], lang)
        with self._lock:
            cached = None if refresh else self._briefings.get(key)
        if cached:
            return cached
        result = assistant.briefing(place_name(loc), analysis, self.settings, lang=lang)
        result["generated_at"] = analysis["generated_at"]
        with self._lock:
            self._briefings[key] = result
        return result

    # ---- machine-learning river forecast ----------------------------------------
    def river_key(self, loc: dict) -> str | None:
        if not self.models:
            return None
        point = self.bundle_for(loc).get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        return self.models.key(point["lat"], point["lon"])

    def ml_forecast(self, loc: dict) -> dict | None:
        if not self.models or not self.settings.get("use_ml_forecast"):
            return None
        hit = self._cached(loc["id"])
        if not hit:
            return None
        _, raw, bundle = hit
        point = bundle.get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        key = self.models.key(point["lat"], point["lon"])
        cache_key = (loc["id"], raw["generated_at"], key)
        with self._lock:
            if cache_key in self._ml_cache:
                return self._ml_cache[cache_key]
        try:
            forecast = self.models.forecast(key, bundle.get("river"), bundle["weather"])
        except Exception as exc:  # a broken model must never break the dashboard
            print(f"[ml] forecast failed for {loc['name']}: {exc}")
            forecast = None
        with self._lock:
            self._ml_cache[cache_key] = forecast
        return forecast

    def train_model(self, loc: dict) -> dict:
        if not self.models:
            raise RuntimeError("Machine learning is not available.")
        point = self.bundle_for(loc).get("river_point") or {"lat": loc["lat"], "lon": loc["lon"]}
        with self._lock:
            for key in [k for k in self._ml_cache if k[0] == loc["id"]]:
                del self._ml_cache[key]
        return self.models.train_async(point["lat"], point["lon"], place=loc["name"])

    # ---- alerts + history -----------------------------------------------------
    def _record(self, loc: dict, result: dict) -> None:
        """Update status, add a history point, and raise or clear alerts."""
        with self._alert_lock:
            fresh = self.store.get_location(loc["id"])
            if fresh is None:  # deleted meanwhile
                return
            previous = fresh.get("last_level")
            self.store.update_status(loc["id"], result["score"], result["level"])
            last_snap = self.store.last_snapshot_time(loc["id"])
            if last_snap is None or time.time() - last_snap >= SNAPSHOT_EVERY:
                m = result["metrics"]
                self.store.add_snapshot(loc["id"], result["score"], result["level"],
                                        m["rain_24h"], m["rain_72h"], m["river_ratio"])
            self._check_alert(fresh, previous, result)

    def _check_alert(self, loc: dict, previous: str | None, result: dict):
        threshold = LEVEL_RANK[self.settings.get("alert_min_level")]
        rank = LEVEL_RANK[result["level"]]
        prev_rank = LEVEL_RANK.get(previous, -1)
        last = self.store.last_alert(loc["id"])
        place = place_name(loc)

        if rank >= threshold:
            cooldown = self.settings.get("alert_cooldown_hours") * 3600
            last_warning_active = last is not None and last["kind"] == "warning"
            escalated = rank > prev_rank or not last_warning_active or rank > LEVEL_RANK[last["level"]]
            cooled = last is None or time.time() - last["created_ts"] >= cooldown
            if escalated or cooled:
                title = f"{result['level_label']} flood risk: {loc['name']}"
                peak = result.get("peak_day") or {}
                message = (f"{result['headline']} Risk score {result['score']}/100. "
                           f"Rain next 24 h: {result['metrics']['rain_24h']:.0f} mm. "
                           + (f"Worst day: {peak.get('date')}. " if peak else "")
                           + result["actions"][0])
                alert = self.store.add_alert(loc["id"], "warning", result["level"], result["score"], title, message)
                shelters = self.shelters_near(loc["lat"], loc["lon"], limit=1)
                shelter_line = (f"\n\nNearest shelter: {shelters[0]['name']}, {shelters[0]['distance_km']:.1f} km "
                                f"{shelters[0]['compass']}." if shelters else "")
                self._notify(title, f"⚠️ FLOOD WARNING – {result['level_label'].upper()}\n📍 {place}\n\n{message}"
                             f"\n\nWhat to do:\n" + "\n".join(f"• {a}" for a in result["actions"][:3]) + shelter_line)
                print(f"[alert] {title} (score {result['score']})")
                return alert
        elif last is not None and last["kind"] == "warning" and prev_rank >= threshold:
            title = f"Risk eased: {loc['name']}"
            message = f"Flood risk has dropped to {result['level_label'].lower()} ({result['score']}/100)."
            self.store.add_alert(loc["id"], "all_clear", result["level"], result["score"], title, message)
            self._notify(title, f"✅ {title}\n📍 {place}\n\n{message}")
        return None

    def _notify(self, title: str, text: str) -> None:
        if self.dispatcher:
            try:
                self.dispatcher.broadcast(text, title=title)
            except Exception as exc:
                print(f"[alert] broadcast failed: {exc}")

    def status_text(self) -> str:
        locations = self.store.list_locations()
        lines = [emergency_text(a) + "\n" for a in self.active_emergencies()]
        if not locations:
            return "\n".join(lines + ["No places are being watched yet."])
        lines.append("FloodGuard AI – current flood risk")
        for loc in sorted(locations, key=lambda l: -(l["last_score"] or 0)):
            if loc["last_level"]:
                lines.append(f"• {loc['name']}: {loc['last_level'].title()} ({loc['last_score']}/100)")
            else:
                lines.append(f"• {loc['name']}: not checked yet")
        return "\n".join(lines)

    # ---- background loop -------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, name="monitor", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def trigger(self) -> None:
        self._wake.set()

    def run_cycle(self) -> dict:
        self.cycle_running = True
        checked, failed = 0, 0
        try:
            for loc in self.store.list_locations():
                if self._stop.is_set():
                    break
                try:
                    self.analyze_location(loc, force=True)
                    checked += 1
                except Exception as exc:
                    failed += 1
                    self.last_error = f"{loc['name']}: {exc}"
                    print(f"[monitor] {loc['name']} failed: {exc}")
            self.store.prune()
        finally:
            self.cycle_running = False
            self.last_cycle = time.time()
            self.cycles += 1
        if failed == 0:
            self.last_error = None
        return {"checked": checked, "failed": failed}

    def _loop(self) -> None:
        self._stop.wait(3)  # let the web server come up first
        while not self._stop.is_set():
            self.run_cycle()
            interval = self.settings.get("refresh_minutes") * 60
            self.next_cycle = time.time() + interval
            self._wake.wait(interval)
            self._wake.clear()
