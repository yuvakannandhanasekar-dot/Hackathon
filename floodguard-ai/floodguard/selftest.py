"""Built-in test suite.  Run:  python app.py --test

Every test runs offline: weather and river data come from a synthetic bundle, and each
test gets its own temporary data folder, so your real watchlist is never touched.
"""

from __future__ import annotations

import io
import json
import math
import random
import shutil
import tempfile
import time
import unittest
import zipfile
from datetime import date, timedelta
from pathlib import Path

from .auth import AuthError, AuthManager, LoginLimiter, validate_password
from .config import Settings, SettingsError
from .ml import HistGradientBoosting, Series, nse
from .pdf import build_report, text_width, wrap
from .relief import (ReliefError, alert_applies, camp_summary, check_transition, locate_camps,
                     resource_status, triage, validate_emergency, validate_resource, validate_sos)
from .risk_model import (LEVEL_RANK, analyze, combine, gumbel_return_period, level_for, localized_actions,
                         ramp)
from .storage import Store
from .zones import (ZoneError, apply_zones, compass, from_geojson, haversine_km, nearest_shelters,
                    point_in_polygon, polygon_area_km2, to_geojson, validate_polygon, validate_shelter)

APP_FACTORY = None  # set by run_tests(); the API tests need the Flask app factory


# =====================================================================================
# Synthetic data
# =====================================================================================
def make_bundle(past_rain: float = 0.0, future_rain=(0, 0, 0, 0, 0, 0, 0), soil: float = 0.2,
                elevation: float = 50.0, river: bool = True, river_peak: float = 100.0, p90: float = 200.0,
                lat: float = 13.08, lon: float = 80.27) -> dict:
    today = date(2026, 6, 15)
    dates = [(today + timedelta(days=i - 7)).isoformat() for i in range(14)]
    daily_rain = [past_rain / 7] * 7 + list(future_rain)
    hourly_times, hourly_rain = [], []
    for i, d in enumerate(dates):
        for h in range(24):
            hourly_times.append(f"{d}T{h:02d}:00")
            hourly_rain.append(daily_rain[i] / 24)
    n_hours = len(hourly_times)
    weather = {
        "timezone": "Asia/Kolkata", "timezone_abbr": "IST", "utc_offset_seconds": 19800,
        "today": today.isoformat(), "now_index": 7 * 24, "current": {},
        "hourly": {
            "time": hourly_times,
            "precipitation": hourly_rain,
            "precipitation_probability": [80 if r > 0 else 5 for r in hourly_rain],
            "soil_moisture_3_to_9cm": [soil] * n_hours,
            "soil_moisture_9_to_27cm": [soil] * n_hours,
        },
        "daily": {
            "time": dates,
            "precipitation_sum": daily_rain,
            "precipitation_probability_max": [80 if r > 0 else 5 for r in daily_rain],
            "weather_code": [63 if r > 5 else 1 for r in daily_rain],
            "temperature_2m_max": [32] * 14,
            "temperature_2m_min": [25] * 14,
        },
        "model_elevation": elevation,
    }
    bundle = {"lat": lat, "lon": lon, "river_point": {"lat": lat, "lon": lon}, "weather": weather,
              "elevation": elevation, "river": None, "climatology": None}
    if river:
        rdates = [(today + timedelta(days=i - 7)).isoformat() for i in range(23)]
        flows = [river_peak * (0.6 + 0.4 * math.exp(-((i - 10) / 3) ** 2)) for i in range(23)]
        bundle["river"] = {"time": rdates, "river_discharge": flows,
                           "river_discharge_p25": [f * 0.9 for f in flows],
                           "river_discharge_p75": [f * 1.1 for f in flows],
                           "river_discharge_max": [f * 1.3 for f in flows]}
        bundle["climatology"] = {"p50": p90 / 3, "p90": p90, "p99": p90 * 2, "max": p90 * 3, "mean": p90 / 2.5,
                                 "annual_max": [p90 * k for k in (1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 1.5, 1.7, 1.9, 2.1)],
                                 "years": 10, "start": "2016-06-01", "end": "2026-06-14"}
    return bundle


class TempDirMixin:
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="floodguard-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# =====================================================================================
# Risk engine
# =====================================================================================
class RiskModelTests(unittest.TestCase):
    def test_ramp_interpolates_and_clamps(self):
        pts = [(0, 0), (10, 1)]
        self.assertEqual(ramp(-5, pts), 0)
        self.assertAlmostEqual(ramp(5, pts), 0.5)
        self.assertEqual(ramp(50, pts), 1)
        self.assertIsNone(ramp(None, pts))

    def test_level_boundaries(self):
        self.assertEqual(level_for(0)[0], "low")
        self.assertEqual(level_for(24)[0], "low")
        self.assertEqual(level_for(25)[0], "moderate")
        self.assertEqual(level_for(50)[0], "high")
        self.assertEqual(level_for(75)[0], "severe")
        self.assertEqual(level_for(100)[0], "severe")

    def test_dry_conditions_are_low(self):
        a = analyze(make_bundle())
        self.assertEqual(a["level"], "low")
        self.assertEqual(len(a["timeline"]), 7)
        self.assertIn("dry", a["headline"].lower())

    def test_extreme_rain_cannot_be_averaged_away(self):
        a = analyze(make_bundle(future_rain=(250, 0, 0, 0, 0, 0, 0), soil=0.15, elevation=400))
        self.assertGreaterEqual(a["score"], 75, "a 250 mm day must be at least severe")

    def test_wet_ground_amplifies_rain(self):
        dry = analyze(make_bundle(future_rain=(90, 20, 0, 0, 0, 0, 0), soil=0.12))
        wet = analyze(make_bundle(future_rain=(90, 20, 0, 0, 0, 0, 0), soil=0.45, past_rain=160))
        self.assertGreater(wet["score"], dry["score"] + 10)
        self.assertTrue(any(f["key"] == "compound" for f in wet["factors"]))

    def test_rare_river_peak_raises_risk(self):
        normal = analyze(make_bundle(river_peak=100, p90=200))
        flood = analyze(make_bundle(river_peak=900, p90=200))
        self.assertGreater(flood["score"], normal["score"])
        self.assertGreaterEqual(flood["metrics"]["return_period"], 2)

    def test_missing_river_redistributes_weight(self):
        a = analyze(make_bundle(river=False, future_rain=(70, 0, 0, 0, 0, 0, 0)))
        river = next(f for f in a["factors"] if f["key"] == "river")
        self.assertFalse(river["available"])
        self.assertGreater(a["score"], 0)

    def test_combine_floor(self):
        score, _, _ = combine({"rain_intensity": 0, "rain_accum": 0, "antecedent": 0, "soil": 0,
                               "river": 1.0, "terrain": 0})
        self.assertGreaterEqual(score, 85)

    def test_gumbel_return_period_is_monotonic(self):
        peaks = [100, 120, 140, 160, 180, 200, 130, 150, 170, 190]
        values = [gumbel_return_period(x, peaks) for x in (100, 150, 200, 300)]
        self.assertEqual(values, sorted(values))
        self.assertIsNone(gumbel_return_period(100, [1, 2]))

    def test_simulation_increases_risk(self):
        bundle = make_bundle(future_rain=(10, 5, 0, 0, 0, 0, 0))
        self.assertGreater(analyze(bundle, extra_rain_mm=150)["score"], analyze(bundle)["score"])

    def test_contributions_explain_score(self):
        a = analyze(make_bundle(future_rain=(40, 30, 10, 0, 0, 0, 0), soil=0.3))
        total = sum(f["contribution"] for f in a["factors"] if f["available"])
        self.assertLessEqual(abs(total - a["score"]), 2.5)

    def test_translated_actions(self):
        for lang in ("hi", "ta"):
            for level in LEVEL_RANK:
                self.assertTrue(localized_actions(level, lang))
        self.assertEqual(localized_actions("low", "xx"), localized_actions("low", "en"))


# =====================================================================================
# Zones + shelters
# =====================================================================================
SQUARE = [[13.0, 80.0], [13.0, 80.2], [13.2, 80.2], [13.2, 80.0]]


class ZoneTests(unittest.TestCase):
    def test_point_in_polygon(self):
        self.assertTrue(point_in_polygon(13.1, 80.1, SQUARE))
        self.assertFalse(point_in_polygon(13.3, 80.1, SQUARE))
        self.assertFalse(point_in_polygon(13.1, 80.3, SQUARE))

    def test_distances_and_compass(self):
        self.assertAlmostEqual(haversine_km(13.0827, 80.2707, 19.076, 72.8777), 1030, delta=15)
        self.assertEqual(compass(0), "N")
        self.assertEqual(compass(95), "E")
        self.assertEqual(compass(225), "SW")

    def test_area(self):
        self.assertAlmostEqual(polygon_area_km2(SQUARE), 21.6 * 22.2, delta=40)

    def test_polygon_validation(self):
        with self.assertRaises(ZoneError):
            validate_polygon([[0, 0], [1, 1]])
        with self.assertRaises(ZoneError):
            validate_polygon([[0, 0], [0, 0], [0, 0]])
        with self.assertRaises(ZoneError):
            validate_polygon([[95, 0], [1, 1], [2, 0]])
        closed = validate_polygon(SQUARE + [SQUARE[0]])
        self.assertEqual(len(closed), 4)

    def test_zones_adjust_score(self):
        base = analyze(make_bundle(lat=13.1, lon=80.1))
        zones = [{"id": 1, "name": "Old riverbed", "kind": "high_risk", "polygon": SQUARE}]
        adjusted = apply_zones(base, 13.1, 80.1, zones)
        self.assertEqual(adjusted["score"], min(100, base["score"] + 18))
        self.assertTrue(any(f["key"] == "zone" for f in adjusted["factors"]))
        self.assertEqual(base["score"], analyze(make_bundle(lat=13.1, lon=80.1))["score"], "original untouched")
        outside = apply_zones(base, 14.0, 80.1, zones)
        self.assertIs(outside, base)

    def test_safe_zone_lowers_score(self):
        base = analyze(make_bundle(future_rain=(80, 0, 0, 0, 0, 0, 0)))
        safe = apply_zones(base, 13.1, 80.1, [{"id": 2, "name": "Hill", "kind": "safe", "polygon": SQUARE}])
        self.assertEqual(safe["score"], max(0, base["score"] - 8))

    def test_nearest_shelters(self):
        shelters = [
            {"id": 1, "name": "Far", "lat": 13.3, "lon": 80.3, "active": True},
            {"id": 2, "name": "Near", "lat": 13.11, "lon": 80.11, "active": True},
            {"id": 3, "name": "Closed", "lat": 13.1, "lon": 80.1, "active": False},
        ]
        found = nearest_shelters(13.1, 80.1, shelters)
        self.assertEqual([s["name"] for s in found], ["Near", "Far"])
        self.assertIn("openstreetmap.org/directions", found[0]["directions_url"])

    def test_shelter_validation(self):
        with self.assertRaises(ZoneError):
            validate_shelter({"name": "", "lat": 1, "lon": 1})
        with self.assertRaises(ZoneError):
            validate_shelter({"name": "x", "lat": 1, "lon": 1, "capacity": -5})
        self.assertEqual(validate_shelter({"name": "School", "lat": "13.1", "lon": 80.1})["lat"], 13.1)

    def test_geojson_round_trip(self):
        zones = [{"name": "Z", "kind": "flood_prone", "polygon": SQUARE, "notes": "n"}]
        shelters = [{"name": "S", "lat": 13.05, "lon": 80.05, "capacity": 100, "active": True}]
        z2, s2, problems = from_geojson(to_geojson(zones, shelters))
        self.assertEqual(problems, [])
        self.assertEqual(z2[0]["polygon"], SQUARE)
        self.assertEqual(s2[0]["capacity"], 100)
        with self.assertRaises(ZoneError):
            from_geojson({"type": "Feature"})


# =====================================================================================
# Machine learning
# =====================================================================================
class MLTests(unittest.TestCase):
    def test_gradient_boosting_learns_a_function(self):
        rng = random.Random(1)
        X = [[rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 1)] for _ in range(1500)]
        y = [2 * a + math.sin(b) * 3 + rng.gauss(0, 0.3) for a, b, _ in X]
        model = HistGradientBoosting(n_estimators=120, learning_rate=0.15, max_depth=3, min_leaf=10).fit(X[:1200], y[:1200])
        pred = model.predict(X[1200:])
        self.assertGreater(nse(y[1200:], pred), 0.9)
        self.assertLess(model.importance[2], model.importance[0], "noise feature must matter least")

    def test_model_serialisation(self):
        X = [[i % 7, i % 3] for i in range(300)]
        y = [a * 2 + b for a, b in X]
        model = HistGradientBoosting(n_estimators=20, min_leaf=5).fit(X, y)
        clone = HistGradientBoosting.from_dict(json.loads(json.dumps(model.to_dict())))
        self.assertEqual(model.predict(X[:20]), clone.predict(X[:20]))

    def test_nse(self):
        self.assertEqual(nse([1, 2, 3], [1, 2, 3]), 1)
        self.assertAlmostEqual(nse([1, 2, 3], [2, 2, 2]), 0)
        self.assertIsNone(nse([5, 5, 5], [5, 5, 5]))

    def test_series_windows(self):
        s = Series(["a", "b", "c", "d"], {"a": 1, "b": 2, "c": None, "d": 4})
        self.assertEqual(s.window(0, 2), 3)
        self.assertIsNone(s.window(1, 3))
        self.assertIsNone(s.window(0, 10))


# =====================================================================================
# Settings, auth, storage, PDF
# =====================================================================================
class SettingsTests(TempDirMixin, unittest.TestCase):
    def test_validation_and_secrets(self):
        s = Settings(self.tmp / "settings.json")
        with self.assertRaises(SettingsError):
            s.update({"refresh_minutes": 1})
        with self.assertRaises(SettingsError):
            s.update({"smtp_to": "not-an-email"})
        with self.assertRaises(SettingsError):
            s.update({"sms_to": "98765"})
        s.update({"smtp_password": "secret-1", "smtp_to": "a@b.com; c@d.org"})
        public = s.public()
        self.assertNotIn("smtp_password", public)
        self.assertTrue(public["smtp_password_set"])
        self.assertEqual(public["smtp_to"], "a@b.com, c@d.org")
        s.update({"smtp_password": ""})  # empty keeps the old secret
        self.assertEqual(s.get("smtp_password"), "secret-1")
        s.update({"clear_smtp_password": True})
        self.assertEqual(s.get("smtp_password"), "")
        self.assertEqual(Settings(self.tmp / "settings.json").get("smtp_to"), "a@b.com, c@d.org")
        self.assertEqual(s.safe_export()["smtp_password"], "")


class AuthTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.store = Store(self.tmp / "db.sqlite")
        self.auth = AuthManager(self.store)

    def test_password_policy(self):
        for bad in ("short1", "lettersonly", "12345678", "x" * 130 + "1"):
            with self.assertRaises(AuthError):
                validate_password(bad)
        validate_password("monsoon2026")

    def test_create_and_authenticate(self):
        self.assertTrue(self.auth.needs_setup())
        self.auth.create_user("admin", "monsoon2026", "admin")
        self.assertFalse(self.auth.needs_setup())
        with self.assertRaises(AuthError):
            self.auth.create_user("ADMIN", "monsoon2026", "viewer")  # case-insensitive duplicate
        self.assertEqual(self.auth.authenticate("admin", "monsoon2026", "1.1.1.1")["username"], "admin")
        with self.assertRaises(AuthError):
            self.auth.authenticate("admin", "wrong-pass1", "1.1.1.1")

    def test_lockout(self):
        self.auth.create_user("operator1", "monsoon2026", "operator")
        for _ in range(5):
            with self.assertRaises(AuthError):
                self.auth.authenticate("operator1", "nope-nope1", "2.2.2.2")
        with self.assertRaises(AuthError) as ctx:
            self.auth.authenticate("operator1", "monsoon2026", "2.2.2.2")
        self.assertEqual(ctx.exception.status, 429)

    def test_limiter_window(self):
        limiter = LoginLimiter(limit=2, window=0.2)
        limiter.fail("k")
        limiter.fail("k")
        self.assertGreater(limiter.retry_after("k"), 0)
        time.sleep(0.25)
        self.assertEqual(limiter.retry_after("k"), 0)

    def test_last_admin_is_protected(self):
        admin = self.auth.create_user("boss", "monsoon2026", "admin")
        with self.assertRaises(AuthError):
            self.auth.set_role(admin["id"], "viewer")
        with self.assertRaises(AuthError):
            self.auth.set_active(admin["id"], False)
        second = self.auth.create_user("boss2", "monsoon2026", "admin")
        self.auth.set_role(admin["id"], "viewer")
        with self.assertRaises(AuthError):
            self.auth.delete_user(second["id"])

    def test_password_change_bumps_session(self):
        user = self.auth.create_user("viewer2", "monsoon2026", "viewer")
        self.auth.change_password(user["id"], "monsoon2026", "rainfall2027")
        self.assertEqual(self.store.get_user(user["id"])["session_epoch"], user["session_epoch"] + 1)
        with self.assertRaises(AuthError):
            self.auth.change_password(user["id"], "monsoon2026", "another2028")


# =====================================================================================
# Relief: camps, resources, SOS, emergency alerts
# =====================================================================================
class ReliefTests(TempDirMixin, unittest.TestCase):
    SOS = {"lat": 25.6, "lon": 85.1, "phone": "+91 98765 43210", "people": 4, "needs": ["food"]}

    def test_resource_validation_and_status(self):
        r = validate_resource({"item": " Drinking   water ", "category": "water", "quantity": "120", "unit": "litres",
                               "min_level": 300})
        self.assertEqual(r["item"], "Drinking water")
        self.assertEqual(resource_status(r), "low")
        self.assertEqual(resource_status({**r, "quantity": 0}), "out")
        self.assertEqual(resource_status({**r, "quantity": 500}), "ok")
        for bad in ({"item": ""}, {"item": "x", "category": "weapons"}, {"item": "x", "quantity": -1},
                    {"item": "x", "quantity": "lots"}):
            with self.assertRaises(ReliefError):
                validate_resource(bad)

    def test_camp_summary_and_locate(self):
        near = {"id": 1, "name": "Near", "lat": 25.61, "lon": 85.1, "capacity": 100, "occupancy": 100, "active": True}
        far = {"id": 2, "name": "Far", "lat": 25.7, "lon": 85.1, "capacity": 100, "occupancy": 20, "active": True}
        water = validate_resource({"item": "Water", "category": "water", "quantity": 0})
        summary = camp_summary(near, [water])
        self.assertEqual(summary["state"], "full")
        self.assertEqual(summary["free_places"], 0)
        self.assertEqual(summary["supply_status"]["water"], "out")
        camps = locate_camps(25.6, 85.1, [near, far], {1: [water]})
        self.assertEqual([c["name"] for c in camps], ["Far", "Near"], "camps with room come before full ones")
        self.assertEqual([c["name"] for c in locate_camps(25.6, 85.1, [near, far], {}, include_full=False)], ["Far"])

    def test_sos_validation(self):
        sos = validate_sos(self.SOS)
        self.assertEqual(sos["people"], 4)
        for bad in ({**self.SOS, "lat": None}, {**self.SOS, "lat": 95}, {**self.SOS, "needs": []},
                    {**self.SOS, "phone": "call me"}, {**self.SOS, "phone": "", "message": ""},
                    {**self.SOS, "people": 0}):
            with self.assertRaises(ReliefError):
                validate_sos(bad)
        self.assertEqual(validate_sos({**self.SOS, "needs": ["rescue", "nonsense"]})["needs"], ["rescue"])

    def test_triage_orders_by_danger(self):
        now = time.time()
        food = validate_sos(self.SOS)
        rescue = validate_sos({**self.SOS, "needs": ["rescue", "medical"], "vulnerable": True})
        zone = {"name": "Riverbank", "kind": "high_risk", "polygon": [[25.5, 85.0], [25.5, 85.2], [25.7, 85.2], [25.7, 85.0]]}
        t_food, t_rescue = triage({**food, "created_ts": now}, now=now), triage({**rescue, "created_ts": now}, [zone], now=now)
        self.assertEqual(t_rescue["priority"], "critical")
        self.assertEqual(t_food["priority"], "normal")
        self.assertTrue(any("Riverbank" in r for r in t_rescue["reasons"]))
        waited = triage({**food, "created_ts": now - 2 * 3600}, now=now)
        self.assertGreater(waited["score"], t_food["score"], "older requests rise in the queue")

    def test_sos_status_flow(self):
        check_transition("open", "dispatched")
        check_transition("resolved", "open")
        with self.assertRaises(ReliefError):
            check_transition("resolved", "dispatched")
        with self.assertRaises(ReliefError):
            check_transition("open", "flying")

    def test_emergency_area(self):
        alert = validate_emergency({"severity": "evacuate", "title": "Leave now", "message": "Go to higher ground",
                                    "lat": 25.6, "lon": 85.1, "radius_km": 5})
        self.assertTrue(alert_applies(alert, 25.61, 85.1))
        self.assertFalse(alert_applies(alert, 26.5, 85.1))
        self.assertTrue(alert_applies({"area": None}, 1, 1), "an alert without an area applies everywhere")
        with self.assertRaises(ReliefError):
            validate_emergency({"severity": "panic", "title": "x", "message": "y"})

    def test_storage_roundtrip_and_migration(self):
        store = Store(self.tmp / "db.sqlite")
        shelter = store.add_shelter({"name": "School", "lat": 25.6, "lon": 85.1, "capacity": 50,
                                     "facilities": ["medical", "water"]})
        self.assertEqual(shelter["facilities"], ["medical", "water"])
        self.assertEqual(store.set_occupancy(shelter["id"], 30)["occupancy"], 30)
        res = store.add_resource(shelter["id"], validate_resource({"item": "Rice", "category": "food", "quantity": 10}))
        self.assertEqual(store.adjust_resource(res["id"], -25)["quantity"], 0, "stock never goes negative")
        sos = store.add_sos(validate_sos(self.SOS), "tok123")
        self.assertEqual(store.get_sos_by_token("tok123")["reference"], f"SOS-{sos['id']:05d}")
        self.assertEqual(store.update_sos(sos["id"], status="dispatched", assigned_to="Boat 2")["assigned_to"], "Boat 2")
        self.assertEqual(store.count_sos(("dispatched",)), 1)
        alert = store.add_emergency(validate_emergency({"severity": "warning", "title": "t", "message": "m"}))
        self.assertTrue(alert["active"])
        self.assertFalse(store.end_emergency(alert["id"])["active"])
        store.delete_shelter(shelter["id"])
        self.assertEqual(store.list_resources(), [], "deleting a camp removes its resources")
        Store(self.tmp / "db.sqlite")   # re-opening an existing database must not fail


class StorageTests(TempDirMixin, unittest.TestCase):
    def test_locations_alerts_audit(self):
        store = Store(self.tmp / "db.sqlite")
        loc, created = store.add_location("Patna", 25.59, 85.13)
        self.assertTrue(created)
        _, created_again = store.add_location("Patna again", 25.5901, 85.1301)
        self.assertFalse(created_again, "places within ~100 m are the same place")
        store.add_alert(loc["id"], "warning", "high", 60, "t", "m")
        self.assertEqual(store.unacknowledged_count(), 1)
        self.assertEqual(store.acknowledge(None), 1)
        store.add_audit("admin", "login", "", "127.0.0.1")
        self.assertEqual(store.list_audit()[0]["action"], "login")
        store.add_zone("Z", "flood_prone", SQUARE)
        self.assertEqual(store.list_zones()[0]["polygon"], SQUARE)
        self.assertTrue(store.delete_location(loc["id"]))
        self.assertEqual(store.list_alerts(), [])
        backup = self.tmp / "copy.db"
        store.backup_to(str(backup))
        self.assertGreater(backup.stat().st_size, 0)


class PdfTests(unittest.TestCase):
    def test_report_is_valid_pdf(self):
        a = analyze(make_bundle(future_rain=(120, 40, 10, 0, 0, 0, 0), soil=0.42))
        data = build_report({"name": "Chennai", "admin1": "Tamil Nadu", "country": "India", "lat": 13.08,
                             "lon": 80.27}, a, [], "tester")
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        self.assertTrue(data.rstrip().endswith(b"%%EOF"))
        self.assertIn(b"/Count", data)

    def test_text_layout(self):
        self.assertGreater(text_width("WWW", 10), text_width("iii", 10))
        lines = wrap("one two three four five six seven eight nine ten", 10, 60)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(text_width(line, 10) <= 60 or " " not in line for line in lines))


# =====================================================================================
# Web API (end to end through Flask's test client)
# =====================================================================================
class ApiTests(TempDirMixin, unittest.TestCase):
    HDR = {"X-Requested-With": "FloodGuard"}

    def setUp(self):
        super().setUp()
        if APP_FACTORY is None:
            self.skipTest("app factory not provided")
        self.app = APP_FACTORY(start_background=False, data_dir=self.tmp,
                               fetcher=lambda lat, lon: make_bundle(future_rain=(30, 10, 0, 0, 0, 0, 0),
                                                                     lat=lat, lon=lon))
        self.client = self.app.test_client()

    def post(self, url, data=None, method="post"):
        return getattr(self.client, method)(url, json=data or {}, headers=self.HDR)

    def setup_admin(self):
        r = self.post("/api/auth/setup", {"username": "admin", "password": "monsoon2026", "confirm": "monsoon2026"})
        self.assertEqual(r.status_code, 201, r.get_json())

    def test_first_run_flow_and_csrf(self):
        self.assertEqual(self.client.get("/").headers["Location"], "/setup")
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        r = self.client.post("/api/auth/setup", json={"username": "admin", "password": "monsoon2026",
                                                      "confirm": "monsoon2026"})
        self.assertEqual(r.status_code, 403, "requests without the CSRF header must be refused")
        self.setup_admin()
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.post("/api/auth/setup", {"username": "x", "password": "monsoon2026",
                                                       "confirm": "monsoon2026"}).status_code, 409)
        self.post("/api/auth/logout")
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        self.assertEqual(self.post("/api/auth/login", {"username": "admin", "password": "bad-pass1"}).status_code, 401)
        self.assertEqual(self.post("/api/auth/login", {"username": "admin", "password": "monsoon2026"}).status_code, 200)

    def test_roles_are_enforced(self):
        self.setup_admin()
        self.assertEqual(self.post("/api/users", {"username": "viewer1", "password": "monsoon2026",
                                                  "role": "viewer"}).status_code, 201)
        self.post("/api/auth/logout")
        self.post("/api/auth/login", {"username": "viewer1", "password": "monsoon2026"})
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        self.assertEqual(self.post("/api/locations", {"name": "X", "lat": 1, "lon": 1}).status_code, 403)
        self.assertEqual(self.client.get("/api/settings").status_code, 403)
        self.assertEqual(self.client.get("/api/admin/audit").status_code, 403)

    def test_watchlist_analysis_reports(self):
        self.setup_admin()
        r = self.post("/api/locations", {"name": "Chennai", "lat": 13.08, "lon": 80.27})
        self.assertEqual(r.status_code, 201)
        lid = r.get_json()["location"]["id"]
        a = self.client.get(f"/api/locations/{lid}/analysis?lang=ta").get_json()
        self.assertIn("score", a["analysis"])
        self.assertEqual(a["analysis"]["actions"], localized_actions(a["analysis"]["level"], "ta"))
        self.assertGreater(self.post(f"/api/locations/{lid}/simulate", {"extra_rain_mm": 200}).get_json()["score"],
                           a["analysis"]["score"])
        self.assertEqual(self.post(f"/api/locations/{lid}/simulate", {"extra_rain_mm": 900}).status_code, 400)
        pdf = self.client.get(f"/api/locations/{lid}/report.pdf")
        self.assertEqual(pdf.mimetype, "application/pdf")
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertIn(b"Chennai", self.client.get(f"/api/locations/{lid}/report.csv").data)
        self.assertEqual(self.client.get(f"/api/locations/{lid}/history").status_code, 200)
        self.assertEqual(self.client.get(f"/api/locations/{lid}/briefing").status_code, 200)

    def test_zones_change_the_score(self):
        self.setup_admin()
        lid = self.post("/api/locations", {"name": "C", "lat": 13.1, "lon": 80.1}).get_json()["location"]["id"]
        before = self.client.get(f"/api/locations/{lid}/analysis").get_json()["analysis"]["score"]
        r = self.post("/api/zones", {"name": "Riverbank", "kind": "high_risk", "polygon": SQUARE})
        self.assertEqual(r.status_code, 201)
        after = self.client.get(f"/api/locations/{lid}/analysis").get_json()["analysis"]
        self.assertEqual(after["score"], min(100, before + 18))
        self.assertEqual(after["zones"][0]["name"], "Riverbank")
        self.assertEqual(self.post("/api/zones", {"name": "bad", "kind": "flood_prone",
                                                  "polygon": [[0, 0]]}).status_code, 400)
        s = self.post("/api/shelters", {"name": "School", "lat": 13.11, "lon": 80.11, "capacity": 300})
        self.assertEqual(s.status_code, 201)
        shelters = self.client.get(f"/api/locations/{lid}/analysis").get_json()["shelters"]
        self.assertEqual(shelters[0]["name"], "School")
        geo = self.client.get("/api/zones.geojson").get_json()
        self.assertEqual(len(geo["features"]), 2)
        upload = self.client.post("/api/zones/import", headers=self.HDR, content_type="multipart/form-data",
                                  data={"file": (io.BytesIO(json.dumps(geo).encode()), "z.geojson")})
        self.assertEqual(upload.get_json()["zones"], 1)
        zid = r.get_json()["id"]
        self.assertEqual(self.post(f"/api/zones/{zid}", method="delete").status_code, 200)

    def test_admin_tools(self):
        self.setup_admin()
        health = self.client.get("/api/admin/health").get_json()
        self.assertIn("tables", health)
        backup = self.client.get("/api/admin/backup")
        names = zipfile.ZipFile(io.BytesIO(backup.data)).namelist()
        self.assertIn("floodguard.db", names)
        self.assertIn("settings.json", names)
        actions = [row["action"] for row in self.client.get("/api/admin/audit").get_json()]
        self.assertIn("setup", actions)
        self.assertIn("backup_downloaded", actions)
        r = self.post("/api/settings", {"refresh_minutes": 60, "telegram_bot_token": "bad"})
        self.assertEqual(r.status_code, 400)
        uid = self.post("/api/users", {"username": "op1", "password": "monsoon2026", "role": "operator"}).get_json()["id"]
        self.assertEqual(self.post(f"/api/users/{uid}", {"role": "viewer"}, method="patch").get_json()["role"], "viewer")
        me = self.client.get("/api/auth/me").get_json()["user"]["id"]
        self.assertEqual(self.post(f"/api/users/{me}", method="delete").status_code, 400)
        self.assertEqual(self.post(f"/api/users/{uid}", method="delete").status_code, 200)


    def test_public_sos_flow(self):
        self.setup_admin()
        shelter = self.post("/api/shelters", {"name": "Camp A", "lat": 13.09, "lon": 80.27, "capacity": 100,
                                              "facilities": ["food", "bogus"]}).get_json()
        self.assertEqual(shelter["facilities"], ["food"])
        self.assertEqual(self.post(f"/api/shelters/{shelter['id']}/resources",
                                   {"items": [{"item": "Water", "category": "water", "quantity": 50, "min_level": 100}]}
                                   ).status_code, 201)
        self.post("/api/auth/logout")
        anon = self.app.test_client()
        self.assertEqual(anon.get("/sos").status_code, 200, "the SOS page needs no account")
        camps = anon.get("/api/public/camps?lat=13.08&lon=80.27").get_json()["camps"]
        self.assertEqual(camps[0]["name"], "Camp A")
        self.assertEqual(camps[0]["supply_status"]["water"], "low")
        self.assertNotIn("notes", camps[0])
        sos = {"lat": 13.08, "lon": 80.27, "phone": "+919876543210", "people": 3, "needs": ["rescue"]}
        self.assertEqual(anon.post("/api/public/sos", json=sos).status_code, 403, "CSRF header required")
        r = anon.post("/api/public/sos", json=sos, headers=self.HDR)
        self.assertEqual(r.status_code, 201, r.get_json())
        token = r.get_json()["token"]
        self.assertNotIn("phone", r.get_json()["sos"])
        self.assertEqual(anon.get(f"/api/public/sos/{token}").get_json()["sos"]["status"], "open")
        self.assertEqual(anon.get("/api/public/sos/not-a-token").status_code, 404)
        self.assertEqual(anon.get("/api/sos").status_code, 401, "the queue is for coordinators only")
        for _ in range(2):
            anon.post("/api/public/sos", json=sos, headers=self.HDR)
        self.assertEqual(anon.post("/api/public/sos", json=sos, headers=self.HDR).status_code, 429)
        # coordinators work the queue
        self.post("/api/auth/login", {"username": "admin", "password": "monsoon2026"})
        status = self.client.get("/api/status").get_json()
        self.assertEqual(status["open_sos"], 3)
        queue_ = self.client.get("/api/sos").get_json()["sos"]
        self.assertEqual(queue_[0]["triage"]["priority"], "critical")
        self.assertEqual(queue_[0]["nearest_camp"]["name"], "Camp A")
        self.assertNotIn("token", queue_[0])
        first = queue_[-1]["id"]
        r = self.post(f"/api/sos/{first}", {"status": "dispatched", "assigned_to": "NDRF boat 3",
                                            "public_note": "Boat on the way"}, method="patch")
        self.assertEqual(r.get_json()["status"], "dispatched")
        public = anon.get(f"/api/public/sos/{token}").get_json()["sos"]
        self.assertEqual((public["team"], public["public_note"]), ("NDRF boat 3", "Boat on the way"))
        self.assertEqual(self.post(f"/api/sos/{first}", {"status": "flying"}, method="patch").status_code, 400)
        self.assertEqual(anon.post(f"/api/public/sos/{token}/safe", headers=self.HDR).get_json()["sos"]["status"],
                         "cancelled")
        self.assertIn("SOS-", self.client.get("/api/sos.csv").get_data(as_text=True))

    def test_emergency_alerts_and_resources(self):
        self.setup_admin()
        r = self.post("/api/emergency", {"severity": "evacuate", "title": "Evacuate riverbank", "message": "Move now",
                                         "lat": 13.08, "lon": 80.27, "radius_km": 5, "channels": []})
        self.assertEqual(r.status_code, 201, r.get_json())
        alert = r.get_json()
        self.assertIn("EVACUATE NOW", alert["preview"])
        self.assertEqual(len(self.client.get("/api/status").get_json()["emergencies"]), 1)
        anon = self.app.test_client()
        self.assertEqual(len(anon.get("/api/public/alerts?lat=13.08&lon=80.27").get_json()["alerts"]), 1)
        self.assertEqual(len(anon.get("/api/public/alerts?lat=20&lon=80").get_json()["alerts"]), 0)
        self.post(f"/api/emergency/{alert['id']}/end", {"all_clear": True})
        active = self.client.get("/api/status").get_json()["emergencies"]
        self.assertEqual([a["severity"] for a in active], ["all_clear"])
        shelter = self.post("/api/shelters", {"name": "Hall", "lat": 13.1, "lon": 80.3, "capacity": 10}).get_json()
        self.assertEqual(self.post(f"/api/shelters/{shelter['id']}/occupancy", {"occupancy": 50}).status_code, 400)
        camp = self.post(f"/api/shelters/{shelter['id']}/occupancy", {"occupancy": 10}).get_json()
        self.assertEqual(camp["state"], "full")
        res = self.post(f"/api/shelters/{shelter['id']}/resources",
                        {"item": "Blankets", "category": "shelter", "quantity": 5}).get_json()["resources"][0]
        self.assertEqual(self.post(f"/api/resources/{res['id']}/adjust", {"delta": 20}).get_json()["quantity"], 25)
        summary = self.client.get("/api/camps").get_json()
        self.assertEqual(summary["summary"]["occupancy"], 10)
        self.assertEqual(summary["totals"][0]["quantity"], 25)
        self.post("/api/settings", {"public_sos_enabled": False})
        self.assertEqual(anon.get("/api/public/camps?lat=13&lon=80").status_code, 403)

def run_tests(app_factory=None, verbosity: int = 2) -> bool:
    global APP_FACTORY
    APP_FACTORY = app_factory
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (RiskModelTests, ZoneTests, MLTests, SettingsTests, AuthTests, StorageTests, ReliefTests,
                 PdfTests, ApiTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    print("FloodGuard AI self-test (offline, temporary data folders)\n")
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return result.wasSuccessful()
