"""FloodGuard AI web server.

Run:  python app.py      then open http://localhost:8077
      python app.py --test   runs the built-in test suite
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import secrets
import platform
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, render_template, request, send_file

from floodguard import __version__, data_sources
from floodguard.auth import ROLE_LABELS, ROLES, AuthError, AuthManager, LoginLimiter
from floodguard.config import DATA_DIR, Settings, SettingsError
from floodguard.ml import ModelManager
from floodguard.notify import AlertDispatcher, EmailChannel, SmsChannel, TelegramChannel
from floodguard.pdf import build_report
from floodguard.relief import (ACTIVE_SOS, EMERGENCY_LEVELS, FACILITIES, RESOURCE_CATEGORIES, RESOURCE_PRESETS,
                               SOS_NEEDS, SOS_STATUSES, ReliefError, camp_summary, check_transition,
                               describe_resource, emergency_text, validate_emergency, validate_facilities,
                               validate_occupancy, validate_resource, validate_sos)
from floodguard.risk_model import LANGUAGES, localized_actions
from floodguard.service import FloodService, place_name
from floodguard.storage import Store, iso
from floodguard.telegram import TelegramNotifier
from floodguard.zones import ZONE_KINDS, ZoneError, from_geojson, to_geojson, validate_shelter, validate_zone

HOST = os.environ.get("FLOODGUARD_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLOODGUARD_PORT", "8077"))
MAX_LOCATIONS = 50
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ACTIVE_SOS = 5000          # flood guard for the public SOS form


def render_page(name: str, **context):
    return render_template(name, **context)


def create_app(start_background: bool = True, data_dir: Path | None = None, fetcher=None) -> Flask:
    data_dir = Path(data_dir or DATA_DIR)
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    settings = Settings(data_dir / "settings.json")
    store = Store(data_dir / "floodguard.db")
    auth = AuthManager(store)
    auth.init_app(app, data_dir / "secret.key")
    telegram = TelegramNotifier(settings, store)
    dispatcher = AlertDispatcher([TelegramChannel(settings, telegram), EmailChannel(settings), SmsChannel(settings)])
    models = ModelManager(data_dir / "models", data_sources.river_series, data_sources.rain_history)
    service = FloodService(store, settings, dispatcher, models, fetcher=fetcher)
    telegram.status_provider = service.status_text
    app.config.update(SETTINGS=settings, STORE=store, SERVICE=service, AUTH=auth,
                      NOTIFIER=telegram, DISPATCHER=dispatcher, MODELS=models)
    started = time.time()
    sos_limiter = LoginLimiter(limit=3, window=600)    # 3 SOS per device/IP every 10 minutes

    if start_background:
        telegram.start()
        dispatcher.start()
        service.start()

    # ---- helpers ----------------------------------------------------------
    def error(message: str, status: int = 400):
        return jsonify({"error": message}), status

    def body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def coords(lat, lon):
        try:
            lat, lon = float(lat), float(lon)
        except (TypeError, ValueError):
            return None
        if math.isnan(lat) or math.isnan(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return lat, lon

    def location_or_404(location_id: int):
        loc = store.get_location(location_id)
        if loc is None:
            return None, error("Location not found.", 404)
        return loc, None

    def lang() -> str:
        value = request.args.get("lang", "en")
        return value if value in LANGUAGES else "en"

    def localize(analysis: dict) -> dict:
        language = lang()
        if language == "en":
            return analysis
        return {**analysis, "actions": localized_actions(analysis["level"], language)}

    def username() -> str | None:
        user = auth.current_user()
        return user["username"] if user else None

    @app.errorhandler(data_sources.DataSourceError)
    def data_error(exc):
        return error(f"Weather data unavailable: {exc}", 502)

    @app.errorhandler(AuthError)
    def auth_error(exc):
        return error(str(exc), exc.status)

    @app.errorhandler(ReliefError)
    def relief_error(exc):
        return error(str(exc))

    @app.errorhandler(ZoneError)
    def zone_error(exc):
        return error(str(exc))

    @app.errorhandler(404)
    def not_found(_):
        if request.path.startswith("/api/"):
            return error("Not found.", 404)
        return redirect("/")

    @app.errorhandler(413)
    def too_large(_):
        return error(f"File too large (maximum {MAX_UPLOAD_BYTES // 1024 // 1024} MB).", 413)

    @app.errorhandler(500)
    def server_error(_):
        return error("Something went wrong on the server. Check the console for details.", 500)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    # =====================================================================
    # Pages
    # =====================================================================
    @app.get("/")
    @auth.page
    def index():
        return render_page("index.html", version=__version__)

    @app.get("/login")
    def login_page():
        if auth.needs_setup():
            return redirect("/setup")
        if auth.current_user():
            return redirect("/")
        return render_page("login.html", version=__version__, setup=False)

    @app.get("/setup")
    def setup_page():
        if not auth.needs_setup():
            return redirect("/login")
        return render_page("login.html", version=__version__, setup=True)

    @app.get("/sos")
    def sos_page():
        # Public on purpose: people in a flood have no account. Admins can switch it off.
        if not settings.get("public_sos_enabled"):
            return redirect("/login")
        return render_page("sos.html", version=__version__)

    @app.get("/print/<int:location_id>")
    @auth.page
    def print_page(location_id):
        if store.get_location(location_id) is None:
            return redirect("/")
        return render_page("print.html", version=__version__, location_id=location_id)

    # =====================================================================
    # Authentication
    # =====================================================================
    @app.post("/api/auth/setup")
    def auth_setup():
        if not auth.needs_setup():
            return error("Setup is already complete. Please sign in.", 409)
        data = body()
        if data.get("password") != data.get("confirm"):
            return error("The two passwords do not match.")
        user = auth.create_user(data.get("username"), data.get("password"), "admin")
        auth.login(user)
        auth.audit("setup", "created the first administrator", username=user["username"])
        return jsonify({"user": auth.public_user(user)}), 201

    @app.post("/api/auth/login")
    def auth_login():
        data = body()
        user = auth.authenticate(data.get("username"), data.get("password"), request.remote_addr or "")
        auth.login(user)
        auth.audit("login", "", username=user["username"])
        return jsonify({"user": auth.public_user(user)})

    @app.post("/api/auth/logout")
    def auth_logout():
        name = username()
        if name:
            auth.audit("logout", "", username=name)
        auth.logout()
        return jsonify({"ok": True})

    @app.get("/api/auth/me")
    @auth.require("viewer")
    def auth_me():
        return jsonify({"user": auth.public_user(auth.current_user()), "roles": ROLE_LABELS})

    @app.post("/api/auth/password")
    @auth.require("viewer")
    def auth_password():
        data = body()
        if data.get("new_password") != data.get("confirm"):
            return error("The two new passwords do not match.")
        user = auth.current_user()
        auth.change_password(user["id"], data.get("old_password"), data.get("new_password"))
        auth.refresh_session()
        auth.audit("password_changed", "own password")
        return jsonify({"ok": True})

    # ---- user management (admin) ----
    @app.get("/api/users")
    @auth.require("admin")
    def users_list():
        return jsonify([auth.public_user(u) for u in store.list_users()])

    @app.post("/api/users")
    @auth.require("admin")
    def users_add():
        data = body()
        user = auth.create_user(data.get("username"), data.get("password"), data.get("role", "viewer"))
        auth.audit("user_created", f"{user['username']} as {user['role']}")
        return jsonify(auth.public_user(user)), 201

    @app.patch("/api/users/<int:user_id>")
    @auth.require("admin")
    def users_update(user_id):
        data = body()
        me = auth.current_user()
        target = store.get_user(user_id)
        if target is None:
            return error("User not found.", 404)
        if "role" in data:
            if data["role"] not in ROLES:
                return error("Unknown role.")
            auth.set_role(user_id, data["role"])
            auth.audit("user_role", f"{target['username']} -> {data['role']}")
        if "active" in data:
            if user_id == me["id"] and not data["active"]:
                return error("You cannot disable your own account.")
            auth.set_active(user_id, bool(data["active"]))
            auth.audit("user_enabled" if data["active"] else "user_disabled", target["username"])
        if data.get("password"):
            auth.reset_password(user_id, data["password"])
            if user_id == me["id"]:
                auth.refresh_session()
            auth.audit("password_reset", target["username"])
        return jsonify(auth.public_user(store.get_user(user_id)))

    @app.delete("/api/users/<int:user_id>")
    @auth.require("admin")
    def users_delete(user_id):
        if user_id == auth.current_user()["id"]:
            return error("You cannot delete your own account.")
        target = store.get_user(user_id)
        if target is None:
            return error("User not found.", 404)
        auth.delete_user(user_id)
        auth.audit("user_deleted", target["username"])
        return jsonify({"deleted": True})

    # =====================================================================
    # Status + settings
    # =====================================================================
    @app.get("/api/status")
    @auth.require("viewer")
    def status():
        return jsonify({
            "version": __version__,
            "time": iso(time.time()),
            "user": auth.public_user(auth.current_user()),
            "monitor": {
                "last_cycle": iso(service.last_cycle),
                "next_cycle": iso(service.next_cycle),
                "running": service.cycle_running,
                "error": service.last_error,
                "refresh_minutes": settings.get("refresh_minutes"),
            },
            "telegram": telegram.status(),
            "channels": {name: {"enabled": ch["enabled"], "last_error": ch["last_error"]}
                         for name, ch in dispatcher.status().items()},
            "unacknowledged_alerts": store.unacknowledged_count(),
            "open_sos": store.count_sos(("open",)),
            "active_sos": store.count_sos(ACTIVE_SOS),
            "emergencies": store.list_emergencies(active_only=True),
            "public_sos_enabled": settings.get("public_sos_enabled"),
            "locations": store.list_locations(),
        })

    @app.get("/api/settings")
    @auth.require("admin")
    def get_settings():
        return jsonify(settings.public())

    @app.post("/api/settings")
    @auth.require("admin")
    def save_settings():
        data = body()
        try:
            result = settings.update(data)
        except SettingsError as exc:
            return error(str(exc))
        changed = sorted(k for k in data if not k.startswith("clear_") and data.get(k) not in ("", None))
        auth.audit("settings_changed", ", ".join(changed)[:400])
        service.trigger()  # apply a new refresh interval right away
        return jsonify(result)

    @app.post("/api/alerts/test/<channel>")
    @auth.require("admin")
    def channel_test(channel):
        if channel not in dispatcher.channels:
            return error("Unknown channel.", 404)
        if channel == "telegram" and not telegram.token:
            return error("Add a Telegram bot token in Settings first.")
        try:
            dispatcher.send_now(channel, "Test alert", "✅ FloodGuard AI test message. Alerts are working.")
        except RuntimeError as exc:
            if channel == "telegram" and "subscribers" in str(exc):
                link = telegram.status()["link"] or "your bot"
                return error(f"No subscribers yet. Open {link} in Telegram and press Start.")
            return error(str(exc))
        auth.audit("alert_test", channel)
        return jsonify({"sent": True})

    @app.post("/api/telegram/test")
    @auth.require("admin")
    def telegram_test():
        return channel_test("telegram")

    # =====================================================================
    # Search + watchlist + analysis
    # =====================================================================
    @app.get("/api/geocode")
    @auth.require("viewer")
    def geocode_route():
        return jsonify(data_sources.geocode(request.args.get("q", "")))

    @app.get("/api/point")
    @auth.require("viewer")
    def point():
        c = coords(request.args.get("lat"), request.args.get("lon"))
        if not c:
            return error("Invalid coordinates.")
        return jsonify(localize(service.analyze_point(*c)))

    @app.get("/api/locations")
    @auth.require("viewer")
    def list_locations():
        return jsonify(store.list_locations())

    @app.post("/api/locations")
    @auth.require("operator")
    def add_location():
        data = body()
        c = coords(data.get("lat"), data.get("lon"))
        name = str(data.get("name") or "").strip()[:80]
        if not c or not name:
            return error("A name and valid coordinates are required.")
        if len(store.list_locations()) >= MAX_LOCATIONS:
            return error(f"The watchlist is limited to {MAX_LOCATIONS} places.")
        loc, created = store.add_location(name, *c, admin1=str(data.get("admin1") or "")[:80],
                                          country=str(data.get("country") or "")[:80])
        if created:
            auth.audit("location_added", place_name(loc))
        return jsonify({"location": loc, "created": created}), 201 if created else 200

    @app.delete("/api/locations/<int:location_id>")
    @auth.require("operator")
    def delete_location(location_id):
        loc = store.get_location(location_id)
        if not loc or not store.delete_location(location_id):
            return error("Location not found.", 404)
        service.forget(location_id)
        auth.audit("location_removed", place_name(loc))
        return jsonify({"deleted": True})

    @app.get("/api/locations/<int:location_id>/analysis")
    @auth.require("viewer")
    def location_analysis(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        result = localize(service.analyze_location(loc, force=request.args.get("refresh") == "1"))
        payload = {
            "location": store.get_location(location_id),
            "analysis": result,
            "shelters": service.shelters_near(loc["lat"], loc["lon"]),
            "ml": service.ml_forecast(loc),
        }
        return jsonify(payload)

    @app.post("/api/locations/<int:location_id>/simulate")
    @auth.require("viewer")
    def simulate(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        try:
            extra = float(body().get("extra_rain_mm", 0))
        except (TypeError, ValueError):
            return error("extra_rain_mm must be a number.")
        if math.isnan(extra) or not 0 <= extra <= 500:
            return error("Extra rain must be between 0 and 500 mm.")
        result = localize(service.simulate(loc, extra))
        return jsonify({k: result[k] for k in
                        ("score", "level", "level_label", "color", "headline", "factors", "metrics", "timeline")})

    @app.get("/api/locations/<int:location_id>/history")
    @auth.require("viewer")
    def history(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        days = max(1, min(120, request.args.get("days", 30, type=int)))
        return jsonify(store.history(location_id, days))

    @app.get("/api/locations/<int:location_id>/briefing")
    @auth.require("viewer")
    def briefing_route(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        return jsonify(service.briefing(loc, refresh=request.args.get("refresh") == "1", lang=lang()))

    @app.get("/api/locations/<int:location_id>/report.csv")
    @auth.require("viewer")
    def report_csv(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        a = service.analyze_location(loc)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["FloodGuard AI report", place_name(loc)])
        w.writerow(["Generated (UTC)", a["generated_at"]])
        w.writerow(["Risk score", a["score"], a["level_label"], f"confidence {a['confidence']}"])
        w.writerow(["Summary", a["headline"]])
        w.writerow([])
        w.writerow(["Driver", "Value", "Contribution (points)", "Explanation"])
        for f in a["factors"]:
            w.writerow([f["label"], f["value_text"], f["contribution"], f["detail"]])
        w.writerow([])
        w.writerow(["Date", "Risk score", "Level", "Rain (mm)", "Rain chance (%)", "River (m3/s)"])
        for d in a["timeline"]:
            w.writerow([d["date"], d["score"], d["level_label"], d["rain"], d["prob"], d["discharge"]])
        filename = f"floodguard_{loc['name'].replace(' ', '_')}.csv"
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/locations/<int:location_id>/report.pdf")
    @auth.require("viewer")
    def report_pdf(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        analysis = service.analyze_location(loc)
        pdf_bytes = build_report(loc, analysis, service.shelters_near(loc["lat"], loc["lon"]),
                                 username(), service.ml_forecast(loc))
        auth.audit("report_pdf", place_name(loc))
        filename = f"floodguard_{loc['name'].replace(' ', '_')}.pdf"
        return Response(pdf_bytes, mimetype="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.post("/api/refresh")
    @auth.require("operator")
    def refresh_all():
        service.trigger()
        return jsonify({"started": True})

    # =====================================================================
    # Machine-learning river model
    # =====================================================================
    @app.get("/api/locations/<int:location_id>/model")
    @auth.require("viewer")
    def model_info(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        key = service.river_key(loc)
        return jsonify({"key": key, "info": models.info(key) if key else None,
                        "job": models.status(key) if key else None,
                        "significant": bool(service.analyze_location(loc)["metrics"]["river_significant"])})

    @app.post("/api/locations/<int:location_id>/model/train")
    @auth.require("operator")
    def model_train(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        if not service.analyze_location(loc)["metrics"]["river_significant"]:
            return error("There is no major river near this place to model.")
        job = service.train_model(loc)
        auth.audit("model_training", place_name(loc))
        return jsonify({"job": job}), 202

    @app.delete("/api/locations/<int:location_id>/model")
    @auth.require("admin")
    def model_delete(location_id):
        loc, err = location_or_404(location_id)
        if err:
            return err
        key = service.river_key(loc)
        deleted = models.delete(key) if key else False
        service.forget(location_id)
        if deleted:
            auth.audit("model_deleted", place_name(loc))
        return jsonify({"deleted": deleted})

    # =====================================================================
    # Flood zones + shelters
    # =====================================================================
    @app.get("/api/zones")
    @auth.require("viewer")
    def zones_list():
        return jsonify({"zones": service.zones_payload(), "shelters": store.list_shelters(),
                        "kinds": {k: {"label": v[0], "points": v[1], "color": v[2]} for k, v in ZONE_KINDS.items()}})

    @app.post("/api/zones")
    @auth.require("operator")
    def zones_add():
        zone = validate_zone(body())
        created = store.add_zone(zone["name"], zone["kind"], zone["polygon"], zone["notes"], username() or "")
        auth.audit("zone_added", f"{zone['name']} ({zone['kind']})")
        return jsonify(created), 201

    @app.put("/api/zones/<int:zone_id>")
    @auth.require("operator")
    def zones_update(zone_id):
        if store.get_zone(zone_id) is None:
            return error("Zone not found.", 404)
        zone = validate_zone(body())
        updated = store.update_zone(zone_id, zone["name"], zone["kind"], zone["polygon"], zone["notes"])
        auth.audit("zone_updated", zone["name"])
        return jsonify(updated)

    @app.delete("/api/zones/<int:zone_id>")
    @auth.require("operator")
    def zones_delete(zone_id):
        zone = store.get_zone(zone_id)
        if zone is None or not store.delete_zone(zone_id):
            return error("Zone not found.", 404)
        auth.audit("zone_deleted", zone["name"])
        return jsonify({"deleted": True})

    @app.post("/api/shelters")
    @auth.require("operator")
    def shelters_add():
        data = body()
        shelter = store.add_shelter({**validate_shelter(data), "facilities": validate_facilities(data.get("facilities"))})
        auth.audit("shelter_added", shelter["name"])
        return jsonify(shelter), 201

    @app.put("/api/shelters/<int:shelter_id>")
    @auth.require("operator")
    def shelters_update(shelter_id):
        if store.get_shelter(shelter_id) is None:
            return error("Shelter not found.", 404)
        data = body()
        shelter = store.update_shelter(shelter_id, {**validate_shelter(data),
                                                    "facilities": validate_facilities(data.get("facilities"))})
        auth.audit("shelter_updated", shelter["name"])
        return jsonify(shelter)

    @app.delete("/api/shelters/<int:shelter_id>")
    @auth.require("operator")
    def shelters_delete(shelter_id):
        shelter = store.get_shelter(shelter_id)
        if shelter is None or not store.delete_shelter(shelter_id):
            return error("Shelter not found.", 404)
        auth.audit("shelter_deleted", shelter["name"])
        return jsonify({"deleted": True})

    @app.get("/api/zones.geojson")
    @auth.require("viewer")
    def zones_export():
        data = json.dumps(to_geojson(store.list_zones(), store.list_shelters()), indent=1)
        return Response(data, mimetype="application/geo+json",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_zones.geojson"'})

    @app.post("/api/zones/import")
    @auth.require("operator")
    def zones_import():
        upload = request.files.get("file")
        if upload is None:
            return error("Choose a .geojson file to import.")
        try:
            data = json.loads(upload.read().decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            return error("That file is not valid JSON.")
        default_kind = request.form.get("kind", "flood_prone")
        zones, shelters, problems = from_geojson(data, default_kind if default_kind in ZONE_KINDS else "flood_prone")
        if len(zones) + len(store.list_zones()) > 500:
            return error("Too many zones (maximum 500).")
        for z in zones:
            store.add_zone(z["name"], z["kind"], z["polygon"], z["notes"], username() or "")
        for s in shelters:
            store.add_shelter(s)
        auth.audit("zones_imported", f"{len(zones)} zones, {len(shelters)} shelters")
        return jsonify({"zones": len(zones), "shelters": len(shelters), "problems": problems[:20]})

    # =====================================================================
    # Relief: public endpoints (no account needed)
    # =====================================================================
    def public_enabled():
        return None if settings.get("public_sos_enabled") else error("The public SOS service is switched off.", 403)

    def point_args():
        if request.args.get("lat") in (None, "") or request.args.get("lon") in (None, ""):
            return None
        return coords(request.args.get("lat"), request.args.get("lon"))

    def public_camp(camp: dict) -> dict:
        keep = ("id", "name", "lat", "lon", "capacity", "occupancy", "contact", "address", "facilities",
                "distance_km", "compass", "walk_minutes", "directions_url", "free_places", "occupancy_pct",
                "state", "supply_status", "short_items")
        out = {k: camp.get(k) for k in keep}
        out["resources"] = [{k: r[k] for k in ("item", "category", "quantity", "unit", "status")}
                            for r in camp["resources"]]
        return out

    def public_sos(sos: dict) -> dict:
        return {"reference": sos["reference"], "status": sos["status"], "created_at": sos["created_at"],
                "updated_at": sos["updated_at"], "people": sos["people"], "needs": sos["needs"],
                "lat": sos["lat"], "lon": sos["lon"], "public_note": sos["public_note"],
                "team": sos["assigned_to"] if sos["status"] == "dispatched" else ""}

    @app.get("/api/public/info")
    def public_info():
        return jsonify({"enabled": bool(settings.get("public_sos_enabled")), "needs": SOS_NEEDS,
                        "facilities": FACILITIES, "categories": RESOURCE_CATEGORIES,
                        "levels": {k: {"label": v[0], "color": v[1]} for k, v in EMERGENCY_LEVELS.items()}})

    @app.get("/api/public/camps")
    def public_camps():
        off = public_enabled()
        if off:
            return off
        point = point_args()
        if point is None:
            return error("Location missing or not valid.")
        camps = service.camps_near(*point, limit=6)
        return jsonify({"camps": [public_camp(c) for c in camps],
                        "alerts": service.active_emergencies(*point)})

    @app.get("/api/public/alerts")
    def public_alerts():
        off = public_enabled()
        if off:
            return off
        point = point_args() or (None, None)
        return jsonify({"alerts": service.active_emergencies(*point)})

    @app.post("/api/public/sos")
    def public_sos_create():
        off = public_enabled()
        if off:
            return off
        ip = request.remote_addr or ""
        wait = sos_limiter.retry_after(ip)
        if wait:
            return error(f"Your request was already received. If you need to send another, wait {wait // 60 + 1} "
                         "minutes, or call 112 now.", 429)
        if store.count_sos(ACTIVE_SOS) >= MAX_ACTIVE_SOS:
            return error("The SOS queue is full. Call 112 or the NDMA helpline 1078.", 503)
        data = validate_sos(body())
        sos_limiter.fail(ip)
        sos = store.add_sos(data, secrets.token_urlsafe(18), source="public", ip=ip)
        view = service.sos_view(sos)
        service.notify_sos(view)
        store.add_audit(None, "sos_received", f"{sos['reference']} · {view['triage']['priority']}", ip)
        camps = service.camps_near(sos["lat"], sos["lon"], limit=3)
        return jsonify({"token": sos["token"], "sos": public_sos(sos),
                        "camps": [public_camp(c) for c in camps]}), 201

    @app.get("/api/public/sos/<token>")
    def public_sos_status(token):
        sos = store.get_sos_by_token(token[:64])
        if sos is None:
            return error("Request not found.", 404)
        return jsonify({"sos": public_sos(sos)})

    @app.post("/api/public/sos/<token>/safe")
    def public_sos_safe(token):
        sos = store.get_sos_by_token(token[:64])
        if sos is None:
            return error("Request not found.", 404)
        if sos["status"] in ACTIVE_SOS:
            sos = store.update_sos(sos["id"], status="cancelled",
                                   notes=(sos["notes"] + "\n" if sos["notes"] else "") + "Reporter marked themselves safe.")
            store.add_audit(None, "sos_safe", sos["reference"], request.remote_addr or "")
        return jsonify({"sos": public_sos(sos)})

    # =====================================================================
    # Relief: coordinators (camps, resources, SOS queue, emergency alerts)
    # =====================================================================
    def shelter_or_404(shelter_id: int):
        shelter = store.get_shelter(shelter_id)
        return (shelter, None) if shelter else (None, error("Camp not found.", 404))

    @app.get("/api/relief/meta")
    @auth.require("viewer")
    def relief_meta():
        return jsonify({"facilities": FACILITIES, "categories": RESOURCE_CATEGORIES, "needs": SOS_NEEDS,
                        "statuses": SOS_STATUSES,
                        "presets": [{"item": i, "category": c, "unit": u, "per_100": m} for i, c, u, m in RESOURCE_PRESETS],
                        "levels": {k: {"label": v[0], "color": v[1]} for k, v in EMERGENCY_LEVELS.items()}})

    @app.get("/api/camps")
    @auth.require("viewer")
    def camps_list():
        grouped = store.resources_by_shelter()
        camps = [camp_summary(s, grouped.get(s["id"], [])) for s in store.list_shelters()]
        totals = {}
        for camp in camps:
            for r in camp["resources"]:
                key = (r["item"].lower(), r["unit"].lower())
                entry = totals.setdefault(key, {"item": r["item"], "unit": r["unit"], "category": r["category"],
                                                "quantity": 0, "camps": 0, "short_camps": []})
                entry["quantity"] = round(entry["quantity"] + r["quantity"], 2)
                entry["camps"] += 1
                if r["status"] != "ok":
                    entry["short_camps"].append(camp["name"])
        open_camps = [c for c in camps if c["active"]]
        return jsonify({
            "camps": camps,
            "totals": sorted(totals.values(), key=lambda e: (e["category"], e["item"].lower())),
            "summary": {
                "camps": len(camps), "open": len(open_camps),
                "capacity": sum(c["capacity"] or 0 for c in open_camps),
                "occupancy": sum(c["occupancy"] or 0 for c in open_camps),
                "short": sum(1 for c in camps if c["short_items"]),
            },
        })

    @app.get("/api/camps/near")
    @auth.require("viewer")
    def camps_near():
        point = point_args()
        if point is None:
            return error("Location missing or not valid.")
        return jsonify({"camps": service.camps_near(*point, limit=8, max_km=150)})

    @app.get("/api/shelters/<int:shelter_id>/resources")
    @auth.require("viewer")
    def resources_list(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        return jsonify(camp_summary(shelter, store.list_resources(shelter_id)))

    @app.post("/api/shelters/<int:shelter_id>/resources")
    @auth.require("operator")
    def resources_add(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        data = body()
        items = data.get("items") if isinstance(data.get("items"), list) else [data]
        if len(items) > 50 or len(store.list_resources(shelter_id)) + len(items) > 200:
            return error("Too many resource lines for one camp (maximum 200).")
        clean = [validate_resource(i) for i in items]
        created = [describe_resource(store.add_resource(shelter_id, r, username() or "")) for r in clean]
        auth.audit("resources_added", f"{shelter['name']}: " + ", ".join(r["item"] for r in created)[:200])
        return jsonify({"resources": created}), 201

    @app.put("/api/resources/<int:resource_id>")
    @auth.require("operator")
    def resources_update(resource_id):
        old = store.get_resource(resource_id)
        if old is None:
            return error("Resource not found.", 404)
        res = store.update_resource(resource_id, validate_resource(body()), username() or "")
        auth.audit("resource_updated", f"{res['item']}: {old['quantity']:g} → {res['quantity']:g} {res['unit']}")
        return jsonify(describe_resource(res))

    @app.post("/api/resources/<int:resource_id>/adjust")
    @auth.require("operator")
    def resources_adjust(resource_id):
        old = store.get_resource(resource_id)
        if old is None:
            return error("Resource not found.", 404)
        try:
            delta = float(body().get("delta"))
        except (TypeError, ValueError):
            return error("Delta must be a number.")
        if not -1e9 <= delta <= 1e9 or delta != delta:
            return error("Delta is out of range.")
        res = store.adjust_resource(resource_id, delta, username() or "")
        auth.audit("resource_adjusted", f"{res['item']}: {delta:+g} {res['unit']} (now {res['quantity']:g})")
        return jsonify(describe_resource(res))

    @app.delete("/api/resources/<int:resource_id>")
    @auth.require("operator")
    def resources_delete(resource_id):
        res = store.get_resource(resource_id)
        if res is None or not store.delete_resource(resource_id):
            return error("Resource not found.", 404)
        auth.audit("resource_deleted", res["item"])
        return jsonify({"deleted": True})

    @app.post("/api/shelters/<int:shelter_id>/occupancy")
    @auth.require("operator")
    def shelter_occupancy(shelter_id):
        shelter, err = shelter_or_404(shelter_id)
        if err:
            return err
        occupancy = validate_occupancy(body().get("occupancy"), shelter["capacity"])
        shelter = store.set_occupancy(shelter_id, occupancy)
        auth.audit("occupancy_updated", f"{shelter['name']}: {occupancy}/{shelter['capacity'] or '?'}")
        return jsonify(camp_summary(shelter, store.list_resources(shelter_id)))

    @app.get("/api/sos")
    @auth.require("viewer")
    def sos_list():
        which = request.args.get("status", "active")
        statuses = {"active": ACTIVE_SOS, "closed": ("resolved", "cancelled"), "all": None}.get(
            which, (which,) if which in SOS_STATUSES else ACTIVE_SOS)
        queue_ = service.sos_queue(statuses)
        if not auth.current_user() or auth.current_user()["role"] == "viewer":
            for item in queue_:            # viewers see the situation, not people's contact details
                item["phone"] = ""
                item["notes"] = ""
        return jsonify({"sos": queue_, "counts": {s: store.count_sos((s,)) for s in SOS_STATUSES}})

    @app.post("/api/sos")
    @auth.require("operator")
    def sos_create():
        """A coordinator logs an SOS received by phone or radio."""
        sos = store.add_sos(validate_sos(body()), secrets.token_urlsafe(18), source=f"staff:{username()}",
                            ip=request.remote_addr or "")
        view = service.sos_view(sos)
        auth.audit("sos_logged", f"{sos['reference']} · {view['triage']['priority']}")
        return jsonify(view), 201

    @app.patch("/api/sos/<int:sos_id>")
    @auth.require("operator")
    def sos_update(sos_id):
        sos = store.get_sos(sos_id)
        if sos is None:
            return error("SOS request not found.", 404)
        data = body()
        fields = {}
        if "status" in data:
            check_transition(sos["status"], data["status"])
            fields["status"] = data["status"]
        for key, limit in (("assigned_to", 80), ("notes", 1000), ("public_note", 300)):
            if key in data:
                fields[key] = str(data[key] or "").strip()[:limit]
        updated = store.update_sos(sos_id, **fields)
        changes = ", ".join(f"{k}={v}" for k, v in fields.items() if k in ("status", "assigned_to"))
        auth.audit("sos_updated", f"{sos['reference']}: {changes or 'notes'}")
        return jsonify(service.sos_view(updated))

    @app.get("/api/sos.csv")
    @auth.require("operator")
    def sos_csv():
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["reference", "created_utc", "status", "priority", "score", "people", "needs", "vulnerable",
                         "name", "phone", "lat", "lon", "message", "assigned_to", "nearest_camp", "notes"])
        for v in service.sos_queue(None):
            writer.writerow([v["reference"], v["created_at"], v["status"], v["triage"]["priority"], v["triage"]["score"],
                             v["people"], " ".join(v["needs"]), "yes" if v["vulnerable"] else "", v["name"], v["phone"],
                             v["lat"], v["lon"], v["message"], v["assigned_to"],
                             (v["nearest_camp"] or {}).get("name", ""), v["notes"]])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_sos.csv"'})

    @app.get("/api/emergency")
    @auth.require("viewer")
    def emergency_list():
        return jsonify({"alerts": store.list_emergencies(limit=50)})

    @app.post("/api/emergency")
    @auth.require("operator")
    def emergency_create():
        data = validate_emergency(body())
        alert = store.add_emergency(data, username() or "")
        delivered = service.send_emergency(alert)
        auth.audit("emergency_sent", f"{alert['severity']}: {alert['title']} ({delivered} channels)")
        return jsonify({**store.get_emergency(alert["id"]), "preview": emergency_text(alert)}), 201

    @app.post("/api/emergency/<int:alert_id>/end")
    @auth.require("operator")
    def emergency_end(alert_id):
        alert = store.get_emergency(alert_id)
        if alert is None:
            return error("Alert not found.", 404)
        alert = store.end_emergency(alert_id)
        data = body()
        if data.get("all_clear") and alert["severity"] != "all_clear":
            clear = store.add_emergency({"severity": "all_clear", "title": f"All clear: {alert['title']}",
                                         "message": str(data.get("message") or "The emergency has ended. Follow local "
                                                                               "advice before returning home.")[:1000],
                                         "area": alert["area"], "expires_hours": 6,
                                         "channels": alert["channels"]}, username() or "")
            service.send_emergency(clear)
        auth.audit("emergency_ended", alert["title"])
        return jsonify(alert)

    # =====================================================================
    # Alerts
    # =====================================================================
    @app.get("/api/alerts")
    @auth.require("viewer")
    def alerts():
        limit = max(1, min(500, request.args.get("limit", 100, type=int)))
        return jsonify(store.list_alerts(limit, request.args.get("location_id", type=int)))

    @app.post("/api/alerts/<int:alert_id>/ack")
    @auth.require("operator")
    def ack(alert_id):
        return jsonify({"updated": store.acknowledge(alert_id)})

    @app.post("/api/alerts/ack-all")
    @auth.require("operator")
    def ack_all():
        count = store.acknowledge(None)
        if count:
            auth.audit("alerts_acknowledged", f"{count} alerts")
        return jsonify({"updated": count})

    @app.get("/api/alerts.csv")
    @auth.require("viewer")
    def alerts_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["time_utc", "place", "type", "level", "score", "title", "message", "acknowledged"])
        for a in store.list_alerts(5000):
            w.writerow([a["created_at"], a["location_name"], a["kind"], a["level"], a["score"],
                        a["title"], a["message"], "yes" if a["acknowledged"] else "no"])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="floodguard_alerts.csv"'})

    # =====================================================================
    # Admin tools
    # =====================================================================
    @app.get("/api/admin/audit")
    @auth.require("admin")
    def admin_audit():
        limit = max(1, min(1000, request.args.get("limit", 200, type=int)))
        return jsonify(store.list_audit(limit, request.args.get("user") or None))

    @app.get("/api/admin/health")
    @auth.require("admin")
    def admin_health():
        checks = {}
        if request.args.get("ping") == "1":
            for name in ("forecast", "flood", "geocoding", "archive"):
                checks[name] = data_sources.ping(name)
        db_path = Path(store.path)
        size = sum(p.stat().st_size for p in db_path.parent.glob(db_path.name + "*") if p.is_file())
        return jsonify({
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
            "uptime_s": round(time.time() - started),
            "data_dir": str(data_dir),
            "database_bytes": size,
            "tables": store.table_counts(),
            "cache": data_sources.cache_stats(),
            "monitor": {"cycles": service.cycles, "last_cycle": iso(service.last_cycle),
                        "next_cycle": iso(service.next_cycle), "running": service.cycle_running,
                        "error": service.last_error},
            "channels": dispatcher.status(),
            "models": models.list_models(),
            "upstream": checks,
        })

    @app.get("/api/admin/backup")
    @auth.require("admin")
    def admin_backup():
        """Zip of a consistent database copy plus settings (secrets removed)."""
        with tempfile.TemporaryDirectory() as tmp:
            db_copy = Path(tmp) / "floodguard.db"
            store.backup_to(str(db_copy))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(db_copy, "floodguard.db")
                zf.writestr("settings.json", json.dumps(settings.safe_export(), indent=2))
                zf.writestr("README.txt", "FloodGuard AI backup\n\nTo restore: stop FloodGuard, copy floodguard.db "
                            "and settings.json into the data folder, then start it again.\nSecrets (bot token, "
                            "passwords) are not included and must be entered again in Settings.\n")
                for model_file in sorted((data_dir / "models").glob("river_*.json")):
                    zf.write(model_file, f"models/{model_file.name}")
        buf.seek(0)
        auth.audit("backup_downloaded", "")
        return send_file(buf, mimetype="application/zip", as_attachment=True,
                         download_name=f"floodguard_backup_{time.strftime('%Y%m%d_%H%M')}.zip")

    return app


def main() -> None:
    if "--test" in sys.argv:
        from floodguard.selftest import run_tests
        sys.exit(0 if run_tests(create_app) else 1)
    app = create_app()
    print(f"FloodGuard AI {__version__}")
    print(f"  data folder : {DATA_DIR}")
    print(f"  dashboard   : http://{'localhost' if HOST in ('127.0.0.1', '0.0.0.0') else HOST}:{PORT}")
    if app.config["AUTH"].needs_setup():
        print("  first run   : open the dashboard to create the administrator account")
    if HOST not in ("127.0.0.1", "localhost"):
        print("  NOTE: reachable from other devices. Use strong passwords, and HTTPS (a reverse proxy) on untrusted networks.")
    try:
        from waitress import serve
        serve(app, host=HOST, port=PORT, threads=8)
    except ImportError:
        app.run(host=HOST, port=PORT, threaded=True)


if __name__ == "__main__":
    main()
