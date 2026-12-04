# FloodGuard AI

FloodGuard AI is a flood-risk monitor for cities, towns and villages. It combines live rain forecasts, soil moisture, river discharge and terrain into **one 0–100 risk score that explains itself**, watches your places in the background, and sends **Telegram, email and SMS alerts** when the risk rises.

It works for any place on Earth and needs no API keys. Version 2 adds user accounts, flood zones and evacuation shelters, a per-river machine-learning forecast, PDF reports, and a Hindi and Tamil interface.

> FloodGuard AI is a decision-support tool, **not an official warning service**. Always follow advisories from IMD, NDMA and your district administration.

## Features

| | |
|---|---|
| **Explainable risk score** | Six drivers are combined: peak daily rain, 72-hour rain, rain in the past 7 days, soil saturation, river level and elevation. Each one shows how many points it adds and why. |
| **River flood intelligence** | GloFAS river discharge forecasts are compared with 10 years of river history. A Gumbel fit turns the forecast peak into a **flood return period** (e.g. "about a 10-year flood"). |
| **River snapping** | The river grid is about 5 km. FloodGuard checks the surrounding cells and uses the main river (e.g. the Brahmaputra for Guwahati), not a small stream. |
| **Compound-risk logic** | Heavy rain on saturated ground is amplified. One extreme driver (more than 200 mm in a day, or a 25-year river peak) can't be averaged away. |
| **7-day outlook** | Daily risk, rain, chance of rain and temperature, with IMD heavy-rain thresholds. |
| **What-if simulator** | Add 0–300 mm of extra rain and see how the risk would change. |
| **AI briefing** | A plain-language summary from a local LLM (Ollama). It falls back to a built-in writer if Ollama isn't running. |
| **Background monitoring** | Every place is re-checked on a schedule, with alert escalation, cooldown and "risk eased" messages. |
| **Alerts everywhere** | In-app feed, desktop notifications, and Telegram (`/start`, `/status`, `/stop`). |
| **Interactive map** | Shows your watched places coloured by risk. Click anywhere to check that spot. |
| **History and reports** | Risk history (7, 30 or 90 days), a CSV report per place, and a CSV export of all alerts. |
| **Accounts and roles** | Sign-in with three roles: *viewer* (looks), *operator* (manages places, zones, alerts, models), *admin* (users, settings, audit log, backups). First run creates the administrator. Passwords are hashed, sign-in is rate-limited, and API writes are CSRF-protected. |
| **Flood zones** | Draw high-risk, flood-prone, restricted or safe zones on the map. A place inside a zone gets its score adjusted (+18 / +10 / 0 / −8 points) with the reason shown. GeoJSON import and export. |
| **Evacuation shelters** | Mark shelters with capacity and contact. Every place lists its nearest open shelters, with distance, direction, walking time and a directions link. |
| **ML river forecast** | Trains a gradient-boosting model per river on 10 years of flow and rain (ERA5), tests it on the last 2 years it never saw, and shows its accuracy (NSE, skill vs "no change", floods caught) next to GloFAS. Pure Python, runs locally in about 15 s. |
| **Reports** | A 2-page PDF risk report, a printable evacuation sheet with map and emergency numbers, and CSV exports. |
| **Languages** | English, Hindi and Tamil interface; safety advice and AI briefings in the chosen language. |
| **Locate relief camps** | Every camp records capacity, people inside, facilities (medical, food, water, charging, toilets, women & children space, accessibility, pets) and a supply inventory. *Locate camp* uses your GPS (or the map) and lists the nearest camps with free places, supplies and directions. |
| **Resource tracking** | Per-camp stock with minimum levels: items turn *low* or *out* automatically, a one-click standard relief kit sized to the camp, quick +/− stock changes, and totals across all camps showing where each item is short. |
| **Public SOS page** | `/sos` works without an account, on any phone: find the nearest camp, or send an SOS with GPS location, number of people, needs and a message. The sender gets a reference and live status ("help on the way", team name, message from coordinators) and can mark themselves safe. Rate-limited; admins can switch it off. |
| **SOS triage queue** | Coordinators see every request ranked by a transparent priority score (rescue/medical, vulnerable people, group size, inside a high-risk zone, time waiting), on the map and in a queue. They acknowledge, dispatch a team, resolve, log phone calls, and export CSV. New SOS requests notify coordinators by email/SMS (never public Telegram, because they contain phone numbers). |
| **Emergency alerts** | Broadcast an advisory, warning or *evacuate now* alert, everywhere or within a radius of a place or map point, with an expiry. It appears at once on the dashboard and the public SOS page, and goes out on Telegram, email and SMS. Ending an alert can send an "All clear". |
| **Admin tools** | User management, audit log, system health (data-source checks, alert channels, models), one-click backup, and a built-in test suite. |
| **Clean interface** | Light and dark themes, a responsive layout (desktop, tablet, phone), keyboard search (`/`), and accessible charts with labels on every colour. |

## Quick start (Windows)

```bat
setup.bat      :: one time: creates .venv and installs Flask + Waitress
run.bat        :: starts the server and opens http://localhost:8077
```

Manual install on any OS (Python 3.10 or newer):

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py                     # then open http://localhost:8077
```

On first start, open the dashboard and create the administrator account. Then search for a place (for example *Guwahati*) and press Enter to add it to your watchlist.

### Single-file version

`Flood guard.py` is this whole project in one runnable file, built from these sources:

```bash
pip install flask waitress
python "Flood guard.py"           # data goes in ./floodguard_data
```

### Tests

```bash
python app.py --test              # 49 offline tests: risk model, zones, relief/SOS, ML, auth, storage, PDF, API
```

## Telegram alerts

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot` and copy the token.
2. In FloodGuard, open **Settings → Telegram alerts**, paste the token and click **Save**.
3. Open your bot in Telegram and press **Start**. Everyone who presses Start gets the alerts.
4. Click **Send test** to check that it works.

Bot commands: `/status` shows the current risk for every place, and `/stop` unsubscribes.

> The token is stored in `data/settings.json`, which `.gitignore` excludes. Never commit it. If it leaks, send `/revoke` to @BotFather.

## AI briefing (optional)

Install [Ollama](https://ollama.com) and pull a small model:

```bash
ollama pull qwen2.5:3b
```

FloodGuard uses it automatically. You can change the model or URL in Settings. Without Ollama, briefings are written by the built-in rule engine.

## How the risk score works

| Driver | Measure | Weight |
|---|---|---|
| Peak daily rainfall | Wettest forecast day. IMD heavy / very heavy / extremely heavy are 64.5 / 115.6 / 204.5 mm | 24% |
| 72-hour rainfall | Rain over the next 3 days | 16% |
| Antecedent rain | Rain in the past 7 days | 10% |
| Soil saturation | Soil moisture in the top 27 cm. Above about 40% is saturated | 14% |
| River level | Forecast peak compared with the 90th percentile, and its Gumbel return period | 26% |
| Terrain | Elevation (low-lying land floods first) | 10% |

Each driver is scored 0–1 with piecewise-linear curves, and the scores are blended by weight. Missing drivers are skipped and the weights renormalised. The result is then adjusted in two ways:

- **Compound term:** up to +25 points when heavy rain falls on wet ground.
- **Floor:** the score is at least 85% of the river sub-score and 80% of the peak-rain sub-score.

| Level | Score |
|---|---|
| Low | 0–24 |
| Moderate | 25–49 |
| High | 50–74 |
| Severe | 75–100 |

All the thresholds are in [floodguard/risk_model.py](floodguard/risk_model.py) and are easy to tune for your region.

## Configuration

Most settings are in the **Settings** dialog (admin only): refresh interval, alert level, cooldown, zones and ML on/off, Telegram, email (SMTP), SMS (Twilio), AI and backups. Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FLOODGUARD_PORT` | `8077` | Web port |
| `FLOODGUARD_HOST` | `127.0.0.1` | Use `0.0.0.0` to open the dashboard from other devices (use strong passwords, and HTTPS through a reverse proxy on untrusted networks) |
| `FLOODGUARD_DATA_DIR` | `./data` | Database and settings location |
| `FLOODGUARD_TELEGRAM_TOKEN` | none | Bot token. Overrides the one in Settings |
| `FLOODGUARD_SMTP_PASSWORD` | none | Email password. Overrides the one in Settings |
| `FLOODGUARD_TWILIO_TOKEN` | none | Twilio auth token. Overrides the one in Settings |
| `FLOODGUARD_SECRET_KEY` | random, saved in `data/secret.key` | Session-signing key |

## Project structure

```
app.py                      Flask web server and REST API (served by Waitress)
floodguard/
  data_sources.py           Open-Meteo forecast, flood, geocoding and elevation APIs; caching; river snapping
  risk_model.py             explainable risk engine, return periods, 7-day outlook, advice
  service.py                analysis cache, background monitor, alert rules, history
  storage.py                SQLite: watchlist, history, alerts, Telegram subscribers
  telegram.py               Telegram bot (subscribe, status, broadcast)
  assistant.py              AI briefing through Ollama, with a rule-based fallback
  config.py                 validated settings (secrets never sent to the browser)
  auth.py                   users, roles, sessions, rate limiting, CSRF guard, audit
  zones.py                  zone geometry, score adjustment, nearest shelters, GeoJSON
  ml.py                     histogram gradient boosting, features, backtest, model store
  notify.py                 alert channels: Telegram, email (SMTP), SMS (Twilio)
  relief.py                 camps, supplies, SOS validation and triage, emergency alerts
  pdf.py                    dependency-free PDF report writer
  selftest.py               built-in test suite (python app.py --test)
templates/index.html        dashboard layout
templates/login.html        sign-in and first-run setup
templates/print.html        printable evacuation sheet
templates/sos.html          public SOS and camp-finder page (mobile first, EN/HI/TA)
static/app.css              design system (light and dark)
static/i18n.js              shared client core and English / Hindi / Tamil text
static/app.js               dashboard logic, charts (Chart.js) and map (Leaflet)
static/admin.js             user menu, users, audit log, health, settings
static/zones.js             zone drawing, shelters, zone manager
static/ml.js                ML model card
static/relief.js            SOS queue, emergency alerts, camps & supplies, locate camp
```

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Monitor status, Telegram status, watchlist |
| GET | `/api/geocode?q=` | Search places |
| GET | `/api/point?lat=&lon=` | Analyse any spot without saving it |
| GET / POST | `/api/locations` | List or add watched places |
| DELETE | `/api/locations/<id>` | Remove a place and its history |
| GET | `/api/locations/<id>/analysis[?refresh=1]` | Full risk analysis |
| POST | `/api/locations/<id>/simulate` | What-if analysis with `{"extra_rain_mm": 120}` |
| GET | `/api/locations/<id>/history?days=30` | Risk history |
| GET | `/api/locations/<id>/briefing` | AI briefing |
| GET | `/api/locations/<id>/report.csv` | CSV report |
| GET | `/api/alerts`, `/api/alerts.csv` | Alerts as JSON or CSV |
| POST | `/api/alerts/<id>/ack`, `/api/alerts/ack-all` | Acknowledge alerts |
| GET / POST | `/api/settings` | Read or update settings (admin) |
| POST | `/api/auth/setup`, `/api/auth/login`, `/api/auth/logout`, `/api/auth/password` | Accounts |
| GET / POST / PATCH / DELETE | `/api/users[/<id>]` | Manage users (admin) |
| GET / POST / PUT / DELETE | `/api/zones[/<id>]`, `/api/shelters[/<id>]` | Zones and shelters |
| GET / POST | `/api/zones.geojson`, `/api/zones/import` | GeoJSON export and import |
| GET / POST / DELETE | `/api/locations/<id>/model[/train]` | ML river model |
| GET | `/api/locations/<id>/report.pdf` | PDF report |
| POST | `/api/alerts/test/<channel>` | Send a test alert (admin) |
| GET | `/sos` | Public SOS page (no account) |
| GET / POST | `/api/public/camps`, `/api/public/alerts`, `/api/public/sos[/<token>[/safe]]` | Public camp finder, alerts and SOS |
| GET / POST / PATCH | `/api/sos[/<id>]`, `/api/sos.csv` | SOS queue (coordinators) |
| GET / POST | `/api/emergency`, `/api/emergency/<id>/end` | Emergency alerts |
| GET | `/api/camps`, `/api/camps/near?lat=&lon=` | Camp overview and nearest camps |
| GET / POST / PUT / DELETE | `/api/shelters/<id>/resources`, `/api/resources/<id>[/adjust]`, `/api/shelters/<id>/occupancy` | Camp supplies and occupancy |
| GET | `/api/admin/audit`, `/api/admin/health[?ping=1]`, `/api/admin/backup` | Admin tools |

Every write request must send the header `X-Requested-With: FloodGuard` (CSRF protection).

## Data sources and credits

- [Open-Meteo](https://open-meteo.com): weather forecast, soil moisture, geocoding and elevation (CC BY 4.0).
- [GloFAS](https://www.globalfloods.eu), through the Open-Meteo Flood API: river discharge (Copernicus Emergency Management Service).
- [OpenStreetMap](https://www.openstreetmap.org/copyright): map tiles (fine for personal use; heavy use needs your own tile server).
- [Leaflet](https://leafletjs.com) and [Chart.js](https://www.chartjs.org).

## Limitations

- The river data uses a 5 km grid and models large rivers best. Flash floods in small streams and urban waterlogging from blocked drains are judged from rainfall only.
- Forecasts are uncertain. The confidence label shows how much the data agree.
- It does not include dam releases, tides or storm surge.
