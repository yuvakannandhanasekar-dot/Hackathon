/* =====================================================================
   FloodGuard AI – dashboard
   Plain JavaScript, no build step. Uses Leaflet (map) and Chart.js.
   Loaded after i18n.js (t(), FG hooks); admin.js, zones.js and ml.js add to it.
   ===================================================================== */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];

const LEVELS = {
  low: { label: "Low", color: "#0aac23" },
  moderate: { label: "Moderate", color: "#fbb315" },
  high: { label: "High", color: "#f18a59" },
  severe: { label: "Severe", color: "#dc3c3d" },
};

const SUGGESTIONS = [
  { name: "Chennai", admin1: "Tamil Nadu", country: "India", lat: 13.0827, lon: 80.2707 },
  { name: "Mumbai", admin1: "Maharashtra", country: "India", lat: 19.076, lon: 72.8777 },
  { name: "Kochi", admin1: "Kerala", country: "India", lat: 9.9399, lon: 76.2602 },
  { name: "Guwahati", admin1: "Assam", country: "India", lat: 26.1445, lon: 91.7362 },
  { name: "Patna", admin1: "Bihar", country: "India", lat: 25.5941, lon: 85.1376 },
  { name: "Kolkata", admin1: "West Bengal", country: "India", lat: 22.5726, lon: 88.3639 },
  { name: "Dhaka", admin1: "Dhaka Division", country: "Bangladesh", lat: 23.8103, lon: 90.4125 },
  { name: "Jakarta", admin1: "DKI Jakarta", country: "Indonesia", lat: -6.2088, lon: 106.8456 },
];

const state = {
  locations: [],
  selectedId: Number(localStorage.getItem("fg-selected")) || null,
  analysis: null,
  payload: null,              // full analysis response (shelters, ML forecast)
  analysisFor: null,          // last_checked value the shown analysis belongs to
  loading: false,
  sort: localStorage.getItem("fg-sort") || "risk",
  rainView: "daily",
  historyDays: 30,
  history: [],
  charts: {},
  map: null,
  tiles: null,
  markers: new Map(),
  riverMarker: null,
  lastAlertId: null,
  status: null,
  simTimer: null,
  simSeq: 0,
};

/* ------------------------------------------------------------------ utils */
async function api(path, options = {}) {
  const opts = { ...options, headers: { "X-Requested-With": "FloodGuard", ...(options.headers || {}) } };
  if (opts.body && typeof opts.body !== "string" && !(opts.body instanceof FormData)) {
    opts.body = JSON.stringify(opts.body);
    opts.headers["Content-Type"] = "application/json";
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new Error(t("error.offline"));
  }
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && data.login) {
    location.href = "/login";   // session expired or signed out elsewhere
    throw new Error(data.error);
  }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function fmt(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return Number(value).toLocaleString(locale(), { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function relTime(iso) {
  if (!iso) return t("time.never");
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 45) return t("time.now");
  if (seconds < 3600) return t("time.min", { n: Math.round(seconds / 60) });
  if (seconds < 86400) return t("time.hours", { n: Math.round(seconds / 3600) });
  return new Date(iso).toLocaleDateString(locale(), { day: "numeric", month: "short" });
}

function parseDay(dateStr) {
  const [y, m, d] = dateStr.split("-").map(Number);
  return new Date(y, m - 1, d);
}
const dayShort = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "short" });
const dayLabel = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "short", day: "numeric" });
const dateLong = (s) => parseDay(s).toLocaleDateString(locale(), { weekday: "long", day: "numeric", month: "long" });

const chip = (level, text) => `<span class="chip ${esc(level)}">${esc(text || levelLabel(level))}</span>`;
const placeName = (loc) => [loc.admin1, loc.country].filter(Boolean).join(", ");

function toast(message, type = "info", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 300); }, ms);
}

const progress = (() => {
  const bar = document.createElement("div");
  bar.className = "loading-bar";
  let active = 0;
  return {
    start() {
      if (!bar.isConnected) document.body.append(bar);
      active += 1;
      bar.style.opacity = "1";
      bar.style.width = "35%";
      setTimeout(() => { if (active) bar.style.width = "75%"; }, 400);
    },
    done() {
      active = Math.max(0, active - 1);
      if (active) return;
      bar.style.width = "100%";
      setTimeout(() => { bar.style.opacity = "0"; bar.style.width = "0"; }, 300);
    },
  };
})();

/* ---------------------------------------------------------- weather icons */
const CLOUD = '<path d="M7 18h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 11 3.5 3.5 0 0 0 7 18z"/>';
const ICONS = {
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  partly: '<path d="M8 3v1.5M3.6 4.6l1 1M2 9h1.5M12.4 4.6l-1 1"/><path d="M5.3 11.3A3.5 3.5 0 1 1 11 7.6"/>' +
          '<path d="M9 20h8a3.5 3.5 0 0 0 .5-6.96A5 5 0 0 0 8 14a3 3 0 0 0 1 6z"/>',
  cloud: CLOUD,
  fog: '<path d="M4 9h16M3 13h18M5 17h14"/>',
  drizzle: '<path d="M7 15h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 8 3.5 3.5 0 0 0 7 15z"/><path d="M9 18v1M13 18v1M17 18v1"/>',
  rain: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M8 17l-1 3M12 17l-1 3M16 17l-1 3"/>',
  storm: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M12.5 14l-2 4h3l-2 4"/>',
  snow: '<path d="M7 14h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.1 7 3.5 3.5 0 0 0 7 14z"/><path d="M8 18h.01M12 20h.01M16 18h.01M10 22h.01M14 22h.01"/>',
};
function weatherIcon(code) {
  let key = "cloud", text = "Cloudy";
  if (code === 0) [key, text] = ["sun", "Clear"];
  else if (code <= 2) [key, text] = ["partly", "Partly cloudy"];
  else if (code === 3) [key, text] = ["cloud", "Overcast"];
  else if (code === 45 || code === 48) [key, text] = ["fog", "Fog"];
  else if (code >= 51 && code <= 57) [key, text] = ["drizzle", "Drizzle"];
  else if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) [key, text] = ["rain", code >= 65 || code === 82 ? "Heavy rain" : "Rain"];
  else if ((code >= 71 && code <= 77) || code === 85 || code === 86) [key, text] = ["snow", "Snow"];
  else if (code >= 95) [key, text] = ["storm", "Thunderstorm"];
  return { text, svg: `<svg class="d-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" role="img" aria-label="${text}">${ICONS[key]}</svg>` };
}

/* ------------------------------------------------------------------ theme */
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("fg-theme", theme);
  applyMapTiles();
  if (state.analysis) renderCharts(state.analysis);
  renderHistory();
}

/* ----------------------------------------------------------------- status */
async function loadStatus() {
  let status;
  try {
    status = await api("/api/status");
  } catch (err) {
    setMonitor("err", t("monitor.offline"));
    return;
  }
  state.status = status;
  state.locations = status.locations;
  FG.emit("status", status);

  const m = status.monitor;
  if (m.running) setMonitor("busy", t("monitor.checking"));
  else if (m.error) setMonitor("err", t("monitor.failed"));
  else setMonitor("ok", m.last_cycle ? t("monitor.liveAgo", { ago: relTime(m.last_cycle) }) : t("monitor.live"));
  $("#monitor-pill").title = m.error || `Re-checks every ${m.refresh_minutes} min` +
    (m.next_cycle ? ` · next ${new Date(m.next_cycle).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` : "");

  const badge = $("#alert-badge");
  badge.hidden = !status.unacknowledged_alerts;
  badge.textContent = status.unacknowledged_alerts > 99 ? "99+" : status.unacknowledged_alerts;

  renderTelegram(status.telegram);
  renderWatchlist();
  updateMapMarkers();

  if (!state.locations.length) {
    showEmpty();
    return;
  }
  const selected = state.locations.find((l) => l.id === state.selectedId);
  if (!selected) {
    selectLocation(sortedLocations()[0].id);
  } else if ($("#dashboard").hidden) {
    selectLocation(selected.id);     // page just loaded with a remembered place
  } else if (state.analysis && selected.last_checked && selected.last_checked !== state.analysisFor && !state.loading) {
    loadAnalysis({ quiet: true });   // the background monitor has newer data
  }
}

function setMonitor(kind, text) {
  $("#monitor-pill").className = `pill ${kind}`;
  $("#monitor-text").textContent = text;
}

function renderTelegram(tg) {
  const logo = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.9 4.3 18.7 19.4c-.2 1-.9 1.3-1.7.8l-4.8-3.5-2.3 2.2c-.3.3-.5.5-1 .5l.3-4.9 8.9-8c.4-.3-.1-.5-.6-.2L6.5 13.2l-4.7-1.5c-1-.3-1-1 .2-1.5l18.4-7.1c.9-.3 1.6.2 1.5 1.2z"/></svg>';
  let body;
  if (tg.connected) {
    body = `<div class="t-head">${logo}${t("tg.on")}</div>
      <p><a href="${esc(tg.link)}" target="_blank" rel="noopener">@${esc(tg.username)}</a> ·
      ${t("tg.subscribers", { n: tg.subscribers })} ${t("tg.howto")}</p>`;
  } else if (tg.enabled) {
    body = `<div class="t-head">${logo}${t("tg.notConnected")}</div><p>${esc(tg.error || t("tg.connecting"))}</p>`;
  } else {
    body = `<div class="t-head">${logo}${t("tg.off")}</div>
      <p>${t("tg.offHint")} ${FG.can("admin") ? `<a href="#" data-open-settings>${t("tg.setup")}</a>` : ""}</p>`;
  }
  if ("Notification" in window && Notification.permission === "default") {
    body += `<p style="margin-top:6px"><a href="#" data-enable-notify>${t("notify.enable")}</a></p>`;
  }
  $("#telegram-card").innerHTML = body;
}

/* -------------------------------------------------------------- watchlist */
function sortedLocations() {
  const list = [...state.locations];
  if (state.sort === "risk") list.sort((a, b) => (b.last_score ?? -1) - (a.last_score ?? -1) || a.name.localeCompare(b.name));
  else list.sort((a, b) => a.name.localeCompare(b.name));
  return list;
}

function renderWatchlist() {
  const el = $("#watchlist");
  if (!state.locations.length) {
    el.innerHTML = `<div class="watch-empty">${t("watchlist.empty")}</div>`;
    return;
  }
  el.innerHTML = sortedLocations().map((loc) => `
    <button class="watch-item ${loc.id === state.selectedId ? "active" : ""}" data-id="${loc.id}">
      <span class="w-name">${esc(loc.name)}</span>
      <span class="w-score">
        <span class="w-num">${loc.last_score ?? "–"}</span>
        ${loc.last_level ? chip(loc.last_level) : `<span class="chip">${t("pending")}</span>`}
      </span>
      <span class="w-sub">${esc(placeName(loc) || `${loc.lat.toFixed(2)}, ${loc.lon.toFixed(2)}`)}</span>
    </button>`).join("");
}

async function addLocation(place) {
  progress.start();
  try {
    const res = await api("/api/locations", { method: "POST", body: place });
    toast(res.created ? t("toast.watching", { name: place.name }) : t("toast.already", { name: place.name }), "success");
    await loadStatus();
    selectLocation(res.location.id);
  } catch (err) {
    toast(err.message, "error");
  } finally {
    progress.done();
  }
}

async function removeLocation() {
  const loc = state.locations.find((l) => l.id === state.selectedId);
  if (!loc || !confirm(t("confirm.remove", { name: loc.name }))) return;
  try {
    await api(`/api/locations/${loc.id}`, { method: "DELETE" });
    toast(t("toast.removed", { name: loc.name }));
    state.selectedId = null;
    state.analysis = null;
    await loadStatus();
    loadAlerts();
  } catch (err) {
    toast(err.message, "error");
  }
}

function showEmpty() {
  $("#dashboard").hidden = true;
  $("#empty-state").hidden = false;
  $("#suggestions").innerHTML = SUGGESTIONS.map((s, i) =>
    `<button class="btn" data-suggest="${i}">${esc(s.name)}<span class="muted small">${esc(s.country)}</span></button>`).join("");
}

function selectLocation(id) {
  if (state.selectedId !== id) {
    state.analysis = null;
    state.payload = null;
    state.history = [];
  }
  state.selectedId = id;
  localStorage.setItem("fg-selected", id);
  $("#empty-state").hidden = true;
  $("#dashboard").hidden = false;
  renderWatchlist();
  resetSimulator();
  initMap();
  loadAnalysis();
  loadHistory();
  $("#main").scrollTo({ top: 0 });
  $("#alerts-panel").classList.remove("open");
  FG.emit("select", id);
}

/* --------------------------------------------------------------- analysis */
async function loadAnalysis({ refresh = false, quiet = false } = {}) {
  const id = state.selectedId;
  if (!id) return;
  const loc = state.locations.find((l) => l.id === id);
  if (loc && !state.analysis) renderPlaceholder(loc);
  state.loading = true;
  if (!quiet) progress.start();
  try {
    const res = await api(`/api/locations/${id}/analysis?lang=${FG.lang}${refresh ? "&refresh=1" : ""}`);
    if (id !== state.selectedId) return;   // user switched place meanwhile
    state.analysis = res.analysis;
    state.payload = res;
    state.analysisFor = res.location.last_checked;
    const i = state.locations.findIndex((l) => l.id === id);
    if (i >= 0) state.locations[i] = res.location;
    renderWatchlist();
    updateMapMarkers();
    renderAnalysis(res.location, res.analysis);
    FG.emit("analysis", res);
    loadBriefing();
    if (refresh) { toast(t("toast.updated", { name: res.location.name }), "success", 2500); loadAlerts(); loadHistory(); }
  } catch (err) {
    if (!quiet) toast(err.message, "error", 6000);
    if (!state.analysis) $("#headline").textContent = err.message;
  } finally {
    state.loading = false;
    if (!quiet) progress.done();
  }
}

function renderPlaceholder(loc) {
  $("#loc-name").textContent = loc.name;
  $("#loc-meta").textContent = placeName(loc);
  $("#gauge-score").textContent = "…";
  $("#gauge-value").setAttribute("stroke-dasharray", "0 100");
  $("#risk-chip").className = "chip big";
  $("#risk-chip").textContent = t("analysing");
  $("#confidence").textContent = "–";
  $("#headline").textContent = t("fetching");
  $("#zone-note").hidden = true;
  $("#updated").textContent = "";
  $("#factors").innerHTML = Array.from({ length: 6 }, () => '<li><span class="skeleton"></span></li>').join("");
  $("#kpis").innerHTML = "";
  $("#timeline").innerHTML = "";
  $("#actions").innerHTML = "";
  $("#briefing").innerHTML = '<span class="skeleton"></span><span class="skeleton"></span><span class="skeleton" style="width:60%"></span>';
  $("#briefing-source").textContent = "";
}

function renderAnalysis(loc, a) {
  $("#loc-name").textContent = loc.name;
  const coords = `${Math.abs(loc.lat).toFixed(3)}°${loc.lat >= 0 ? "N" : "S"} ${Math.abs(loc.lon).toFixed(3)}°${loc.lon >= 0 ? "E" : "W"}`;
  const elev = a.metrics.elevation != null ? ` · ${t("elevation", { m: fmt(a.metrics.elevation) })}` : "";
  $("#loc-meta").textContent = [placeName(loc), coords].filter(Boolean).join(" · ") + elev;
  $("#report-btn").href = `/api/locations/${loc.id}/report.csv`;
  $("#pdf-btn").href = `/api/locations/${loc.id}/report.pdf`;
  $("#print-btn").href = `/print/${loc.id}`;

  // gauge
  $("#gauge-score").textContent = a.score;
  const arc = $("#gauge-value");
  arc.style.stroke = a.color;
  requestAnimationFrame(() => arc.setAttribute("stroke-dasharray", `${Math.max(a.score, 1)} 100`));
  $("#gauge-label").textContent = t("gauge.label", { score: a.score, level: levelLabel(a.level) });
  $("#gauge-cap").textContent = t("gauge.cap");
  const riskChip = $("#risk-chip");
  riskChip.className = `chip big ${a.level}`;
  riskChip.textContent = t("risk.chip", { level: levelLabel(a.level) });
  $("#confidence").textContent = t("confidence", { c: t(`conf.${a.confidence.toLowerCase()}`) });
  $("#headline").textContent = a.headline;
  const tz = a.timezone_abbr ? ` · ${t("localTime", { tz: a.timezone_abbr })}` : "";
  $("#updated").textContent = t("updated", { time: new Date(a.generated_at).toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" }) }) + tz;

  renderFactors(a.factors);
  renderKpis(a);
  renderTimeline(a.timeline);
  renderCharts(a);
  $("#actions").innerHTML = a.actions.map((t) => `<li>${esc(t)}</li>`).join("");
  focusMap(loc, a);
}

function renderFactors(factors) {
  $("#factors").innerHTML = factors.map((f) => {
    const width = f.available ? Math.round((f.sub ?? 0) * 100) : 0;
    return `<li class="factor ${f.available ? "" : "na"} ${f.key === "compound" ? "compound" : ""}" title="${esc(f.detail)}">
      <span class="f-label">${esc(f.label)} <span class="f-value">${esc(f.value_text)}</span></span>
      <span class="f-pts">${f.available ? `+${fmt(f.contribution, 1)}` : "n/a"}</span>
      <span class="f-bar" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${width}"
            aria-label="${esc(f.label)} severity"><span style="width:${width}%"></span></span>
    </li>`;
  }).join("");
}

function renderKpis(a) {
  const m = a.metrics;
  const soilState = m.soil_moisture == null ? "" : t(m.soil_moisture >= 0.4 ? "soil.saturated" : m.soil_moisture >= 0.3 ? "soil.wet" : m.soil_moisture >= 0.2 ? "soil.moist" : "soil.dry");
  const rp = m.return_period;
  const items = [
    { label: t("kpi.rain24"), value: fmt(m.rain_24h, 1), unit: "mm", sub: m.max_prob_72h != null ? t("kpi.rain24sub", { p: m.max_prob_72h }) : "" },
    { label: t("kpi.rain72"), value: fmt(m.rain_72h, 1), unit: "mm", sub: m.max_daily_date ? t("kpi.rain72sub", { mm: fmt(m.max_daily), day: dayShort(m.max_daily_date) }) : "" },
    { label: t("kpi.past7"), value: fmt(m.rain_past_7d, 1), unit: "mm", sub: t("kpi.past7sub") },
    { label: t("kpi.soil"), value: m.soil_moisture == null ? "–" : fmt(m.soil_moisture * 100), unit: m.soil_moisture == null ? "" : "%", sub: soilState },
    m.river_significant
      ? { label: t("kpi.river"), value: fmt(m.river_peak, m.river_peak < 10 ? 1 : 0), unit: "m³/s", sub: m.river_peak_date ? t("kpi.riverSub", { day: dayShort(m.river_peak_date), now: fmt(m.river_current, m.river_current < 10 ? 1 : 0) }) : "" }
      : { label: t("kpi.riverNone"), value: t("kpi.none"), unit: "", sub: t("kpi.noRiver") },
    { label: t("kpi.return"), value: rp == null ? "–" : rp >= 100 ? "100+" : rp < 2 ? "<2" : fmt(rp), unit: rp == null ? "" : t("unit.yr"), sub: rp == null ? t("kpi.returnNone") : t("kpi.returnSub") },
  ];
  $("#kpis").innerHTML = items.map((k) => `
    <div class="kpi"><div class="k-label">${esc(k.label)}</div>
      <div class="k-value">${esc(k.value)}${k.unit ? `<small>${esc(k.unit)}</small>` : ""}</div>
      <div class="k-sub" title="${esc(k.sub)}">${esc(k.sub)}</div></div>`).join("");
}

function renderTimeline(days) {
  $("#timeline").innerHTML = days.map((d, i) => {
    const icon = weatherIcon(d.code);
    return `<div class="day ${i === 0 ? "today" : ""}" style="--lvl:${d.color}"
                 title="${esc(dateLong(d.date))}: ${esc(icon.text)}, ${esc(t("risk.chip", { level: levelLabel(d.level) }))} (${d.score}/100)">
      <span class="d-name">${i === 0 ? t("today") : esc(dayShort(d.date))}</span>
      <span class="d-date">${esc(parseDay(d.date).toLocaleDateString(locale(), { day: "numeric", month: "short" }))}</span>
      ${icon.svg}
      <span class="d-rain">${fmt(d.rain, d.rain < 10 ? 1 : 0)}<small> mm</small></span>
      <span class="d-meta">${d.prob != null ? t("chance", { p: d.prob }) : "&nbsp;"}</span>
      <span class="d-meta">${d.tmax != null ? `${fmt(d.tmax)}° / ${fmt(d.tmin)}°` : ""}</span>
      ${chip(d.level, `${levelLabel(d.level)} ${d.score}`)}
    </div>`;
  }).join("");
}

/* ----------------------------------------------------------------- charts */
function chartTheme() {
  return {
    text: cssVar("--text-2"),
    grid: cssVar("--grid"),
    accent: cssVar("--accent"),
    past: cssVar("--past"),
    surface: cssVar("--surface"),
    textMain: cssVar("--text"),
    border: cssVar("--border"),
    ml: cssVar("--ml"),
  };
}

function baseOptions(t, extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 500 },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false, labels: { color: t.text, boxWidth: 12, boxHeight: 12, usePointStyle: true, pointStyle: "rectRounded" } },
      tooltip: {
        backgroundColor: t.surface, titleColor: t.textMain, bodyColor: t.textMain, borderColor: t.border,
        borderWidth: 1, padding: 10, cornerRadius: 8, displayColors: true, boxPadding: 4,
      },
    },
    scales: {
      x: { grid: { display: false }, border: { color: t.border }, ticks: { color: t.text, maxRotation: 0, autoSkipPadding: 12 } },
      y: { beginAtZero: true, grid: { color: t.grid }, border: { display: false }, ticks: { color: t.text, maxTicksLimit: 6 } },
    },
    ...extra,
  };
}

// Dashed "Today" divider between measured and forecast values.
const todayLine = {
  id: "todayLine",
  afterDatasetsDraw(chart, _args, opts) {
    if (opts.index == null || opts.index < 0) return;
    const x = chart.scales.x;
    const pos = opts.between ? (x.getPixelForValue(opts.index - 1) + x.getPixelForValue(opts.index)) / 2 : x.getPixelForValue(opts.index);
    if (!Number.isFinite(pos)) return;
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = opts.color;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pos, top); ctx.lineTo(pos, bottom); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = opts.color;
    ctx.font = "600 11px " + getComputedStyle(document.body).fontFamily;
    ctx.fillText("Forecast →", pos + 6, top + 11);
    ctx.restore();
  },
};

// Horizontal reference lines with direct labels (risk thresholds, river levels).
const refLines = {
  id: "refLines",
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts.lines?.length) return;
    const y = chart.scales.y;
    const { left, right, top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.font = "600 11px " + getComputedStyle(document.body).fontFamily;
    for (const line of opts.lines) {
      const py = y.getPixelForValue(line.value);
      if (py < top - 1 || py > bottom + 1) continue;
      ctx.strokeStyle = line.color;
      ctx.setLineDash(line.dash || [5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(right, py); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.textColor;
      ctx.textAlign = "right";
      ctx.fillText(line.label, right - 4, py - 5);
    }
    ctx.restore();
  },
};

function makeChart(key, canvasId, config) {
  if (!window.Chart) return;
  state.charts[key]?.destroy();
  state.charts[key] = new Chart($(canvasId), config);
}

function renderCharts(a) {
  renderRainChart(a);
  renderRiverChart(a);
}

function renderRainChart(a) {
  const t = chartTheme();
  if (state.rainView === "hourly") {
    const h = a.series.hourly;
    $("#rain-title").textContent = t2("rain.hourlyTitle");
    $("#rain-note").textContent = t2("rain.hourlyNote");
    makeChart("rain", "#rain-chart", {
      type: "bar",
      data: {
        labels: h.times.map((s) => {
          const d = new Date(s);
          return d.getHours() === 0 ? d.toLocaleDateString(locale(), { weekday: "short" }) : `${String(d.getHours()).padStart(2, "0")}:00`;
        }),
        datasets: [{ label: "Rain", data: h.rain, backgroundColor: t.accent, borderRadius: 3, borderSkipped: "start", barPercentage: 0.9, categoryPercentage: 0.9 }],
      },
      options: baseOptions(t, {
        plugins: {
          ...baseOptions(t).plugins,
          tooltip: {
            ...baseOptions(t).plugins.tooltip,
            callbacks: {
              title: (items) => new Date(h.times[items[0].dataIndex]).toLocaleString(locale(), { weekday: "short", hour: "2-digit", minute: "2-digit" }),
              label: (item) => ` ${fmt(item.raw, 1)} mm` + (h.prob[item.dataIndex] != null ? ` · ${t2("chance", { p: h.prob[item.dataIndex] })}` : ""),
            },
          },
        },
        scales: { ...baseOptions(t).scales, x: { ...baseOptions(t).scales.x, ticks: { color: t.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } } },
      }),
    });
    return;
  }
  const d = a.series.daily;
  $("#rain-title").textContent = t2("rain.dailyTitle");
  $("#rain-note").textContent = t2("rain.dailyNote");
  makeChart("rain", "#rain-chart", {
    type: "bar",
    data: {
      labels: d.dates.map(dayLabel),
      datasets: [{
        label: "Rain",
        data: d.rain,
        backgroundColor: d.dates.map((_, i) => (i < d.today_index ? t.past : t.accent)),
        borderRadius: 4, borderSkipped: "start", barPercentage: 0.8, categoryPercentage: 0.85,
      }],
    },
    plugins: [todayLine, refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        todayLine: { index: d.today_index, between: true, color: t.text },
        refLines: {
          textColor: t.text,
          lines: Math.max(...d.rain) >= 40 ? [{ value: 64.5, label: t2("rain.heavyLine"), color: t.text, dash: [3, 4] }] : [],
        },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          callbacks: {
            title: (items) => dateLong(d.dates[items[0].dataIndex]),
            label: (item) => ` ${fmt(item.raw, 1)} mm ${item.dataIndex < d.today_index ? t2("rain.measured") : t2("rain.forecast")}`,
            afterLabel: (item) => (item.dataIndex >= d.today_index && d.prob[item.dataIndex] != null ? ` ${t2("chance", { p: d.prob[item.dataIndex] })}` : ""),
          },
        },
      },
    }),
  });
}

// The ML forecast as an extra line, aligned to the river chart's dates.
function mlDataset(r, theme) {
  const ml = state.payload?.ml;
  if (!ml) return [];
  const byDate = Object.fromEntries(ml.dates.map((d, i) => [d, ml.q[i]]));
  // start the line at today's flow so it joins the GloFAS line
  const data = r.dates.map((d) => (d === r.today ? ml.today_q : byDate[d] ?? null));
  return [{
    label: t2("ml.series"), data, borderColor: theme.ml, backgroundColor: theme.ml,
    borderWidth: 2, borderDash: [6, 4], pointRadius: 0, pointHoverRadius: 5, tension: 0.3, spanGaps: false,
  }];
}

function renderRiverChart(a) {
  const r = a.series.river;
  const m = a.metrics;
  const canvas = $("#river-chart");
  const note = $("#river-note");
  const badge = $("#river-badge");
  if (!r || !m.river_significant) {
    state.charts.river?.destroy();
    delete state.charts.river;
    canvas.parentElement.hidden = true;
    badge.hidden = true;
    note.textContent = r ? t2("river.noneNote") : t2("river.unavailable");
    return;
  }
  canvas.parentElement.hidden = false;
  const t = chartTheme();
  const todayIdx = r.dates.indexOf(r.today);
  const bandFill = getComputedStyle(document.documentElement).getPropertyValue("--accent-soft").trim();
  const flows = r.discharge.filter((v) => v != null);
  const mlValues = state.payload?.ml?.q || [];
  const maxFlow = Math.max(...flows, ...(r.max.filter((v) => v != null)), ...mlValues);
  const lines = [];
  if (r.clim_p90) lines.push({ value: r.clim_p90, label: t2("river.p90"), color: LEVELS.high.color });
  if (r.clim_p99 && r.clim_p99 <= maxFlow * 1.6) lines.push({ value: r.clim_p99, label: t2("river.p99"), color: LEVELS.severe.color });

  makeChart("river", "#river-chart", {
    type: "line",
    data: {
      labels: r.dates.map(dayLabel),
      datasets: [
        { label: "Likely range low", data: r.p25, borderWidth: 0, pointRadius: 0, fill: false, spanGaps: false },
        { label: t2("river.band"), data: r.p75, borderWidth: 0, pointRadius: 0, backgroundColor: bandFill, fill: "-1", spanGaps: false },
        ...mlDataset(r, t),
        {
          label: t2("river.series"), data: r.discharge, borderColor: t.accent, backgroundColor: t.accent,
          borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, pointHoverBorderWidth: 2, pointHoverBorderColor: t.surface,
          tension: 0.3, spanGaps: true,
        },
      ],
    },
    plugins: [todayLine, refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        legend: {
          display: true, position: "bottom",
          labels: { ...baseOptions(t).plugins.legend.labels, filter: (item) => item.datasetIndex !== 0 },
        },
        todayLine: { index: todayIdx, between: false, color: t.text },
        refLines: { textColor: t.text, lines },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          filter: (item) => item.datasetIndex !== 0 && item.raw != null,
          callbacks: {
            title: (items) => dateLong(r.dates[items[0].dataIndex]),
            label: (item) => item.datasetIndex === 1
              ? ` ${t2("river.range")}: ${fmt(r.p25[item.dataIndex], 0)}–${fmt(item.raw, 0)} m³/s`
              : ` ${item.dataset.label}: ${fmt(item.raw, item.raw < 10 ? 1 : 0)} m³/s`,
          },
        },
      },
      scales: {
        ...baseOptions(t).scales,
        y: { ...baseOptions(t).scales.y, suggestedMax: Math.max(maxFlow, r.clim_p90 || 0) * 1.1 },
      },
    }),
  });

  if (m.return_period != null) {
    badge.hidden = false;
    badge.textContent = m.return_period >= 2 ? t2("river.badge", { n: m.return_period >= 100 ? "100+" : fmt(m.return_period) }) : t2("river.normal");
  } else badge.hidden = true;
  const pct = m.river_ratio != null ? ` ${t2("river.pct", { p: fmt(m.river_ratio * 100) })}` : "";
  const mlNote = state.payload?.ml ? ` ${t2("river.mlNote")}` : "";
  note.textContent = t2("river.note") + pct + mlNote;
}

/* ---------------------------------------------------------------- history */
async function loadHistory() {
  const id = state.selectedId;
  if (!id) return;
  try {
    const rows = await api(`/api/locations/${id}/history?days=${state.historyDays}`);
    if (id !== state.selectedId) return;
    state.history = rows;
    renderHistory();
  } catch { /* history is optional */ }
}

function renderHistory() {
  const rows = state.history;
  const note = $("#history-note");
  const box = $("#history-chart").parentElement;
  const minutes = state.status?.monitor.refresh_minutes ?? 30;
  if (!rows || rows.length < 2) {
    state.charts.history?.destroy();
    delete state.charts.history;
    box.hidden = true;
    note.textContent = t2("history.empty", { n: minutes });
    return;
  }
  box.hidden = false;
  const t = chartTheme();
  const multiDay = (Date.parse(rows.at(-1).created_at) - Date.parse(rows[0].created_at)) > 36 * 3600e3;
  makeChart("history", "#history-chart", {
    type: "line",
    data: {
      labels: rows.map((r) => new Date(r.created_at).toLocaleString(locale(), multiDay ? { day: "numeric", month: "short" } : { hour: "2-digit", minute: "2-digit" })),
      datasets: [{
        label: "Risk score", data: rows.map((r) => r.score), borderColor: t.accent, borderWidth: 2,
        pointRadius: rows.length > 60 ? 0 : 3, pointHoverRadius: 5, pointBackgroundColor: t.accent,
        pointBorderColor: t.surface, tension: 0.25, fill: false,
      }],
    },
    plugins: [refLines],
    options: baseOptions(t, {
      plugins: {
        ...baseOptions(t).plugins,
        refLines: {
          textColor: t.text,
          lines: [
            { value: 25, label: levelLabel("moderate"), color: LEVELS.moderate.color, dash: [2, 4] },
            { value: 50, label: levelLabel("high"), color: LEVELS.high.color, dash: [2, 4] },
            { value: 75, label: levelLabel("severe"), color: LEVELS.severe.color, dash: [2, 4] },
          ],
        },
        tooltip: {
          ...baseOptions(t).plugins.tooltip,
          callbacks: {
            title: (items) => new Date(rows[items[0].dataIndex].created_at).toLocaleString(),
            label: (item) => {
              const r = rows[item.dataIndex];
              return [` ${t2("history.risk", { score: r.score, level: levelLabel(r.level) })}`, ` ${t2("kpi.rain24")}: ${fmt(r.rain_24h, 1)} mm`];
            },
          },
        },
      },
      scales: {
        x: { ...baseOptions(t).scales.x, ticks: { color: t.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
        y: { ...baseOptions(t).scales.y, min: 0, max: 100, ticks: { color: t.text, stepSize: 25 } },
      },
    }),
  });
  const peak = rows.reduce((best, r) => (r.score > best.score ? r : best), rows[0]);
  note.textContent = t2("history.note", { n: rows.length, days: state.historyDays, score: peak.score,
    when: new Date(peak.created_at).toLocaleString(locale(), { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) });
}

/* --------------------------------------------------------------- briefing */
async function loadBriefing(refresh = false) {
  const id = state.selectedId;
  const el = $("#briefing");
  const btn = $("#briefing-btn");
  el.innerHTML = '<span class="skeleton"></span><span class="skeleton"></span><span class="skeleton" style="width:60%"></span>';
  $("#briefing-source").textContent = t("briefing.writing");
  btn.disabled = true;
  try {
    const res = await api(`/api/locations/${id}/briefing?lang=${FG.lang}${refresh ? "&refresh=1" : ""}`);
    if (id !== state.selectedId) return;
    el.textContent = res.text;
    $("#briefing-source").textContent = t("briefing.source", { source: res.source });
  } catch (err) {
    el.textContent = t("briefing.failed");
    $("#briefing-source").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

/* -------------------------------------------------------------- simulator */
function resetSimulator() {
  $("#sim-range").value = 0;
  $("#sim-value").textContent = "0 mm";
  $("#sim-result").textContent = t("sim.hint");
}

function onSimulate() {
  const extra = Number($("#sim-range").value);
  $("#sim-value").textContent = `${extra} mm`;
  clearTimeout(state.simTimer);
  if (!extra) { resetSimulator(); return; }
  $("#sim-result").innerHTML = '<span class="skeleton"></span><span class="skeleton" style="width:70%"></span>';
  state.simTimer = setTimeout(async () => {
    const seq = ++state.simSeq;
    try {
      const res = await api(`/api/locations/${state.selectedId}/simulate?lang=${FG.lang}`, { method: "POST", body: { extra_rain_mm: extra } });
      if (seq !== state.simSeq) return;  // a newer slider value is on its way
      const base = state.analysis?.score ?? 0;
      const delta = res.score - base;
      $("#sim-result").innerHTML = `
        <div class="sim-line"><span class="sim-num">${res.score}</span>${chip(res.level, t("risk.chip", { level: levelLabel(res.level) }))}
          <span class="sim-delta">${delta > 0 ? "▲ +" : delta < 0 ? "▼ " : "± "}${delta} pts</span></div>
        <p>${esc(res.headline)}</p>
        <p class="small">${t("sim.note", { mm: extra })}</p>`;
    } catch (err) {
      $("#sim-result").textContent = err.message;
    }
  }, 350);
}

/* ----------------------------------------------------------------- alerts */
async function loadAlerts() {
  let alerts;
  try {
    alerts = await api("/api/alerts?limit=100");
  } catch { return; }
  const el = $("#alerts");
  if (!alerts.length) {
    el.innerHTML = `<div class="alerts-empty">
      <svg viewBox="0 0 24 24"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.9 1.9 0 0 0 3.4 0"/></svg>
      <div>${t("alerts.none")}</div><div class="small">${t("alerts.noneHint")}</div></div>`;
  } else {
    el.innerHTML = alerts.map((a) => {
      const level = a.kind === "all_clear" ? "low" : a.level;
      const label = a.kind === "all_clear" ? t("alerts.allClear") : levelLabel(a.level);
      return `<div class="alert ${a.acknowledged ? "" : "unread"}" style="--lvl:${LEVELS[level]?.color}">
        <div class="a-top">${chip(level, label)}<span class="a-time" title="${esc(new Date(a.created_at).toLocaleString())}">${esc(relTime(a.created_at))}</span></div>
        <div class="a-title" data-loc="${a.location_id}">${esc(a.title)}</div>
        <p class="a-msg">${esc(a.message)}</p>
        ${a.acknowledged || !FG.can("operator") ? "" : `<button class="btn ghost small a-ack" data-ack="${a.id}">${t("alerts.markRead")}</button>`}
      </div>`;
    }).join("");
  }
  // announce new alerts that arrived since the last poll
  const newest = alerts[0]?.id ?? 0;
  if (state.lastAlertId !== null && newest > state.lastAlertId) {
    alerts.filter((a) => a.id > state.lastAlertId).reverse().forEach((a) => {
      toast(a.title, a.kind === "all_clear" ? "success" : "error", 8000);
      if ("Notification" in window && Notification.permission === "granted") {
        new Notification(`FloodGuard AI: ${a.title}`, { body: a.message });
      }
    });
  }
  state.lastAlertId = newest;
}

/* -------------------------------------------------------------------- map */
function initMap() {
  if (state.map || !window.L) return;
  state.map = L.map("map", { zoomControl: true, worldCopyJump: true }).setView([20.6, 78.9], 4);
  applyMapTiles();
  state.map.on("click", (e) => checkPoint(e.latlng));
  new ResizeObserver(() => state.map.invalidateSize()).observe($("#map"));
  updateMapMarkers();
}

function applyMapTiles() {
  if (!state.map) return;
  // OpenStreetMap tiles (free, no key). Dark mode darkens them with a CSS filter.
  if (!state.tiles) {
    state.tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, className: "map-tiles",
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(state.map);
  }
  updateMapMarkers();
}

function updateMapMarkers() {
  if (!state.map) return;
  const seen = new Set();
  const ring = cssVar("--surface") || "#fff";
  for (const loc of state.locations) {
    seen.add(loc.id);
    const color = LEVELS[loc.last_level]?.color ?? "#8a919d";
    const selected = loc.id === state.selectedId;
    const style = { radius: selected ? 11 : 8, color: ring, weight: 2, fillColor: color, fillOpacity: 1 };
    let marker = state.markers.get(loc.id);
    if (!marker) {
      marker = L.circleMarker([loc.lat, loc.lon], style).addTo(state.map);
      marker.on("click", (e) => { L.DomEvent.stopPropagation(e); selectLocation(loc.id); });
      state.markers.set(loc.id, marker);
    }
    marker.setStyle(style);
    marker.bindTooltip(`${esc(loc.name)} · ${loc.last_level ? `${levelLabel(loc.last_level)} ${loc.last_score}` : t("pending")}`,
      { className: "map-label", direction: "top", offset: [0, -8], permanent: selected });
    if (selected) marker.bringToFront();
  }
  for (const [id, marker] of state.markers) {
    if (!seen.has(id)) { marker.remove(); state.markers.delete(id); }
  }
}

function focusMap(loc, a) {
  if (!state.map) return;
  state.map.setView([loc.lat, loc.lon], 10, { animate: true });
  state.riverMarker?.remove();
  state.riverMarker = null;
  const rp = a.river_point;
  if (rp && a.metrics.river_significant && (Math.abs(rp.lat - loc.lat) > 1e-3 || Math.abs(rp.lon - loc.lon) > 1e-3)) {
    state.riverMarker = L.circleMarker([rp.lat, rp.lon], {
      radius: 6, color: cssVar("--accent"), weight: 2, fillColor: cssVar("--surface"), fillOpacity: 1, dashArray: "3 3",
    }).addTo(state.map).bindTooltip("River data point (nearest major river)", { className: "map-label", direction: "top" });
  }
  updateMapMarkers();
}

async function checkPoint(latlng) {
  const lat = Number(latlng.lat.toFixed(4));
  const lon = Number(((latlng.lng + 540) % 360 - 180).toFixed(4));
  if (FG.mapClickHandler && FG.mapClickHandler(latlng)) return;   // zone drawing / shelter placing
  const popup = L.popup().setLatLng(latlng).setContent(`<div class="popup-title">${t("map.checking")}</div><span class="skeleton"></span>`).openOn(state.map);
  try {
    const a = await api(`/api/point?lat=${lat}&lon=${lon}&lang=${FG.lang}`);
    const name = `Pin ${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}`;
    const div = document.createElement("div");
    div.innerHTML = `<div class="popup-title">${esc(name)}</div>
      <div class="popup-row"><b style="font-size:20px">${a.score}</b>${chip(a.level, t("risk.chip", { level: levelLabel(a.level) }))}</div>
      <div class="small muted" style="margin-bottom:10px">${esc(a.headline)}</div>
      ${FG.can("operator") ? `<button class="btn primary small">${t("map.addWatch")}</button>` : ""}`;
    div.querySelector("button")?.addEventListener("click", () => {
      state.map.closePopup();
      addLocation({ name, lat, lon });
    });
    popup.setContent(div);
  } catch (err) {
    popup.setContent(`<div class="popup-title">${t("map.checkFailed")}</div><div class="small muted">${esc(err.message)}</div>`);
  }
}

/* ----------------------------------------------------------------- search */
const search = { results: [], index: -1 };

const runSearch = debounce(async (query) => {
  const list = $("#search-results");
  if (query.trim().length < 2) { list.hidden = true; return; }
  try {
    search.results = await api(`/api/geocode?q=${encodeURIComponent(query)}`);
  } catch (err) {
    search.results = [];
    list.innerHTML = `<li class="r-empty">${esc(err.message)}</li>`;
    list.hidden = false;
    return;
  }
  search.index = search.results.length ? 0 : -1;
  renderSearch();
}, 250);

function renderSearch() {
  const list = $("#search-results");
  if (!search.results.length) {
    list.innerHTML = '<li class="r-empty">No places found. Try another spelling.</li>';
  } else {
    list.innerHTML = search.results.map((r, i) => `
      <li role="option" data-i="${i}" aria-selected="${i === search.index}">
        <div><div class="r-name">${esc(r.name)}</div>
        <div class="r-sub">${esc([r.admin1, r.country].filter(Boolean).join(", "))}${r.population ? ` · pop. ${fmt(r.population)}` : ""}</div></div>
        <span class="r-add">+ Watch</span>
      </li>`).join("");
  }
  list.hidden = false;
}

function pickSearch(i) {
  const r = search.results[i];
  if (!r) return;
  $("#search").value = "";
  $("#search-results").hidden = true;
  $("#search").blur();
  addLocation({ name: r.name, admin1: r.admin1, country: r.country, lat: r.lat, lon: r.lon });
}

/* ----------------------------------------------------------------- events */
function bindEvents() {
  const input = $("#search");
  input.addEventListener("input", () => runSearch(input.value));
  input.addEventListener("keydown", (e) => {
    const list = $("#search-results");
    if (list.hidden || !search.results.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const n = search.results.length;
      search.index = (search.index + (e.key === "ArrowDown" ? 1 : n - 1)) % n;
      renderSearch();
    } else if (e.key === "Enter") {
      e.preventDefault();
      pickSearch(search.index);
    }
  });
  $("#search-results").addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) { e.preventDefault(); pickSearch(Number(li.dataset.i)); }
  });
  input.addEventListener("blur", () => setTimeout(() => { $("#search-results").hidden = true; }, 120));
  input.addEventListener("focus", () => { if (input.value.trim().length >= 2 && search.results.length) renderSearch(); });

  document.addEventListener("keydown", (e) => {
    const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName);
    if (e.key === "/" && !typing) { e.preventDefault(); input.focus(); }
    if (e.key === "Escape") {
      $("#search-results").hidden = true;
      $("#alerts-panel").classList.remove("open");
    }
  });

  $("#watchlist").addEventListener("click", (e) => {
    const item = e.target.closest(".watch-item");
    if (item) selectLocation(Number(item.dataset.id));
  });
  $$(".sidebar .seg button").forEach((b) => b.addEventListener("click", () => {
    state.sort = b.dataset.sort;
    localStorage.setItem("fg-sort", state.sort);
    $$(".sidebar .seg button").forEach((x) => x.classList.toggle("on", x === b));
    renderWatchlist();
  }));
  $$(".sidebar .seg button").forEach((x) => x.classList.toggle("on", x.dataset.sort === state.sort));

  $("#suggestions").addEventListener("click", (e) => {
    const b = e.target.closest("[data-suggest]");
    if (b) addLocation(SUGGESTIONS[Number(b.dataset.suggest)]);
  });

  $("#theme-btn").addEventListener("click", () =>
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  $("#refresh-btn").addEventListener("click", async () => {
    const btn = $("#refresh-btn");
    btn.classList.add("spinning");
    try {
      await api("/api/refresh", { method: "POST" });
      toast(t("toast.rechecking"));
      setTimeout(async () => {
        await loadStatus();
        await loadAlerts();
        btn.classList.remove("spinning");
      }, 5000);
    } catch (err) {
      btn.classList.remove("spinning");
      toast(err.message, "error");
    }
  });

  $("#reload-btn").addEventListener("click", () => loadAnalysis({ refresh: true }));
  $("#remove-btn").addEventListener("click", removeLocation);
  $("#briefing-btn").addEventListener("click", () => loadBriefing(true));
  $("#sim-range").addEventListener("input", onSimulate);

  $$("[data-rain]").forEach((b) => b.addEventListener("click", () => {
    state.rainView = b.dataset.rain;
    $$("[data-rain]").forEach((x) => x.classList.toggle("on", x === b));
    if (state.analysis) renderRainChart(state.analysis);
  }));
  $$("[data-days]").forEach((b) => b.addEventListener("click", () => {
    state.historyDays = Number(b.dataset.days);
    $$("[data-days]").forEach((x) => x.classList.toggle("on", x === b));
    loadHistory();
  }));

  // alerts panel
  $("#alerts-toggle").addEventListener("click", () => $("#alerts-panel").classList.toggle("open"));
  $("#alerts").addEventListener("click", async (e) => {
    const ack = e.target.closest("[data-ack]");
    const title = e.target.closest("[data-loc]");
    if (ack) {
      await api(`/api/alerts/${ack.dataset.ack}/ack`, { method: "POST" }).catch((err) => toast(err.message, "error"));
      loadAlerts(); loadStatus();
    } else if (title && state.locations.some((l) => l.id === Number(title.dataset.loc))) {
      selectLocation(Number(title.dataset.loc));
    }
  });
  $("#ack-all").addEventListener("click", async () => {
    await api("/api/alerts/ack-all", { method: "POST" }).catch((err) => toast(err.message, "error"));
    loadAlerts(); loadStatus();
  });
  $("#telegram-card").addEventListener("click", async (e) => {
    if (e.target.closest("[data-open-settings]")) { e.preventDefault(); openSettings(); }
    if (e.target.closest("[data-enable-notify]")) {
      e.preventDefault();
      const result = await Notification.requestPermission();
      toast(result === "granted" ? t("notify.on") : t("notify.denied"), result === "granted" ? "success" : "info");
      if (state.status) renderTelegram(state.status.telegram);
    }
  });
}

/* --------------------------------------------------------------- language */
FG.on("lang", () => {
  applyI18n();
  renderWatchlist();
  updateMapMarkers();
  if (state.status) renderTelegram(state.status.telegram);
  if (state.selectedId && state.analysis) {
    loadAnalysis({ quiet: true });
    renderHistory();
  } else if (!state.locations.length) {
    showEmpty();
  }
  loadAlerts();
  resetSimulator();
});

/* ------------------------------------------------------------------- boot */
async function boot() {
  applyI18n();
  bindEvents();
  if (window.Chart) {
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.font.size = 11.5;
  } else {
    toast(t("error.charts"), "error", 8000);
  }
  if (!window.L) toast(t("error.map"), "error", 8000);
  await loadStatus();
  await loadAlerts();
  setInterval(loadStatus, 30_000);
  setInterval(loadAlerts, 30_000);
  setInterval(() => { if (state.analysis) $("#updated").title = relTime(state.analysis.generated_at); }, 60_000);
  FG.emit("boot");
}

document.addEventListener("DOMContentLoaded", boot);
