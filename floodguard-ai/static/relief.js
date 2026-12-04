/* =====================================================================
   FloodGuard AI – relief operations
   SOS queue and map layer, emergency alerts, relief camps with
   occupancy and supplies, and "locate the nearest camp".
   ===================================================================== */
"use strict";

let reliefMeta = { facilities: {}, categories: {}, needs: {}, statuses: [], presets: [], levels: {} };
const reliefState = {
  sos: [], filter: "active", counts: {}, layer: null, lastOpen: null, editing: null,
  camps: null, camp: null, locateLayer: null, emergencies: [],
};
const NEED_ICONS = { rescue: "🛟", medical: "🚑", evacuation: "🚶", food: "🍚", water: "💧", shelter: "🏠", other: "❓" };
const PRIORITY_COLORS = { critical: "var(--severe)", high: "var(--high)", normal: "var(--moderate)" };

function fmtNum(n, digits = 0) { return Number(n || 0).toLocaleString(locale(), { maximumFractionDigits: digits }); }
function needLabel(k) { return t(`need.${k}`) || reliefMeta.needs[k] || k; }
function facilityLabel(k) { return t(`fac.${k}`) || reliefMeta.facilities[k] || k; }
function categoryLabel(k) { return t(`cat.${k}`) || reliefMeta.categories[k] || k; }
function levelInfo(k) { return reliefMeta.levels[k] || { label: k, color: "#338ced" }; }
function campStateChip(state) {
  const cls = { open: "low", nearly_full: "moderate", full: "severe", closed: "" }[state] ?? "";
  return `<span class="chip ${cls}">${t(`camp.${state}`)}</span>`;
}
function stockChip(status) {
  const cls = { ok: "low", low: "moderate", out: "severe" }[status];
  return `<span class="chip ${cls}">${t(`stock.${status}`)}</span>`;
}
function occupancyBar(c) {
  if (!c.capacity) return `<span class="muted small">${fmtNum(c.occupancy)} ${t("camps.people")}</span>`;
  const pct = Math.min(100, c.occupancy_pct || 0);
  const color = c.state === "open" ? "var(--low)" : c.state === "nearly_full" ? "var(--moderate)" : "var(--severe)";
  return `<div class="occ"><div class="occ-text"><b>${fmtNum(c.occupancy)}</b> / ${fmtNum(c.capacity)} · ${t("camps.free", { n: fmtNum(c.free_places) })}</div>
    <div class="progress"><span style="width:${pct}%;background:${color}"></span></div></div>`;
}

/* ================================================================ SOS */
async function loadSos() {
  try {
    const res = await api(`/api/sos?status=${reliefState.filter}`);
    reliefState.sos = res.sos;
    reliefState.counts = res.counts;
  } catch (err) { return; }
  renderSosTable();
  renderSosLayer();
}

function sosAge(iso) { return relTime(iso); }

function renderSosTable() {
  if (!$("#sos-dialog").open) return;
  const c = reliefState.counts;
  $("#sos-counts").innerHTML = ["open", "acknowledged", "dispatched", "resolved", "cancelled"].map((s) =>
    `<span class="sos-count ${s}"><b>${c[s] || 0}</b> ${t(`sos.st.${s}`)}</span>`).join("");
  const canEdit = FG.can("operator");
  $("#sos-table").innerHTML = reliefState.sos.length ? reliefState.sos.map((s) => `
    <tr data-sos="${s.id}" class="${s.status === "open" && s.triage.priority === "critical" ? "warn-row" : ""}">
      <td><span class="prio ${s.triage.priority}" title="${esc(s.triage.reasons.join("\n"))}">${t(`sos.p.${s.triage.priority}`)} · ${s.triage.score}</span></td>
      <td><b>${esc(s.reference)}</b><div class="muted small">${sosAge(s.created_at)} · ${t("sos.peopleN", { n: s.people })}${s.vulnerable ? " · ⚠ " + t("sos.vuln") : ""}</div>
        ${s.message ? `<div class="small sos-msg">${esc(s.message)}</div>` : ""}</td>
      <td class="needs-cell">${s.needs.map((n) => `<span title="${esc(needLabel(n))}">${NEED_ICONS[n] || ""} ${esc(needLabel(n))}</span>`).join("<br>")}</td>
      <td>${esc(s.name || "–")}${s.phone ? `<div><a href="tel:${esc(s.phone.replace(/[^+\d]/g, ""))}">${esc(s.phone)}</a></div>` : ""}</td>
      <td>${s.nearest_camp ? `${esc(s.nearest_camp.name)}<div class="muted small">${fmtNum(s.nearest_camp.distance_km, 1)} km ${s.nearest_camp.compass}</div>` : "–"}</td>
      <td><span class="sos-status ${s.status}">${t(`sos.st.${s.status}`)}</span>${s.assigned_to ? `<div class="muted small">${esc(s.assigned_to)}</div>` : ""}</td>
      <td class="row-actions"><button class="btn ghost small" data-act="map">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="7" class="muted">${t("sos.none")}</td></tr>`;
}

function renderSosLayer() {
  if (!state.map) return;
  if (!reliefState.layer) reliefState.layer = L.layerGroup().addTo(state.map);
  reliefState.layer.clearLayers();
  const active = reliefState.filter === "active" ? reliefState.sos : reliefState.sos.filter((s) => ["open", "acknowledged", "dispatched"].includes(s.status));
  for (const s of active) {
    const marker = L.marker([s.lat, s.lon], {
      icon: L.divIcon({ className: "", html: `<div class="sos-pin ${s.triage.priority} ${s.status}">SOS</div>`, iconSize: [34, 20], iconAnchor: [17, 10] }),
      zIndexOffset: 1000, title: s.reference,
    });
    marker.bindTooltip(`${esc(s.reference)} · ${t(`sos.p.${s.triage.priority}`)} · ${esc(s.needs.map(needLabel).join(", "))}`, { className: "map-label", direction: "top" });
    marker.on("click", (e) => { L.DomEvent.stopPropagation(e); FG.can("operator") ? openSosEdit(s) : openSosDialog(); });
    reliefState.layer.addLayer(marker);
  }
  applySosLayerToggle();
}

function applySosLayerToggle() {
  if (!state.map || !reliefState.layer) return;
  const on = $("#layer-sos").checked;
  if (on && !state.map.hasLayer(reliefState.layer)) reliefState.layer.addTo(state.map);
  if (!on && state.map.hasLayer(reliefState.layer)) reliefState.layer.remove();
}

function openSosDialog() {
  openDialog("#sos-dialog");
  renderSosTable();
  loadSos();
}

function onSosTableClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-sos]");
  if (!act || !row) return;
  const s = reliefState.sos.find((x) => x.id === Number(row.dataset.sos));
  if (act === "edit") openSosEdit(s);
  if (act === "map") showOnMap(s.lat, s.lon, 16, "#sos-dialog");
}

function showOnMap(lat, lon, zoom, closeDialog) {
  if (closeDialog) $(closeDialog).close();
  if (!state.map) return;
  state.map.setView([lat, lon], zoom);
  $(".map-card").scrollIntoView({ behavior: "smooth", block: "center" });
}

const NEXT_STATUS = {
  open: ["acknowledged", "dispatched", "resolved", "cancelled"],
  acknowledged: ["dispatched", "resolved", "open", "cancelled"],
  dispatched: ["resolved", "acknowledged", "cancelled"],
  resolved: ["open"], cancelled: ["open"],
};

function openSosEdit(s) {
  reliefState.editing = s;
  const form = $("#sos-edit-form");
  form.reset();
  form.elements.assigned_to.value = s.assigned_to || "";
  form.elements.public_note.value = s.public_note || "";
  form.elements.notes.value = s.notes || "";
  form.dataset.status = s.status;
  $("#sos-edit-title").textContent = `${s.reference} · ${t(`sos.st.${s.status}`)}`;
  $("#sos-edit-info").innerHTML = `
    <div class="sos-info">
      <div><span class="prio ${s.triage.priority}">${t(`sos.p.${s.triage.priority}`)} · ${s.triage.score}</span>
        <span class="muted small">${sosAge(s.created_at)} · ${esc(s.source === "public" ? t("sos.fromPublic") : t("sos.fromStaff"))}</span></div>
      <div><b>${t("sos.peopleN", { n: s.people })}</b>${s.vulnerable ? ` · ⚠ ${t("sos.vuln")}` : ""} · ${s.needs.map((n) => `${NEED_ICONS[n] || ""} ${esc(needLabel(n))}`).join(", ")}</div>
      ${s.message ? `<div class="sos-msg">“${esc(s.message)}”</div>` : ""}
      <div>${esc(s.name || "")} ${s.phone ? `<a class="btn small" href="tel:${esc(s.phone.replace(/[^+\d]/g, ""))}">📞 ${esc(s.phone)}</a>` : ""}</div>
      <div class="muted small">${s.lat.toFixed(5)}, ${s.lon.toFixed(5)}${s.accuracy_m ? ` (±${fmtNum(s.accuracy_m)} m)` : ""} ·
        <a href="https://www.openstreetmap.org/?mlat=${s.lat}&mlon=${s.lon}#map=17/${s.lat}/${s.lon}" target="_blank" rel="noopener">OSM</a>
        ${s.nearest_camp ? ` · ${t("sos.nearest")}: ${esc(s.nearest_camp.name)} (${fmtNum(s.nearest_camp.distance_km, 1)} km ${s.nearest_camp.compass})` : ""}</div>
      <details class="small"><summary>${t("sos.why")}</summary><ul>${s.triage.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></details>
    </div>`;
  renderStatusButtons(s.status);
  openDialog("#sos-edit-dialog");
}

function renderStatusButtons(current) {
  const form = $("#sos-edit-form");
  $("#sos-status-buttons").innerHTML = `<span class="small muted">${t("sos.setStatus")}</span>` +
    [current, ...NEXT_STATUS[current]].map((st) =>
      `<button type="button" class="btn small ${form.dataset.status === st ? "primary" : "ghost"}" data-status="${st}">${t(`sos.st.${st}`)}</button>`).join("");
}

async function saveSosEdit(e) {
  e.preventDefault();
  const s = reliefState.editing;
  const form = e.target;
  const body = {
    assigned_to: form.elements.assigned_to.value, public_note: form.elements.public_note.value, notes: form.elements.notes.value,
  };
  if (form.dataset.status !== s.status) body.status = form.dataset.status;
  if (body.status === "dispatched" && !body.assigned_to.trim()) {
    formError(form, t("sos.needTeam")); return;
  }
  try {
    await api(`/api/sos/${s.id}`, { method: "PATCH", body });
    $("#sos-edit-dialog").close();
    toast(t("sos.saved", { ref: s.reference }), "success");
    loadSos();
    loadStatus();
  } catch (err) { formError(form, err.message); }
}

function openSosLog() {
  const form = $("#sos-log-form");
  form.reset();
  $("#sos-log-needs").innerHTML = Object.keys(reliefMeta.needs).map((k) =>
    `<label class="check"><input type="checkbox" name="need" value="${k}"> ${NEED_ICONS[k] || ""} ${esc(needLabel(k))}</label>`).join("");
  const loc = state.locations.find((l) => l.id === state.selectedId);
  const c = state.map ? state.map.getCenter() : loc ? { lat: loc.lat, lng: loc.lon } : null;
  if (c) { form.elements.lat.value = c.lat.toFixed(5); form.elements.lon.value = c.lng.toFixed(5); }
  openDialog("#sos-log-dialog");
}

function pickOnMap(dialogId, onPick) {
  if (!state.map) return;
  $(dialogId).close();
  toast(t("sos.pickHint"), "info", 6000);
  $(".map-card").scrollIntoView({ behavior: "smooth", block: "center" });
  const previous = FG.mapClickHandler;
  FG.mapClickHandler = (latlng) => {
    FG.mapClickHandler = previous;
    onPick(latlng);
    openDialog(dialogId);
    return true;
  };
}

async function saveSosLog(e) {
  e.preventDefault();
  const form = e.target;
  const body = {
    lat: form.elements.lat.value, lon: form.elements.lon.value, people: form.elements.people.value,
    phone: form.elements.phone.value, name: form.elements.name.value, message: form.elements.message.value,
    vulnerable: form.elements.vulnerable.checked,
    needs: [...form.querySelectorAll("input[name=need]:checked")].map((i) => i.value),
  };
  try {
    const res = await api("/api/sos", { method: "POST", body });
    $("#sos-log-dialog").close();
    toast(t("sos.logged", { ref: res.reference }), "success");
    loadSos();
    loadStatus();
  } catch (err) { formError(form, err.message); }
}

function onStatusForSos(status) {
  const badge = $("#sos-badge");
  badge.hidden = !status.open_sos;
  badge.textContent = status.open_sos > 99 ? "99+" : status.open_sos;
  $("#sos-btn").classList.toggle("alarm", status.open_sos > 0);
  $("#sos-btn").title = t("sos.badgeTitle", { open: status.open_sos, active: status.active_sos });
  if (reliefState.lastOpen != null && status.open_sos > reliefState.lastOpen) {
    const n = status.open_sos - reliefState.lastOpen;
    toast(t("sos.new", { n }), "error", 9000);
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("FloodGuard AI · SOS", { body: t("sos.new", { n }), tag: "fg-sos" });
    }
  }
  if (reliefState.lastOpen !== status.open_sos || $("#sos-dialog").open) loadSos();
  reliefState.lastOpen = status.open_sos;
}

/* ================================================================ emergency alerts */
function renderEmergencyBanner(alerts) {
  reliefState.emergencies = alerts || [];
  const banner = $("#emergency-banner");
  banner.hidden = !reliefState.emergencies.length;
  banner.innerHTML = reliefState.emergencies.map((a) => {
    const lv = levelInfo(a.severity);
    return `<div class="em-item" style="--em:${lv.color}">
      <div class="em-main"><b>${esc(t(`em.level.${a.severity}`) || lv.label)}: ${esc(a.title)}</b>
        <span>${esc(a.message)}</span>
        <span class="muted small">${a.area ? esc(t("em.areaText", { km: a.area.radius_km, place: a.area.label || `${a.area.lat}, ${a.area.lon}` })) + " · " : ""}${t("em.until", { time: new Date(a.expires_at).toLocaleString(locale(), { hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" }) })}</span></div>
      ${FG.can("operator") ? `<button class="btn small ghost" data-end="${a.id}">${t("em.end")}</button>` : ""}
    </div>`;
  }).join("");
}

async function endEmergency(id) {
  const alert = reliefState.emergencies.find((a) => a.id === id) || {};
  if (!confirm(t("em.endConfirm", { title: alert.title || "" }))) return;
  const allClear = alert.severity !== "all_clear" && confirm(t("em.allClearConfirm"));
  try {
    await api(`/api/emergency/${id}/end`, { method: "POST", body: { all_clear: allClear } });
    toast(t("em.ended"), "success");
    loadStatus();
    if ($("#emergency-dialog").open) loadEmergencyList();
  } catch (err) { toast(err.message, "error"); }
}

function openEmergency() {
  const form = $("#emergency-form");
  form.reset();
  $("#em-severity").innerHTML = Object.entries(reliefMeta.levels).filter(([k]) => k !== "all_clear").map(([k, v], i) =>
    `<label class="sev" style="--em:${v.color}"><input type="radio" name="severity" value="${k}" ${i === 1 ? "checked" : ""}> ${esc(t(`em.level.${k}`) || v.label)}</label>`).join("");
  updateEmergencyArea();
  updateEmergencyPreview();
  openDialog("#emergency-dialog");
  loadEmergencyList();
}

function updateEmergencyArea() {
  const form = $("#emergency-form");
  const mode = form.elements.area_mode.value;
  form.elements.radius_km.disabled = mode === "all";
  if (mode === "place") {
    const loc = state.locations.find((l) => l.id === state.selectedId);
    if (loc) {
      form.elements.lat.value = loc.lat; form.elements.lon.value = loc.lon; form.elements.area_label.value = loc.name;
    } else { form.elements.area_mode.value = "all"; }
  } else if (mode === "all") {
    form.elements.lat.value = ""; form.elements.lon.value = ""; form.elements.area_label.value = "";
  } else if (mode === "point" && !form.elements.lat.value) {
    pickOnMap("#emergency-dialog", (ll) => {
      form.elements.lat.value = ll.lat.toFixed(5); form.elements.lon.value = ll.lng.toFixed(5);
      form.elements.area_label.value = `${ll.lat.toFixed(4)}, ${ll.lng.toFixed(4)}`;
      updateEmergencyArea(); updateEmergencyPreview();
    });
  }
  $("#em-area-text").textContent = form.elements.area_mode.value === "all" || !form.elements.lat.value ? t("em.allText")
    : t("em.areaText", { km: form.elements.radius_km.value, place: form.elements.area_label.value });
}

function updateEmergencyPreview() {
  const form = $("#emergency-form");
  const sev = form.elements.severity?.value || "warning";
  const lv = levelInfo(sev);
  $("#em-preview").style.setProperty("--em", lv.color);
  $("#em-preview").innerHTML = `<div class="muted small">${t("em.preview")}</div>
    <b>${esc((lv.label || sev).toUpperCase())}: ${esc(form.elements.title.value || "…")}</b>
    <div>${esc(form.elements.message.value || "…")}</div>`;
}

async function sendEmergency(e) {
  e.preventDefault();
  const form = e.target;
  const f = form.elements;
  const body = {
    severity: f.severity.value, title: f.title.value, message: f.message.value, expires_hours: Number(f.expires_hours.value),
    channels: ["telegram", "email", "sms"].filter((c) => f[`ch_${c}`].checked),
  };
  if (f.area_mode.value !== "all" && f.lat.value) Object.assign(body, { lat: f.lat.value, lon: f.lon.value, radius_km: f.radius_km.value, area_label: f.area_label.value });
  if (!confirm(t("em.confirm", { title: body.title }))) return;
  try {
    await api("/api/emergency", { method: "POST", body });
    toast(t("em.sent"), "success", 6000);
    form.reset();
    loadStatus();
    loadEmergencyList();
  } catch (err) { formError(form, err.message); }
}

async function loadEmergencyList() {
  try {
    const res = await api("/api/emergency");
    $("#emergency-list").innerHTML = res.alerts.length ? res.alerts.map((a) => {
      const lv = levelInfo(a.severity);
      return `<div class="em-row" style="--em:${lv.color}">
        <div><b>${esc(t(`em.level.${a.severity}`) || lv.label)}: ${esc(a.title)}</b> ${a.active ? `<span class="chip low">${t("em.active")}</span>` : `<span class="chip">${t("em.over")}</span>`}
          <div class="small">${esc(a.message)}</div>
          <div class="muted small">${new Date(a.created_at).toLocaleString(locale())} · ${esc(a.created_by || "")} · ${a.area ? esc(t("em.areaText", { km: a.area.radius_km, place: a.area.label || "" })) : t("em.allText")} · ${t("em.delivered", { n: a.delivered })}</div></div>
        ${a.active ? `<button class="btn small ghost" data-end="${a.id}">${t("em.end")}</button>` : ""}
      </div>`;
    }).join("") : `<p class="muted small">${t("em.none")}</p>`;
  } catch (err) { $("#emergency-list").textContent = err.message; }
}

/* ================================================================ camps & supplies */
async function openCamps() {
  openDialog("#camps-dialog");
  $("#camps-table").innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  await loadCamps();
}

async function loadCamps() {
  try { reliefState.camps = await api("/api/camps"); } catch (err) { toast(err.message, "error"); return; }
  renderCamps();
}

function renderCamps() {
  const d = reliefState.camps;
  if (!d || !$("#camps-dialog").open) return;
  const s = d.summary;
  $("#camps-kpis").innerHTML = `
    <div class="kpi"><div class="k-label">${t("camps.open")}</div><div class="k-value">${s.open} <small>/ ${s.camps}</small></div></div>
    <div class="kpi"><div class="k-label">${t("camps.sheltered")}</div><div class="k-value">${fmtNum(s.occupancy)}</div>
      <div class="k-sub">${s.capacity ? t("camps.ofCapacity", { pct: Math.round(100 * s.occupancy / s.capacity), cap: fmtNum(s.capacity) }) : ""}</div></div>
    <div class="kpi"><div class="k-label">${t("camps.freePlaces")}</div><div class="k-value">${fmtNum(Math.max(0, s.capacity - s.occupancy))}</div></div>
    <div class="kpi"><div class="k-label">${t("camps.shortCamps")}</div><div class="k-value" style="color:${s.short ? "var(--severe)" : "inherit"}">${s.short}</div></div>`;
  $("#camps-table").innerHTML = d.camps.length ? d.camps.map((c) => `
    <tr data-camp="${c.id}">
      <td><b>${esc(c.name)}</b> ${campStateChip(c.state)}<div class="muted small">${esc(c.contact || "")}${c.updated_at ? ` · ${t("camps.updatedAgo", { ago: relTime(c.updated_at) })}` : ""}</div></td>
      <td style="min-width:170px">${occupancyBar(c)}</td>
      <td class="small">${c.facilities.map((f) => esc(facilityLabel(f))).join(", ") || "–"}</td>
      <td class="small">${c.short_items.length ? `<span style="color:var(--severe)">${esc(c.short_items.join(", "))}</span>` : c.resources.length ? "–" : `<span class="muted">${t("camps.noStock")}</span>`}</td>
      <td class="row-actions"><button class="btn small" data-act="res">${t("camps.supplies")}</button>
        <button class="btn ghost small" data-act="map">${t("zone.show")}</button></td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("shelter.none")} ${t("shelter.addHint")}</td></tr>`;
  $("#totals-table").innerHTML = d.totals.length ? d.totals.map((r) => `
    <tr><td>${esc(r.item)} <span class="muted small">${esc(categoryLabel(r.category))}</span></td>
      <td class="num">${fmtNum(r.quantity, 1)} ${esc(r.unit)}</td><td class="num">${r.camps}</td>
      <td class="small">${r.short_camps.length ? `<span style="color:var(--severe)">${esc(r.short_camps.join(", "))}</span>` : "–"}</td></tr>`).join("")
    : `<tr><td colspan="4" class="muted">${t("camps.noStock")}</td></tr>`;
}

function onCampsClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-camp]");
  if (!act || !row) return;
  const camp = reliefState.camps.camps.find((c) => c.id === Number(row.dataset.camp));
  if (act === "res") openResources(camp.id);
  if (act === "map") showOnMap(camp.lat, camp.lon, 15, "#camps-dialog");
}

async function openResources(shelterId) {
  try { reliefState.camp = await api(`/api/shelters/${shelterId}/resources`); } catch (err) { toast(err.message, "error"); return; }
  $("#res-add-form").reset();
  $("#res-category").innerHTML = Object.keys(reliefMeta.categories).map((k) => `<option value="${k}">${esc(categoryLabel(k))}</option>`).join("");
  $("#res-presets").innerHTML = reliefMeta.presets.map((p) => `<option value="${esc(p.item)}">`).join("");
  renderResources();
  openDialog("#resources-dialog");
}

function renderResources() {
  const c = reliefState.camp;
  const canEdit = FG.can("operator");
  $("#res-title").textContent = c.name;
  $("#res-head").innerHTML = `<div class="row">${campStateChip(c.state)} <span class="muted small">${esc([c.address, c.contact].filter(Boolean).join(" · "))}</span></div>
    <div style="margin-top:8px">${occupancyBar(c)}</div>
    ${c.facilities.length ? `<div class="tags" style="margin-top:8px">${c.facilities.map((f) => `<span class="chip">${esc(facilityLabel(f))}</span>`).join("")}</div>` : ""}`;
  $("#occupancy-form").elements.occupancy.value = c.occupancy || 0;
  $("#res-table").innerHTML = c.resources.length ? c.resources.map((r) => `
    <tr data-res="${r.id}" class="${r.status === "out" ? "warn-row" : ""}">
      <td><b>${esc(r.item)}</b> <span class="muted small">${esc(categoryLabel(r.category))}</span>${r.notes ? `<div class="muted small">${esc(r.notes)}</div>` : ""}</td>
      <td class="num nowrap">${canEdit ? `<button class="qty-btn" data-delta="-1" title="−">−</button>` : ""}
        <b>${fmtNum(r.quantity, 2)}</b> ${esc(r.unit)}
        ${canEdit ? `<button class="qty-btn" data-delta="1" title="+">+</button>` : ""}</td>
      <td class="num">${r.min_level ? fmtNum(r.min_level, 2) : "–"}</td>
      <td>${stockChip(r.status)}</td>
      <td class="muted small">${relTime(r.updated_at)}${r.updated_by ? ` · ${esc(r.updated_by)}` : ""}</td>
      <td class="row-actions">${canEdit ? `<button class="btn ghost small" data-act="set">${t("camps.set")}</button>
        <button class="btn ghost small danger" data-act="del">${t("action.delete")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="6" class="muted">${t("camps.noStock")}</td></tr>`;
}

async function refreshCamp() {
  reliefState.camp = await api(`/api/shelters/${reliefState.camp.id}/resources`);
  renderResources();
  if ($("#camps-dialog").open) loadCamps();
}

async function onResourceClick(e) {
  const row = e.target.closest("[data-res]");
  if (!row) return;
  const r = reliefState.camp.resources.find((x) => x.id === Number(row.dataset.res));
  try {
    const deltaBtn = e.target.closest("[data-delta]");
    if (deltaBtn) {
      const step = Number(prompt(t("camps.adjustPrompt", { item: r.item, unit: r.unit }), "10"));
      if (!step) return;
      await api(`/api/resources/${r.id}/adjust`, { method: "POST", body: { delta: step * Number(deltaBtn.dataset.delta) } });
    } else if (e.target.closest("[data-act=set]")) {
      const value = prompt(t("camps.setPrompt", { item: r.item, unit: r.unit }), r.quantity);
      if (value == null || value === "") return;
      const minimum = prompt(t("camps.minPrompt", { item: r.item, unit: r.unit }), r.min_level);
      await api(`/api/resources/${r.id}`, { method: "PUT", body: { ...r, quantity: value, min_level: minimum ?? r.min_level } });
    } else if (e.target.closest("[data-act=del]")) {
      if (!confirm(t("camps.delConfirm", { item: r.item }))) return;
      await api(`/api/resources/${r.id}`, { method: "DELETE" });
    } else return;
    await refreshCamp();
  } catch (err) { toast(err.message, "error"); }
}

function onPresetPick(e) {
  const p = reliefMeta.presets.find((x) => x.item.toLowerCase() === e.target.value.trim().toLowerCase());
  if (!p) return;
  const form = $("#res-add-form");
  form.elements.category.value = p.category;
  form.elements.unit.value = p.unit;
  if (!form.elements.min_level.value) form.elements.min_level.value = Math.ceil(p.per_100 * Math.max(1, (reliefState.camp.capacity || 100) / 100));
}

async function addResource(e) {
  e.preventDefault();
  const form = e.target;
  try {
    await api(`/api/shelters/${reliefState.camp.id}/resources`, { method: "POST", body: Object.fromEntries(new FormData(form)) });
    form.reset();
    await refreshCamp();
  } catch (err) { formError(form, err.message); }
}

async function addKit() {
  const c = reliefState.camp;
  const have = new Set(c.resources.map((r) => r.item.toLowerCase()));
  const scale = Math.max(1, (c.capacity || 100) / 100);
  const items = reliefMeta.presets.filter((p) => !have.has(p.item.toLowerCase()))
    .map((p) => ({ item: p.item, category: p.category, unit: p.unit, quantity: 0, min_level: Math.ceil(p.per_100 * scale) }));
  if (!items.length) { toast(t("camps.kitHave")); return; }
  if (!confirm(t("camps.kitConfirm", { n: items.length }))) return;
  try {
    await api(`/api/shelters/${c.id}/resources`, { method: "POST", body: { items } });
    toast(t("camps.kitAdded", { n: items.length }), "success");
    await refreshCamp();
  } catch (err) { toast(err.message, "error"); }
}

async function saveOccupancy(e) {
  e.preventDefault();
  try {
    reliefState.camp = await api(`/api/shelters/${reliefState.camp.id}/occupancy`, {
      method: "POST", body: { occupancy: Number(e.target.elements.occupancy.value || 0) },
    });
    renderResources();
    toast(t("camps.occSaved"), "success");
    if ($("#camps-dialog").open) loadCamps();
    if (state.selectedId) loadAnalysis({ quiet: true });
  } catch (err) { toast(err.message, "error"); }
}

/* ================================================================ locate camp */
function locateCamp() {
  const fallback = () => {
    const c = state.map?.getCenter();
    if (c) findCamps(c.lat, c.lng, t("locate.fromMap"));
  };
  if (!navigator.geolocation) { fallback(); return; }
  toast(t("locate.finding"), "info", 4000);
  navigator.geolocation.getCurrentPosition(
    (pos) => findCamps(pos.coords.latitude, pos.coords.longitude, t("locate.fromGps", { m: Math.round(pos.coords.accuracy) })),
    () => { toast(t("locate.denied"), "info", 6000); fallback(); },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 });
}

async function findCamps(lat, lon, fromText) {
  let res;
  try { res = await api(`/api/camps/near?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}`); } catch (err) { toast(err.message, "error"); return; }
  $("#locate-from").textContent = `${fromText} · ${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  const camps = res.camps;
  $("#locate-list").innerHTML = camps.length ? camps.map((c, i) => `
    <div class="locate-camp" data-camp="${c.id}">
      <span class="shelter-rank">${i + 1}</span>
      <div class="shelter-main">
        <div class="shelter-name">${esc(c.name)} ${campStateChip(c.state)}</div>
        <div class="muted small">${t("shelter.distance", { km: fmtNum(c.distance_km, 1), dir: c.compass, min: c.walk_minutes })}${c.contact ? ` · ${esc(c.contact)}` : ""}</div>
        ${occupancyBar(c)}
        <div class="tags">${Object.entries(c.supply_status).map(([cat, st]) => `<span class="tag ${st}">${esc(categoryLabel(cat))}</span>`).join("")}</div>
      </div>
      <div class="locate-actions">
        <a class="btn small primary" href="${esc(c.directions_url)}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
        <button class="btn small ghost" data-act="res">${t("camps.supplies")}</button>
        <button class="btn small ghost" data-act="map">${t("zone.show")}</button>
      </div>
    </div>`).join("") : `<p>${t("locate.none")}</p>`;
  drawLocate(lat, lon, camps[0]);
  openDialog("#locate-dialog");
}

function drawLocate(lat, lon, camp) {
  if (!state.map) return;
  reliefState.locateLayer?.remove();
  const group = L.layerGroup();
  L.marker([lat, lon], { icon: L.divIcon({ className: "", html: '<div class="you-dot"></div>', iconSize: [18, 18], iconAnchor: [9, 9] }) })
    .bindTooltip(t("locate.you"), { className: "map-label", permanent: true, direction: "right", offset: [10, 0] }).addTo(group);
  if (camp) {
    L.polyline([[lat, lon], [camp.lat, camp.lon]], { color: cssVar("--low"), weight: 3, dashArray: "6 6" }).addTo(group);
    state.map.fitBounds([[lat, lon], [camp.lat, camp.lon]], { padding: [40, 40], maxZoom: 15 });
  } else state.map.setView([lat, lon], 13);
  reliefState.locateLayer = group.addTo(state.map);
}

function onLocateClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  const row = e.target.closest("[data-camp]");
  if (!act || !row) return;
  const id = Number(row.dataset.camp);
  if (act === "res") openResources(id);
  if (act === "map") {
    const c = zoneState.shelters.find((s) => s.id === id);
    if (c) showOnMap(c.lat, c.lon, 16, "#locate-dialog");
  }
}

/* ================================================================ hooks */
FG.on("status", (status) => {
  onStatusForSos(status);
  renderEmergencyBanner(status.emergencies);
});
FG.on("select", () => setTimeout(renderSosLayer, 0));
FG.on("lang", () => {
  renderSosTable(); renderCamps(); renderEmergencyBanner(reliefState.emergencies);
  if ($("#resources-dialog").open) renderResources();
});

FG.on("boot", async () => {
  try { reliefMeta = await api("/api/relief/meta"); } catch (err) { /* older server or signed out */ }
  $("#sos-btn").addEventListener("click", openSosDialog);
  $("#emergency-btn").addEventListener("click", openEmergency);
  $("#sos-filter").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    if (!b) return;
    reliefState.filter = b.dataset.filter;
    $$("#sos-filter button").forEach((x) => x.classList.toggle("on", x === b));
    loadSos();
  });
  $("#sos-table").addEventListener("click", onSosTableClick);
  $("#sos-log-btn").addEventListener("click", openSosLog);
  $("#sos-log-form").addEventListener("submit", saveSosLog);
  $("#sos-log-pick").addEventListener("click", () => pickOnMap("#sos-log-dialog", (ll) => {
    const f = $("#sos-log-form").elements; f.lat.value = ll.lat.toFixed(5); f.lon.value = ll.lng.toFixed(5);
  }));
  $("#sos-edit-form").addEventListener("submit", saveSosEdit);
  $("#sos-status-buttons").addEventListener("click", (e) => {
    const b = e.target.closest("[data-status]");
    if (!b) return;
    $("#sos-edit-form").dataset.status = b.dataset.status;
    renderStatusButtons(reliefState.editing.status);
  });
  $("#sos-show-map").addEventListener("click", () => {
    const s = reliefState.editing;
    $("#sos-dialog").open && $("#sos-dialog").close();
    showOnMap(s.lat, s.lon, 16, "#sos-edit-dialog");
  });
  $("#layer-sos").addEventListener("change", applySosLayerToggle);
  $("#emergency-banner").addEventListener("click", (e) => { const b = e.target.closest("[data-end]"); if (b) endEmergency(Number(b.dataset.end)); });
  $("#emergency-list").addEventListener("click", (e) => { const b = e.target.closest("[data-end]"); if (b) endEmergency(Number(b.dataset.end)); });
  $("#emergency-form").addEventListener("submit", sendEmergency);
  $("#emergency-form").addEventListener("input", updateEmergencyPreview);
  $("#emergency-form").elements.area_mode.addEventListener("change", () => {
    const f = $("#emergency-form").elements; f.lat.value = ""; updateEmergencyArea();
  });
  $("#emergency-form").elements.radius_km.addEventListener("input", updateEmergencyArea);
  $("#camps-overview").addEventListener("click", openCamps);
  $("#camps-table").addEventListener("click", onCampsClick);
  $("#res-table").addEventListener("click", onResourceClick);
  $("#res-add-form").addEventListener("submit", addResource);
  $("#res-add-form").querySelector("[name=item]").addEventListener("change", onPresetPick);
  $("#res-kit").addEventListener("click", addKit);
  $("#occupancy-form").addEventListener("submit", saveOccupancy);
  $("#locate-camp-btn").addEventListener("click", locateCamp);
  $("#locate-list").addEventListener("click", onLocateClick);
  $("#shelter-list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-supplies]");
    if (b) openResources(Number(b.dataset.supplies));
  });
  MENU_ACTIONS.camps = openCamps;
  MENU_ACTIONS.publicSos = () => {
    const url = `${location.origin}/sos`;
    window.open(url, "_blank", "noopener");
    navigator.clipboard?.writeText(url).then(() => toast(t("sos.linkCopied", { url }), "success", 6000)).catch(() => {});
  };
  if (state.status) { onStatusForSos(state.status); renderEmergencyBanner(state.status.emergencies); }
});
