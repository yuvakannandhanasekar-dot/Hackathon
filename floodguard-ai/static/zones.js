/* =====================================================================
   FloodGuard AI – flood zones and evacuation shelters
   Draw zones on the map, place shelters, edit them, nearest-shelter
   list, GeoJSON import/export.
   ===================================================================== */
"use strict";

const zoneState = {
  zones: [],
  shelters: [],
  kinds: {},
  zoneLayer: null,
  shelterLayer: null,
  mode: null,             // null | "draw" | "shelter"
  draft: [],              // [[lat, lon], ...] while drawing
  draftLayer: null,
  editingZone: null,      // zone being edited (or {polygon} for a new one)
  editingShelter: null,
};

const SHELTER_ICON_HTML = `<div class="shelter-pin"><svg viewBox="0 0 24 24"><path d="M3 11 12 4l9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-5h4v5"/></svg></div>`;

/* ------------------------------------------------------------- data */
async function loadZones() {
  try {
    const data = await api("/api/zones");
    zoneState.zones = data.zones;
    zoneState.shelters = data.shelters;
    zoneState.kinds = data.kinds;
  } catch (err) {
    return;  // zones are optional; the dashboard works without them
  }
  renderZoneKinds();
  renderZoneLayers();
  if ($("#zones-dialog").open) renderZonesManager();
}

function renderZoneKinds() {
  $("#zone-kind").innerHTML = Object.entries(zoneState.kinds).map(([key, k]) =>
    `<option value="${key}">${esc(t(`zone.kind.${key}`) || k.label)} (${k.points > 0 ? "+" : ""}${k.points} ${t("zone.points")})</option>`).join("");
}

/* ------------------------------------------------------------- map layers */
function ensureZoneLayers() {
  if (!state.map || zoneState.zoneLayer) return;
  zoneState.zoneLayer = L.layerGroup().addTo(state.map);
  zoneState.shelterLayer = L.layerGroup().addTo(state.map);
  state.map.on("dblclick", (e) => {
    if (zoneState.mode === "draw") { L.DomEvent.stop(e); finishDrawing(); }
  });
  renderZoneLayers();
}

function renderZoneLayers() {
  if (!zoneState.zoneLayer) return;
  zoneState.zoneLayer.clearLayers();
  zoneState.shelterLayer.clearLayers();
  for (const z of zoneState.zones) {
    const poly = L.polygon(z.polygon, {
      color: z.color, weight: 2, fillColor: z.color, fillOpacity: 0.16, dashArray: z.kind === "restricted" ? "6 5" : null,
    });
    poly.bindTooltip(`<b>${esc(z.name)}</b><br>${esc(t(`zone.kind.${z.kind}`) || z.kind_label)}`, { className: "map-label", sticky: true });
    poly.on("click", (e) => {
      if (zoneState.mode) return;               // let drawing clicks through
      L.DomEvent.stopPropagation(e);
      if (FG.can("operator")) openZoneEditor(z);
      else L.popup().setLatLng(e.latlng).setContent(zonePopup(z)).openOn(state.map);
    });
    zoneState.zoneLayer.addLayer(poly);
  }
  for (const s of zoneState.shelters) {
    const marker = L.marker([s.lat, s.lon], {
      icon: L.divIcon({ className: `shelter-icon ${s.active ? "" : "closed"}`, html: SHELTER_ICON_HTML, iconSize: [28, 28], iconAnchor: [14, 14] }),
      keyboard: true, title: s.name,
    });
    marker.bindTooltip(esc(s.name), { className: "map-label", direction: "top", offset: [0, -12] });
    marker.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      L.popup({ offset: [0, -8] }).setLatLng([s.lat, s.lon]).setContent(shelterPopup(s)).openOn(state.map);
    });
    zoneState.shelterLayer.addLayer(marker);
  }
  applyLayerToggles();
}

function applyLayerToggles() {
  if (!state.map || !zoneState.zoneLayer) return;
  for (const [id, layer] of [["#layer-zones", zoneState.zoneLayer], ["#layer-shelters", zoneState.shelterLayer]]) {
    const on = $(id).checked;
    if (on && !state.map.hasLayer(layer)) layer.addTo(state.map);
    if (!on && state.map.hasLayer(layer)) layer.remove();
  }
}

function zonePopup(z) {
  return `<div class="popup-title">${esc(z.name)}</div>
    <div class="small muted">${esc(t(`zone.kind.${z.kind}`) || z.kind_label)} · ${z.area_km2.toLocaleString(locale(), { maximumFractionDigits: 2 })} km²</div>
    ${z.notes ? `<p class="small" style="margin:6px 0 0">${esc(z.notes)}</p>` : ""}`;
}

function shelterPopup(s) {
  const loc = state.locations.find((l) => l.id === state.selectedId);
  const directions = loc
    ? `https://www.openstreetmap.org/directions?engine=fossgis_osrm_foot&route=${loc.lat}%2C${loc.lon}%3B${s.lat}%2C${s.lon}`
    : `https://www.openstreetmap.org/?mlat=${s.lat}&mlon=${s.lon}#map=16/${s.lat}/${s.lon}`;
  const div = document.createElement("div");
  div.innerHTML = `<div class="popup-title">${esc(s.name)} ${s.active ? "" : `<span class="chip">${t("shelter.closed")}</span>`}</div>
    <div class="small muted">${[s.capacity ? t("shelter.capacity", { n: s.capacity.toLocaleString(locale()) }) : "", s.contact, s.address]
      .filter(Boolean).map(esc).join(" · ")}</div>
    ${s.notes ? `<p class="small" style="margin:6px 0 0">${esc(s.notes)}</p>` : ""}
    <div class="popup-row" style="margin-bottom:0">
      <a class="btn ghost small" href="${directions}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
      ${FG.can("operator") ? `<button class="btn ghost small" data-edit>${t("action.edit")}</button>` : ""}
    </div>`;
  div.querySelector("[data-edit]")?.addEventListener("click", () => { state.map.closePopup(); openShelterEditor(s); });
  return div;
}

/* ------------------------------------------------------------- drawing */
function setMapMode(mode) {
  zoneState.mode = mode;
  const drawing = mode === "draw";
  $("#draw-banner").hidden = !mode;
  $("#map-hint").hidden = !!mode;
  $("#draw-undo").hidden = !drawing;
  $("#draw-finish").hidden = !drawing;
  $("#draw-text").textContent = drawing ? t("map.drawHint") : mode === "shelter" ? t("map.shelterHint") : "";
  $(".map-card").classList.toggle("drawing", !!mode);
  if (state.map) {
    if (drawing) state.map.doubleClickZoom.disable();
    else state.map.doubleClickZoom.enable();
    state.map.closePopup();
  }
  if (!drawing) {
    zoneState.draft = [];
    zoneState.draftLayer?.remove();
    zoneState.draftLayer = null;
  }
}

function redrawDraft() {
  zoneState.draftLayer?.remove();
  const pts = zoneState.draft;
  const group = L.layerGroup();
  if (pts.length >= 2) {
    L.polygon(pts, { color: cssVar("--accent"), weight: 2, dashArray: "5 5", fillOpacity: 0.12 }).addTo(group);
  }
  pts.forEach((p, i) => L.circleMarker(p, {
    radius: i === 0 ? 7 : 5, color: cssVar("--accent"), weight: 2, fillColor: cssVar("--surface"), fillOpacity: 1,
  }).addTo(group));
  zoneState.draftLayer = group.addTo(state.map);
  $("#draw-text").textContent = pts.length < 3 ? t("map.drawHint") : t("map.drawCount", { n: pts.length });
}

function finishDrawing() {
  if (zoneState.draft.length < 3) { toast(t("map.needThree"), "error"); return; }
  const polygon = zoneState.draft.map(([a, b]) => [Number(a.toFixed(6)), Number(b.toFixed(6))]);
  setMapMode(null);
  openZoneEditor({ id: null, name: "", kind: "flood_prone", notes: "", polygon });
}

// Called by app.js for every map click: returns true when this module used the click.
FG.mapClickHandler = (latlng) => {
  if (zoneState.mode === "draw") {
    const pts = zoneState.draft;
    // clicking the first point again closes the shape
    if (pts.length >= 3 && state.map.distance(latlng, L.latLng(pts[0])) < 25 * (156543 / 2 ** state.map.getZoom())) {
      finishDrawing();
      return true;
    }
    pts.push([latlng.lat, ((latlng.lng + 540) % 360) - 180]);
    redrawDraft();
    return true;
  }
  if (zoneState.mode === "shelter") {
    setMapMode(null);
    openShelterEditor({ id: null, name: "", lat: Number(latlng.lat.toFixed(6)), lon: Number((((latlng.lng + 540) % 360) - 180).toFixed(6)), capacity: 0, active: true });
    return true;
  }
  return false;
};

/* ------------------------------------------------------------- zone editor */
function openZoneEditor(zone) {
  zoneState.editingZone = zone;
  const form = $("#zone-form");
  form.reset();
  form.elements.name.value = zone.name || "";
  form.elements.kind.value = zone.kind || "flood_prone";
  form.elements.notes.value = zone.notes || "";
  $("#zone-dialog-title").textContent = zone.id ? t("zone.edit") : t("zone.new");
  $("#zone-delete").hidden = !zone.id;
  updateZoneInfo();
  openDialog("#zone-dialog");
  setTimeout(() => form.elements.name.focus(), 50);
}

function updateZoneInfo() {
  const zone = zoneState.editingZone;
  if (!zone) return;
  const kind = zoneState.kinds[$("#zone-form").elements.kind.value];
  const area = zone.area_km2 ?? polygonAreaKm2(zone.polygon);
  $("#zone-info").textContent = t("zone.info", {
    n: zone.polygon.length,
    area: area.toLocaleString(locale(), { maximumFractionDigits: 2 }),
    effect: kind ? (kind.points === 0 ? t("zone.noEffect") : t(kind.points > 0 ? "zone.raises" : "zone.lowers", { n: Math.abs(kind.points) })) : "",
  });
}

function polygonAreaKm2(poly) {
  const R = 6371.0088, rad = Math.PI / 180;
  let total = 0;
  for (let i = 0; i < poly.length; i++) {
    const [lat1, lon1] = poly[i], [lat2, lon2] = poly[(i + 1) % poly.length];
    total += (lon2 - lon1) * rad * (2 + Math.sin(lat1 * rad) + Math.sin(lat2 * rad));
  }
  return Math.abs((total * R * R) / 2);
}

async function saveZone(e) {
  e.preventDefault();
  const form = e.target;
  const zone = zoneState.editingZone;
  const body = { ...Object.fromEntries(new FormData(form)), polygon: zone.polygon };
  try {
    await api(zone.id ? `/api/zones/${zone.id}` : "/api/zones", { method: zone.id ? "PUT" : "POST", body });
    $("#zone-dialog").close();
    toast(t("zone.saved", { name: body.name }), "success");
    await zonesChanged();
  } catch (err) { formError(form, err.message); }
}

async function deleteZone() {
  const zone = zoneState.editingZone;
  if (!zone?.id || !confirm(t("zone.deleteConfirm", { name: zone.name }))) return;
  try {
    await api(`/api/zones/${zone.id}`, { method: "DELETE" });
    $("#zone-dialog").close();
    toast(t("zone.deleted", { name: zone.name }));
    await zonesChanged();
  } catch (err) { toast(err.message, "error"); }
}

/* ------------------------------------------------------------- shelter editor */
function openShelterEditor(shelter) {
  zoneState.editingShelter = shelter;
  const form = $("#shelter-form");
  form.reset();
  for (const key of ["name", "lat", "lon", "capacity", "contact", "address", "notes"]) {
    form.elements[key].value = shelter[key] ?? "";
  }
  form.elements.active.checked = shelter.active !== false;
  const chosen = new Set(shelter.facilities || []);
  $("#shelter-facilities").innerHTML = Object.keys(reliefMeta.facilities).map((k) =>
    `<label class="check"><input type="checkbox" name="facility" value="${k}" ${chosen.has(k) ? "checked" : ""}> ${esc(facilityLabel(k))}</label>`).join("");
  $("#shelter-dialog-title").textContent = shelter.id ? t("shelter.edit") : t("shelter.new");
  $("#shelter-delete").hidden = !shelter.id;
  openDialog("#shelter-dialog");
  setTimeout(() => form.elements.name.focus(), 50);
}

async function saveShelter(e) {
  e.preventDefault();
  const form = e.target;
  const shelter = zoneState.editingShelter;
  const body = Object.fromEntries(new FormData(form));
  delete body.facility;
  body.facilities = [...form.querySelectorAll("input[name=facility]:checked")].map((i) => i.value);
  body.active = form.elements.active.checked;
  body.capacity = Number(body.capacity || 0);
  try {
    await api(shelter.id ? `/api/shelters/${shelter.id}` : "/api/shelters", { method: shelter.id ? "PUT" : "POST", body });
    $("#shelter-dialog").close();
    toast(t("shelter.saved", { name: body.name }), "success");
    await zonesChanged();
  } catch (err) { formError(form, err.message); }
}

async function deleteShelter() {
  const shelter = zoneState.editingShelter;
  if (!shelter?.id || !confirm(t("shelter.deleteConfirm", { name: shelter.name }))) return;
  try {
    await api(`/api/shelters/${shelter.id}`, { method: "DELETE" });
    $("#shelter-dialog").close();
    toast(t("shelter.deleted", { name: shelter.name }));
    await zonesChanged();
  } catch (err) { toast(err.message, "error"); }
}

// Zones change risk scores and shelters change the nearest-shelter list: refresh both.
async function zonesChanged() {
  await loadZones();
  if (state.selectedId) loadAnalysis({ quiet: true });
}

/* ------------------------------------------------------------- manager */
function openZonesManager() {
  renderZonesManager();
  openDialog("#zones-dialog");
}

function renderZonesManager() {
  const canEdit = FG.can("operator");
  $("#zones-table").innerHTML = zoneState.zones.length ? zoneState.zones.map((z) => `
    <tr data-zone="${z.id}">
      <td><span class="swatch" style="background:${z.color}"></span><b>${esc(z.name)}</b>${z.notes ? `<div class="muted small">${esc(z.notes)}</div>` : ""}</td>
      <td>${esc(t(`zone.kind.${z.kind}`) || z.kind_label)}</td>
      <td>${z.risk_points > 0 ? "+" : ""}${z.risk_points} ${t("zone.points")}</td>
      <td class="nowrap">${z.area_km2.toLocaleString(locale(), { maximumFractionDigits: 2 })} km²</td>
      <td class="row-actions"><button class="btn ghost small" data-act="zoom">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn ghost small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("zone.none")}</td></tr>`;
  $("#shelters-table").innerHTML = zoneState.shelters.length ? zoneState.shelters.map((s) => `
    <tr data-shelter="${s.id}">
      <td><b>${esc(s.name)}</b>${s.address ? `<div class="muted small">${esc(s.address)}</div>` : ""}</td>
      <td class="num">${s.capacity ? s.capacity.toLocaleString(locale()) : "–"}</td>
      <td>${esc(s.contact || "–")}</td>
      <td>${s.active ? `<span class="chip low">${t("shelter.open")}</span>` : `<span class="chip">${t("shelter.closed")}</span>`}</td>
      <td class="row-actions"><button class="btn ghost small" data-act="zoom">${t("zone.show")}</button>
        ${canEdit ? `<button class="btn ghost small" data-act="edit">${t("action.edit")}</button>` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="5" class="muted">${t("shelter.none")}</td></tr>`;
}

function onManagerClick(e) {
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (!act) return;
  const zoneRow = e.target.closest("[data-zone]");
  const shelterRow = e.target.closest("[data-shelter]");
  if (zoneRow) {
    const z = zoneState.zones.find((x) => x.id === Number(zoneRow.dataset.zone));
    if (act === "edit") openZoneEditor(z);
    if (act === "zoom" && state.map) { $("#zones-dialog").close(); state.map.fitBounds(z.polygon, { padding: [30, 30] }); }
  } else if (shelterRow) {
    const s = zoneState.shelters.find((x) => x.id === Number(shelterRow.dataset.shelter));
    if (act === "edit") openShelterEditor(s);
    if (act === "zoom" && state.map) { $("#zones-dialog").close(); state.map.setView([s.lat, s.lon], 15); }
  }
}

async function importGeoJSON(e) {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await api("/api/zones/import", { method: "POST", body: form });
    toast(t("zone.imported", { z: res.zones, s: res.shelters }), "success", 6000);
    if (res.problems.length) toast(res.problems.slice(0, 3).join(" · "), "error", 9000);
    await zonesChanged();
  } catch (err) { toast(err.message, "error", 7000); }
}

/* ------------------------------------------------------------- dashboard cards */
function renderShelterCard(payload) {
  const list = $("#shelter-list");
  const shelters = payload.shelters || [];
  if (!shelters.length) {
    list.innerHTML = `<li class="muted small">${t("shelter.noneNear")}${FG.can("operator") ? ` ${t("shelter.addHint")}` : ""}</li>`;
    return;
  }
  list.innerHTML = shelters.map((s, i) => `
    <li>
      <span class="shelter-rank">${i + 1}</span>
      <div class="shelter-main">
        <div class="shelter-name">${esc(s.name)} ${s.state && s.state !== "open" ? campStateChip(s.state) : ""}</div>
        <div class="muted small">${t("shelter.distance", { km: s.distance_km.toLocaleString(locale(), { maximumFractionDigits: 1 }), dir: s.compass, min: s.walk_minutes })}${s.contact ? ` · ${esc(s.contact)}` : ""}</div>
        ${s.capacity ? `<div class="small">${t("camps.free", { n: (s.free_places ?? 0).toLocaleString(locale()) })} / ${s.capacity.toLocaleString(locale())}</div>` : ""}
        ${s.short_items?.length ? `<div class="small short-line">⚠ ${t("camps.shortOf")}: ${esc(s.short_items.slice(0, 4).join(", "))}${s.short_items.length > 4 ? "…" : ""}</div>` : ""}
      </div>
      <div class="shelter-actions">
        <button class="btn ghost small" data-supplies="${s.id}">${t("camps.supplies")}</button>
        <a class="btn ghost small" href="${esc(s.directions_url)}" target="_blank" rel="noopener">${t("shelter.directions")}</a>
      </div>
    </li>`).join("");
}

function renderZoneNote(analysis) {
  const note = $("#zone-note");
  if (!analysis.zones?.length) { note.hidden = true; return; }
  const names = analysis.zones.map((z) => `${z.name} (${t(`zone.kind.${z.kind}`) || z.kind_label})`).join(", ");
  note.textContent = t("zone.inside", { names }) + (analysis.score_before_zones != null
    ? ` ${t("zone.before", { score: analysis.score_before_zones })}` : "");
  note.hidden = false;
}

FG.on("analysis", (payload) => {
  ensureZoneLayers();
  renderShelterCard(payload);
  renderZoneNote(payload.analysis);
});
FG.on("select", () => { ensureZoneLayers(); setMapMode(null); });
FG.on("lang", () => { renderZoneKinds(); renderZoneLayers(); if ($("#zones-dialog").open) renderZonesManager(); });

FG.on("boot", () => {
  loadZones();
  $("#layer-zones").addEventListener("change", applyLayerToggles);
  $("#layer-shelters").addEventListener("change", applyLayerToggles);
  $("#draw-zone-btn").addEventListener("click", () => {
    if (!state.map) return;
    setMapMode(zoneState.mode === "draw" ? null : "draw");
    if (zoneState.mode) toast(t("map.drawHint"), "info", 5000);
  });
  $("#add-shelter-btn").addEventListener("click", () => setMapMode(zoneState.mode === "shelter" ? null : "shelter"));
  $("#draw-undo").addEventListener("click", () => { zoneState.draft.pop(); redrawDraft(); });
  $("#draw-finish").addEventListener("click", finishDrawing);
  $("#draw-cancel").addEventListener("click", () => setMapMode(null));
  document.addEventListener("keydown", (e) => {
    if (!zoneState.mode) return;
    if (e.key === "Escape") setMapMode(null);
    if (e.key === "Enter" && zoneState.mode === "draw") finishDrawing();
    if ((e.key === "z" && (e.ctrlKey || e.metaKey)) || e.key === "Backspace") {
      if (zoneState.mode === "draw" && !/INPUT|TEXTAREA/.test(document.activeElement?.tagName)) {
        e.preventDefault(); zoneState.draft.pop(); redrawDraft();
      }
    }
  });
  $("#zone-form").addEventListener("submit", saveZone);
  $("#zone-form").elements.kind.addEventListener("change", updateZoneInfo);
  $("#zone-delete").addEventListener("click", deleteZone);
  $("#shelter-form").addEventListener("submit", saveShelter);
  $("#shelter-delete").addEventListener("click", deleteShelter);
  $("#shelter-manage").addEventListener("click", openZonesManager);
  $("#zones-dialog").addEventListener("click", onManagerClick);
  $("#zones-import").addEventListener("change", importGeoJSON);
});
