/* =====================================================================
   FloodGuard AI – accounts, roles and admin tools
   User menu, role-based visibility, users, audit log, system health,
   settings (monitoring, Telegram, email, SMS, AI, backup).
   ===================================================================== */
"use strict";

const ROLE_ORDER = ["viewer", "operator", "admin"];

/* ------------------------------------------------------------- roles */
function applyRoles() {
  $$("[data-role-min]").forEach((el) => {
    el.hidden = !FG.can(el.dataset.roleMin);
  });
  if (!FG.can("operator")) $("#search").placeholder = t("search.viewerPlaceholder");
}

function renderUserMenu(user) {
  if (!user) return;
  const initials = user.username.slice(0, 2).toUpperCase();
  $("#user-avatar").textContent = initials;
  $("#user-btn").title = `${user.username} (${t(`role.${user.role}`)})`;
  $("#user-name").textContent = user.username;
  $("#user-role").textContent = t(`role.${user.role}`);
}

FG.on("status", (status) => {
  const changed = !FG.user || FG.user.role !== status.user?.role;
  FG.user = status.user;
  renderUserMenu(status.user);
  if (changed) applyRoles();
});
FG.on("lang", () => { renderUserMenu(FG.user); applyRoles(); });

/* ------------------------------------------------------------- dialogs */
function openDialog(id) {
  const dlg = $(id);
  dlg.querySelectorAll(".form-error").forEach((e) => { e.hidden = true; });
  if (!dlg.open) dlg.showModal();
  return dlg;
}

function formError(form, message) {
  const box = form.querySelector(".form-error") || form.closest("dialog")?.querySelector(".form-error");
  if (!box) { toast(message, "error"); return; }
  box.textContent = message;
  box.hidden = !message;
}

document.addEventListener("click", (e) => {
  const closer = e.target.closest("[data-close]");
  if (closer) closer.closest("dialog")?.close();
});

/* ------------------------------------------------------------- user menu */
function toggleUserMenu(open) {
  const menu = $("#user-dropdown");
  const show = open ?? menu.hidden;
  menu.hidden = !show;
  $("#user-btn").setAttribute("aria-expanded", String(show));
}

const MENU_ACTIONS = {
  password: () => { $("#password-form").reset(); openDialog("#password-dialog"); },
  zones: () => openZonesManager(),
  users: () => openUsers(),
  audit: () => openAudit(),
  health: () => openHealth(),
  logout: async () => {
    try { await api("/api/auth/logout", { method: "POST" }); } catch { /* signing out anyway */ }
    location.href = "/login";
  },
};

/* ------------------------------------------------------------- password */
async function changePassword(e) {
  e.preventDefault();
  const form = e.target;
  const data = Object.fromEntries(new FormData(form));
  if (data.new_password !== data.confirm) { formError(form, t("pw.mismatch")); return; }
  try {
    await api("/api/auth/password", { method: "POST", body: data });
    $("#password-dialog").close();
    toast(t("pw.changed"), "success");
  } catch (err) { formError(form, err.message); }
}

/* ------------------------------------------------------------- users */
async function openUsers() {
  openDialog("#users-dialog");
  await loadUsers();
}

async function loadUsers() {
  const body = $("#users-table");
  body.innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  let users;
  try { users = await api("/api/users"); } catch (err) { body.innerHTML = `<tr><td colspan="5">${esc(err.message)}</td></tr>`; return; }
  body.innerHTML = users.map((u) => {
    const me = u.id === FG.user?.id;
    return `<tr data-id="${u.id}">
      <td><b>${esc(u.username)}</b>${me ? ` <span class="pill subtle">${t("users.you")}</span>` : ""}</td>
      <td><select class="input-sm" data-field="role" ${me ? "disabled" : ""}>
        ${ROLE_ORDER.map((r) => `<option value="${r}" ${u.role === r ? "selected" : ""}>${t(`role.${r}`)}</option>`).join("")}
      </select></td>
      <td>${u.active ? `<span class="chip low">${t("users.active")}</span>` : `<span class="chip">${t("users.disabled")}</span>`}</td>
      <td class="muted small">${u.last_login ? esc(new Date(u.last_login).toLocaleString(locale())) : t("time.never")}</td>
      <td class="row-actions">
        <button class="btn ghost small" data-act="reset">${t("users.reset")}</button>
        ${me ? "" : `<button class="btn ghost small" data-act="toggle">${u.active ? t("users.disable") : t("users.enable")}</button>
        <button class="btn ghost small danger" data-act="delete">${t("action.delete")}</button>`}
      </td></tr>`;
  }).join("");
}

async function onUsersTable(e) {
  const row = e.target.closest("tr[data-id]");
  if (!row) return;
  const id = Number(row.dataset.id);
  const name = row.querySelector("b").textContent;
  const act = e.target.closest("[data-act]")?.dataset.act;
  try {
    if (e.type === "change" && e.target.dataset.field === "role") {
      await api(`/api/users/${id}`, { method: "PATCH", body: { role: e.target.value } });
      toast(t("users.roleChanged", { name }), "success");
    } else if (act === "reset") {
      const pw = prompt(t("users.resetPrompt", { name }));
      if (!pw) return;
      await api(`/api/users/${id}`, { method: "PATCH", body: { password: pw } });
      toast(t("users.resetDone", { name }), "success");
    } else if (act === "toggle") {
      const disable = e.target.textContent === t("users.disable");
      await api(`/api/users/${id}`, { method: "PATCH", body: { active: !disable } });
    } else if (act === "delete") {
      if (!confirm(t("users.deleteConfirm", { name }))) return;
      await api(`/api/users/${id}`, { method: "DELETE" });
      toast(t("users.deleted", { name }));
    } else {
      return;
    }
  } catch (err) {
    toast(err.message, "error", 6000);
  }
  loadUsers();
}

async function addUser(e) {
  e.preventDefault();
  const form = e.target;
  try {
    const user = await api("/api/users", { method: "POST", body: Object.fromEntries(new FormData(form)) });
    form.reset();
    formError(form, "");
    toast(t("users.added", { name: user.username }), "success");
    loadUsers();
  } catch (err) { formError(form, err.message); }
}

/* ------------------------------------------------------------- audit log */
let auditRows = [];

const AUDIT_LABELS = {
  login: "Signed in", logout: "Signed out", login_failed: "Failed sign-in", setup: "First-run setup",
  password_changed: "Changed password", password_reset: "Password reset", user_created: "Added user",
  user_role: "Changed role", user_enabled: "Enabled user", user_disabled: "Disabled user", user_deleted: "Deleted user",
  settings_changed: "Changed settings", alert_test: "Sent test alert", location_added: "Added place",
  location_removed: "Removed place", zone_added: "Added zone", zone_updated: "Edited zone", zone_deleted: "Deleted zone",
  zones_imported: "Imported zones", shelter_added: "Added shelter", shelter_updated: "Edited shelter",
  shelter_deleted: "Deleted shelter", alerts_acknowledged: "Acknowledged alerts", model_training: "Trained river model",
  model_deleted: "Deleted river model", report_pdf: "Downloaded PDF report", backup_downloaded: "Downloaded backup",
};

async function openAudit() {
  openDialog("#audit-dialog");
  $("#audit-table").innerHTML = `<tr><td colspan="5"><span class="skeleton"></span></td></tr>`;
  try { auditRows = await api("/api/admin/audit?limit=500"); } catch (err) { toast(err.message, "error"); return; }
  renderAudit();
}

function renderAudit() {
  const q = $("#audit-filter").value.trim().toLowerCase();
  const rows = auditRows.filter((r) => !q || [r.username, r.action, AUDIT_LABELS[r.action], r.detail, r.ip]
    .some((v) => String(v || "").toLowerCase().includes(q)));
  $("#audit-table").innerHTML = rows.length ? rows.map((r) => `
    <tr class="${r.action === "login_failed" ? "warn-row" : ""}">
      <td class="nowrap small">${esc(new Date(r.ts).toLocaleString(locale()))}</td>
      <td>${esc(r.username || "–")}</td>
      <td>${esc(AUDIT_LABELS[r.action] || r.action)}</td>
      <td class="muted small">${esc(r.detail || "")}</td>
      <td class="muted small nowrap">${esc(r.ip || "")}</td></tr>`).join("")
    : `<tr><td colspan="5" class="muted">${t("audit.none")}</td></tr>`;
}

/* ------------------------------------------------------------- health */
function bytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 ** 2).toFixed(1)} MB`;
}

function duration(seconds) {
  const d = Math.floor(seconds / 86400), h = Math.floor((seconds % 86400) / 3600), m = Math.floor((seconds % 3600) / 60);
  return d ? `${d} d ${h} h` : h ? `${h} h ${m} min` : `${m} min`;
}

async function openHealth(ping = false) {
  openDialog("#health-dialog");
  const box = $("#health-body");
  box.innerHTML = '<span class="skeleton"></span><span class="skeleton"></span>';
  let h;
  try { h = await api(`/api/admin/health${ping ? "?ping=1" : ""}`); } catch (err) { box.textContent = err.message; return; }
  const ok = (good) => `<span class="chip ${good ? "low" : "severe"}">${good ? "OK" : t("health.problem")}</span>`;
  const channelRows = Object.entries(h.channels).map(([name, c]) => `
    <tr><td>${esc(name)}</td><td>${c.enabled ? `<span class="chip low">${t("health.on")}</span>` : `<span class="chip">${t("health.off")}</span>`}</td>
      <td>${c.sent ?? 0}</td><td class="muted small">${esc(c.last_error || "")}</td></tr>`).join("");
  const upstream = Object.entries(h.upstream);
  box.innerHTML = `
    <div class="health-grid">
      <div class="kpi"><div class="k-label">${t("health.version")}</div><div class="k-value">${esc(h.version)}</div><div class="k-sub">Python ${esc(h.python)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.uptime")}</div><div class="k-value">${duration(h.uptime_s)}</div><div class="k-sub">${esc(h.platform)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.database")}</div><div class="k-value">${bytes(h.database_bytes)}</div><div class="k-sub" title="${esc(h.data_dir)}">${esc(h.data_dir)}</div></div>
      <div class="kpi"><div class="k-label">${t("health.monitor")}</div><div class="k-value">${h.monitor.cycles}</div><div class="k-sub">${t("health.cycles")} · ${h.monitor.last_cycle ? relTime(h.monitor.last_cycle) : "–"}</div></div>
    </div>
    ${h.monitor.error ? `<p class="form-error">${esc(h.monitor.error)}</p>` : ""}
    <h3 class="section-title">${t("health.upstream")}</h3>
    ${upstream.length ? `<table class="table compact"><thead><tr><th>API</th><th>Status</th><th>${t("health.latency")}</th><th></th></tr></thead><tbody>
      ${upstream.map(([name, c]) => `<tr><td>${esc(name)}</td><td>${ok(c.ok)}</td><td>${c.ms} ms</td><td class="muted small">${esc(c.error || "")}</td></tr>`).join("")}
    </tbody></table>` : `<p class="muted small">${t("health.pingHint")}</p>`}
    <h3 class="section-title">${t("health.channels")}</h3>
    <table class="table compact"><thead><tr><th>Channel</th><th>Status</th><th>${t("health.sent")}</th><th>${t("health.lastError")}</th></tr></thead><tbody>${channelRows}</tbody></table>
    <h3 class="section-title">${t("health.data")}</h3>
    <table class="table compact"><tbody>
      ${Object.entries(h.tables).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.toLocaleString()}</td></tr>`).join("")}
      <tr><td>cache entries</td><td class="num">${h.cache.entries}</td></tr>
    </tbody></table>
    <h3 class="section-title">${t("health.models")}</h3>
    ${h.models.length ? `<table class="table compact"><thead><tr><th>River point</th><th>${t("health.trained")}</th><th>${t("health.samples")}</th><th>${t("health.duration")}</th></tr></thead><tbody>
      ${h.models.map((m) => `<tr><td>${m.lat.toFixed(3)}, ${m.lon.toFixed(3)}</td><td>${esc(new Date(m.trained_at).toLocaleString(locale()))}</td><td class="num">${m.n_samples.toLocaleString()}</td><td>${m.duration_s} s</td></tr>`).join("")}
    </tbody></table>` : `<p class="muted small">${t("health.noModels")}</p>`}`;
}

/* ------------------------------------------------------------- settings */
const SECRET_FIELDS = {
  telegram_bot_token: { keep: "settings.keepToken", none: "123456789:AA…" },
  smtp_password: { keep: "settings.keepPassword", none: "" },
  twilio_token: { keep: "settings.keepToken", none: "" },
};

function showSettingsTab(name) {
  $$("#settings-dialog .tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  $$("#settings-dialog [data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== name; });
}

async function openSettings() {
  const form = $("#settings-form");
  $("#settings-error").hidden = true;
  let s;
  try { s = await api("/api/settings"); } catch (err) { toast(err.message, "error"); return; }
  for (const [key, value] of Object.entries(s)) {
    const field = form.elements[key];
    if (!field || key in SECRET_FIELDS) continue;
    if (field.type === "checkbox") field.checked = !!value;
    else if (field.tagName === "SELECT") {
      if (![...field.options].some((o) => o.value === String(value))) field.add(new Option(String(value), String(value)));
      field.value = String(value);
    } else field.value = value ?? "";
  }
  for (const [key, text] of Object.entries(SECRET_FIELDS)) {
    const field = form.elements[key];
    field.value = "";
    field.placeholder = s[`${key}_from_env`] ? t("settings.fromEnv") : s[`${key}_set`] ? t(text.keep) : text.none;
    const clear = form.querySelector(`[data-clear="${key}"]`);
    if (clear) clear.hidden = !s[`${key}_set`] || s[`${key}_from_env`];
  }
  const tg = state.status?.telegram;
  $("#tg-status").innerHTML = tg?.connected
    ? `${t("settings.connectedAs")} <a href="${esc(tg.link)}" target="_blank" rel="noopener">@${esc(tg.username)}</a>`
    : s.telegram_bot_token_set ? esc(tg?.error || t("tg.connecting")) : t("settings.notSet");
  const channels = state.status?.channels || {};
  for (const name of ["email", "sms"]) {
    const c = channels[name];
    $(`#${name}-status`).textContent = c?.last_error ? `${t("health.lastError")}: ${c.last_error}` : c?.enabled ? t("health.on") : t("health.off");
  }
  showSettingsTab("monitoring");
  openDialog("#settings-dialog");
}

function collectSettings(form) {
  const body = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    if (el.type === "checkbox") body[el.name] = el.checked;
    else if (el.type === "number" || el.name === "refresh_minutes" || el.name === "alert_cooldown_hours") body[el.name] = Number(el.value);
    else body[el.name] = el.value.trim();
  }
  return body;
}

async function saveSettings(e) {
  e.preventDefault();
  try {
    await api("/api/settings", { method: "POST", body: collectSettings(e.target) });
    $("#settings-dialog").close();
    toast(t("settings.saved"), "success");
    setTimeout(loadStatus, 1500);
  } catch (err) {
    const box = $("#settings-error");
    box.textContent = err.message;
    box.hidden = false;
  }
}

async function testChannel(name) {
  const form = $("#settings-form");
  try {
    // save first so the test uses what is on screen
    await api("/api/settings", { method: "POST", body: collectSettings(form) });
    await api(`/api/alerts/test/${name}`, { method: "POST" });
    toast(t("settings.testSent", { channel: name }), "success");
    $("#settings-error").hidden = true;
  } catch (err) {
    const box = $("#settings-error");
    box.textContent = err.message;
    box.hidden = false;
  }
}

async function clearSecret(key) {
  if (!confirm(t("settings.clearConfirm"))) return;
  try {
    await api("/api/settings", { method: "POST", body: { [`clear_${key}`]: true } });
    toast(t("settings.cleared"));
    openSettings();
    setTimeout(loadStatus, 1000);
  } catch (err) { toast(err.message, "error"); }
}

/* ------------------------------------------------------------- wiring */
FG.on("boot", () => {
  $("#user-btn").addEventListener("click", (e) => { e.stopPropagation(); toggleUserMenu(); });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".user-menu")) toggleUserMenu(false);
  });
  $("#user-dropdown").addEventListener("click", (e) => {
    const item = e.target.closest("[data-action]");
    if (!item) return;
    toggleUserMenu(false);
    MENU_ACTIONS[item.dataset.action]?.();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleUserMenu(false); });

  $("#password-form").addEventListener("submit", changePassword);
  $("#users-table").addEventListener("click", onUsersTable);
  $("#users-table").addEventListener("change", onUsersTable);
  $("#user-add-form").addEventListener("submit", addUser);
  $("#audit-filter").addEventListener("input", debounce(renderAudit, 150));
  $("#health-ping").addEventListener("click", () => openHealth(true));

  $("#settings-btn").addEventListener("click", openSettings);
  $("#settings-form").addEventListener("submit", saveSettings);
  $$("#settings-dialog .tabs button").forEach((b) => b.addEventListener("click", () => showSettingsTab(b.dataset.tab)));
  $$("#settings-dialog [data-test]").forEach((b) => b.addEventListener("click", () => testChannel(b.dataset.test)));
  $$("#settings-dialog [data-clear]").forEach((b) => b.addEventListener("click", () => clearSecret(b.dataset.clear)));
  applyRoles();
});
