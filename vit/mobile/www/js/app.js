// MoveSafe phone app: boot, Home, Progress, Settings and onboarding.
import * as E from "./engine.js";
import * as C from "./coach.js";
import * as Store from "./store.js";
import { S, registerTab, go, openScreen } from "./nav.js";
import { $, $$, esc, icon, toast, sheet, confirmSheet, vibrate, saveText, fmtDate, inApp } from "./ui.js";
import { gauge, animateGauges, miniGauge, ring, trendChart, LEVEL_COLOR } from "./charts.js";
import { openResult } from "./result.js";
import { modelSheet, clearChat } from "./chat.js";
import "./scan.js";
import "./live.js";

const LEVEL_TXT = { LOW: "Low risk", MODERATE: "Moderate risk", HIGH: "High risk" };
const MV_EM = { squat: "🏋️", landing: "🦘", run: "🏃" };
const TIPS = [
  "Knees track over your toes: think 'spread the floor apart' with your feet.",
  "Land like a ninja: soft, quiet and with bent knees.",
  "A 5-10% higher running step rate usually means a softer landing.",
  "Film from the front for knees, from the side for depth and landing softness.",
  "Two short sessions a week beat one long one for building control.",
  "Re-test every 2 weeks: progress is easier to see than to feel.",
];

// -------------------------------------------------------------- home
registerTab("home", (view) => {
  const st = S.settings, last = S.sessions[0], plan = Store.activePlan(), done = new Set(Store.ticks()), streak = Store.streak();
  const hour = new Date().getHours(), hi = hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";
  const n = plan ? plan.exercises.filter((c) => done.has(c.id)).length : 0;
  view.innerHTML = `
    <header class="top"><div><p class="eyebrow">${hi}</p><h1>${esc(st.name || "Athlete")}</h1></div>
      <button class="icon-btn" id="settings" aria-label="Settings">${icon("gear")}</button></header>
    ${last ? `
      <button class="card last" id="last">
        <div class="lg">${gauge(last.report.score, last.report.risk_level, { size: 170, animate: true })}</div>
        <div class="li"><small>Latest · ${fmtDate(last.created)}</small><b>${MV_EM[last.report.movement]} ${esc(C.texts().movement_labels[last.report.movement])}</b>
          <span class="badge" style="--c:${LEVEL_COLOR[last.report.risk_level]}">${LEVEL_TXT[last.report.risk_level]}</span>
          <small>${last.report.flags.length ? esc(last.report.flags.slice(0, 2).map((f) => f.label).join(", ")) : "No risky patterns"}</small></div>
      </button>` : `
      <div class="card welcome"><h2>Let's check how you move</h2><p class="muted">Film a squat, a jump-landing or a short run. MoveSafe finds patterns linked to injury risk and builds you a plan, all on this phone.</p>
        <button class="btn primary" data-go="scan">${icon("camera")} Do my first scan</button></div>`}
    <div class="row gap stats-row">
      <div class="card stat"><span class="flame ${streak ? "lit" : ""}">${icon("fire")}</span><b>${streak}</b><small>day streak</small></div>
      <div class="card stat"><b>${S.sessions.length}</b><small>scans</small></div>
      <div class="card stat"><b>${S.sessions.reduce((a, s) => a + (s.report.n_reps || 0), 0)}</b><small>reps analysed</small></div>
    </div>
    ${plan ? `
      <section class="card today">
        <div class="row between"><div><h3>Today's plan</h3><small class="muted">${n === plan.exercises.length ? "All done. Nice! 🔥" : `${plan.exercises.length - n} to go · about 15 min`}</small></div>${ring(n / plan.exercises.length, `${n}/${plan.exercises.length}`)}</div>
        ${plan.exercises.map((c) => `<button class="todo ${done.has(c.id) ? "done" : ""}" data-tick="${c.id}"><span class="box">${icon("check")}</span><span><b>${esc(c.name)}</b><small>${c.sets} × ${esc(c.reps)}</small></span></button>`).join("")}
      </section>` : ""}
    <div class="quick">
      <button data-go="scan">${icon("scan")}<b>Scan</b><small>Record or upload</small></button>
      <button data-go="live">${icon("live")}<b>Live coach</b><small>Squat with cues</small></button>
      <button data-go="coach">${icon("chat")}<b>Ask coach</b><small>${st.llm ? "Qwen on phone" : "Instant answers"}</small></button>
    </div>
    <div class="card tip">${icon("sparkle")}<p><b>Tip.</b> ${TIPS[new Date().getDate() % TIPS.length]}</p></div>`;
  animateGauges(view);
  $("#settings", view).onclick = openSettings;
  $("#last", view)?.addEventListener("click", () => openResult(last));
  $$("[data-go]", view).forEach((b) => b.onclick = () => go(b.dataset.go));
  $$("[data-tick]", view).forEach((b) => b.onclick = () => {
    const id = b.dataset.tick, on = !done.has(id);
    Store.setTick(id, on); on ? done.add(id) : done.delete(id); vibrate(on ? 25 : 8);
    b.classList.toggle("done", on); b.classList.toggle("pulse", on);
    const k = plan.exercises.filter((c) => done.has(c.id)).length, total = plan.exercises.length;
    $(".today .ring", view).outerHTML = ring(k / total, `${k}/${total}`);
    $(".today small", view).textContent = k === total ? "All done. Nice! 🔥" : `${total - k} to go · about 15 min`;
    const sk = Store.streak();
    $(".stat b", view).textContent = sk; $(".flame", view).classList.toggle("lit", sk > 0);
    if (on && k === total) toast("🔥 Plan done for today!");
  });
});

// -------------------------------------------------------------- progress
let pickA = null;
registerTab("progress", (view) => {
  const ss = S.sessions;
  const byMv = (mv) => ss.filter((s) => s.report.movement === mv);
  view.innerHTML = `
    <header class="top"><div><p class="eyebrow">Progress</p><h1>Your history</h1></div></header>
    ${ss.length >= 2 ? `<div class="card"><h3>Risk score over time</h3>${trendChart(ss)}
      <div class="legend"><span><i style="background:var(--brand)"></i>Squat</span><span><i style="background:var(--accent)"></i>Landing</span><span><i style="background:var(--violet)"></i>Running</span></div></div>` : ""}
    ${["squat", "landing", "run"].filter((m) => byMv(m).length >= 2).map((m) => {
      const cmp = C.compare(byMv(m)[1], byMv(m)[0]);
      const d = cmp.score_change;
      return `<div class="card delta"><div class="row between"><b>${MV_EM[m]} ${esc(C.texts().movement_labels[m])}: last two scans</b>
        <span class="trend ${d < -0.05 ? "up" : d > 0.05 ? "down" : ""}">${d < -0.05 ? "▼ better" : d > 0.05 ? "▲ worse" : "≈ same"}</span></div>
        ${cmp.metrics.filter((x) => Math.abs(x.after - x.before) > 1e-6).slice(0, 4).map((x) => `<div class="mrow"><span>${esc(x.label)}</span><b>${C.fmtMetric(x, x.before)} → ${C.fmtMetric(x, x.after)}</b><i class="${x.improved ? "ok" : "bad"}">${x.improved ? "better" : "worse"}</i></div>`).join("")}
        ${cmp.resolved.length ? `<p class="small ok-text">Fixed: ${esc(cmp.resolved.join(", "))}</p>` : ""}${cmp.added.length ? `<p class="small bad-text">New: ${esc(cmp.added.join(", "))}</p>` : ""}</div>`;
    }).join("")}
    <div class="row between"><h3>All scans</h3>${ss.length >= 2 ? `<button class="chip-btn" id="cmp">${pickA ? "Pick the second scan…" : "Compare two"}</button>` : ""}</div>
    ${ss.length ? "" : `<div class="card empty"><p class="muted">No scans yet. Your history stays on this phone.</p><button class="btn primary" data-go="scan">Start a scan</button></div>`}
    <div class="list sessions">${ss.map((s) => `
      <div class="session ${pickA === s.id ? "picked" : ""}" data-id="${s.id}">
        ${miniGauge(s.report.score, s.report.risk_level)}
        <div class="si"><b>${MV_EM[s.report.movement]} ${esc(C.texts().movement_labels[s.report.movement])} <small>${s.report.view} view${s.label ? " · sample" : ""}</small></b>
          <small>${fmtDate(s.created)} · ${s.report.flags.length ? esc(s.report.flags.map((f) => f.label).slice(0, 2).join(", ")) : "no findings"}</small></div>
        <button class="icon-btn sm" data-del="${s.id}" aria-label="Delete">${icon("trash")}</button></div>`).join("")}</div>`;
  $$("[data-go]", view).forEach((b) => b.onclick = () => go(b.dataset.go));
  $("#cmp", view)?.addEventListener("click", () => { pickA = pickA ? null : -1; toast(pickA ? "Tap the older scan first, then the newer one" : "Compare cancelled"); go("progress"); });
  $$(".session", view).forEach((row) => row.onclick = async (e) => {
    const id = +row.dataset.id;
    if (e.target.closest("[data-del]")) {
      if (await confirmSheet("Delete this scan?", "Its findings and replay are removed from this phone. This can't be undone.", "Delete", true)) {
        await Store.deleteSession(id); S.sessions = S.sessions.filter((s) => s.id !== id);
        if (S.current?.id === id) S.current = null;
        go("progress"); toast("Scan deleted");
      }
      return;
    }
    if (pickA === -1) { pickA = id; go("progress"); return; }
    if (pickA) {
      const a = ss.find((s) => s.id === pickA), b = ss.find((s) => s.id === id);
      pickA = null;
      const [older, newer] = a.created < b.created ? [a, b] : [b, a];
      sheet(`<h3>Comparison</h3><pre class="cmp">${esc(C.describe(C.compare(older, newer)))}</pre><div class="row end"><button class="btn primary" data-close>OK</button></div>`);
      go("progress");
      return;
    }
    openResult(ss.find((s) => s.id === id));
  });
});

// -------------------------------------------------------------- settings
const EQUIP = { none: "No equipment", band: "Resistance band", box: "Box", step: "Step", chair: "Chair", wall: "Wall", stick: "Stick / broom", weight: "Weight / dumbbell", metronome: "Metronome app" };
function openSettings() {
  openScreen((el, close) => {
    const st = S.settings;
    const libEquip = [...new Set(C.library().flatMap((e) => e.equipment))];
    el.innerHTML = `
      <header class="bar"><button class="icon-btn" data-x>${icon("back")}</button><div class="t"><b>Settings</b></div><span></span></header>
      <div class="scroll settings">
        <h4>You</h4>
        <div class="card"><label>Name<input id="name" value="${esc(st.name)}" placeholder="Athlete"></label>
          <div class="field"><span>Language</span><div class="seg" id="lang">${["English", "Hindi", "Tamil"].map((l) => `<button data-v="${l}" class="${st.lang === l ? "on" : ""}">${l === "English" ? "English" : l === "Hindi" ? "हिन्दी" : "தமிழ்"}</button>`).join("")}</div></div>
          <div class="field"><span>Level</span><div class="seg" id="level">${["beginner", "intermediate"].map((l) => `<button data-v="${l}" class="${st.level === l ? "on" : ""}">${l[0].toUpperCase() + l.slice(1)}</button>`).join("")}</div></div>
          <div class="field"><span>Age group</span><div class="seg" id="age">${["teen", "adult"].map((l) => `<button data-v="${l}" class="${st.age === l ? "on" : ""}">${l[0].toUpperCase() + l.slice(1)}</button>`).join("")}</div></div>
          <label class="switch"><span>I have pain right now<small>Adds advice to see a physiotherapist</small></span><input type="checkbox" id="pain" ${st.pain ? "checked" : ""}><i></i></label></div>
        <h4>Equipment I have</h4>
        <div class="card chips wrap" id="equip">${libEquip.map((e) => `<button class="chip-btn ${st.equipment.includes(e) ? "on" : ""}" data-e="${e}">${esc(EQUIP[e] || e)}</button>`).join("")}</div>
        <h4>Coaching</h4>
        <div class="card">
          <label class="switch"><span>Voice cues</span><input type="checkbox" id="voice" ${st.voice ? "checked" : ""}><i></i></label>
          <label class="switch"><span>Vibrate on reps</span><input type="checkbox" id="vib" ${st.vibrate ? "checked" : ""}><i></i></label>
          <div class="field"><span>Analysis<small>Accurate uses the full pose model; Fast suits older phones</small></span><div class="seg" id="acc">${[["full", "Accurate"], ["fast", "Fast"]].map(([v, l]) => `<button data-v="${v}" class="${st.accuracy === v ? "on" : ""}">${l}</button>`).join("")}</div></div>
          <div class="field"><span>Theme</span><div class="seg" id="theme">${["auto", "light", "dark"].map((v) => `<button data-v="${v}" class="${st.theme === v ? "on" : ""}">${v[0].toUpperCase() + v.slice(1)}</button>`).join("")}</div></div></div>
        <h4>AI assistant</h4>
        <button class="card item" id="ai">${icon("sparkle")}<span><b>${st.llm ? "Qwen3 0.6B on this phone" : "Built-in coach"}</b><small>${st.llm ? "Tap to switch back or delete the model" : "Optional: download Qwen3 (~400 MB) for chattier answers"}</small></span>${icon("chevron")}</button>
        <h4>Your data</h4>
        <div class="card">
          <button class="item" id="export">${icon("download")}<span><b>Export my data</b><small>Scans, findings and plans as JSON</small></span></button>
          <button class="item" id="clearchat">${icon("chat")}<span><b>Clear chat</b></span></button>
          <button class="item danger-text" id="wipe">${icon("trash")}<span><b>Delete everything</b><small>All scans, plans and settings on this phone</small></span></button></div>
        <h4>About</h4>
        <div class="card about"><p><b>MoveSafe ${inApp ? (window.MoveSafeApp.version?.() || "") : "web"}</b>: movement injury-risk screening that runs entirely on this phone: MediaPipe Pose, six rule-based experts with a gating router, a noisy-OR risk coordinator and an optional on-device Qwen3.</p>
          <p class="small muted">Screening and coaching aid, not a diagnosis. Thresholds come from published 2D screening criteria (LESS, FPPA) and are checked on synthetic clips, not yet on a labelled set of real athletes. Video is never stored or uploaded.</p>
          <button class="btn text" id="onb">Show the intro again</button></div>
      </div>`;
    el.querySelector("[data-x]").onclick = close;
    const save = (patch) => { S.settings = Store.saveSettings(patch); applyTheme(); };
    $("#name", el).onchange = (e) => save({ name: e.target.value.trim() });
    for (const [id, key] of [["lang", "lang"], ["level", "level"], ["age", "age"], ["acc", "accuracy"], ["theme", "theme"]]) {
      $$(`#${id} button`, el).forEach((b) => b.onclick = () => { save({ [key]: b.dataset.v }); $$(`#${id} button`, el).forEach((x) => x.classList.toggle("on", x === b)); vibrate(8); });
    }
    $("#pain", el).onchange = (e) => save({ pain: e.target.checked });
    $("#voice", el).onchange = (e) => save({ voice: e.target.checked });
    $("#vib", el).onchange = (e) => save({ vibrate: e.target.checked });
    $$("[data-e]", el).forEach((b) => b.onclick = () => {
      const cur = new Set(S.settings.equipment); cur.has(b.dataset.e) ? cur.delete(b.dataset.e) : cur.add(b.dataset.e);
      save({ equipment: [...cur] }); b.classList.toggle("on");
    });
    $("#ai", el).onclick = () => modelSheet(() => { close(); openSettings(); });
    $("#export", el).onclick = async () => { saveText(`movesafe-export-${new Date().toISOString().slice(0, 10)}.json`, await Store.exportAll()); toast("Export saved"); };
    $("#clearchat", el).onclick = () => { clearChat(); toast("Chat cleared"); };
    $("#wipe", el).onclick = async () => {
      if (!await confirmSheet("Delete everything?", "All scans, plans, chat and settings on this phone will be removed. The AI model (if downloaded) stays until you delete it. This can't be undone.", "Delete everything", true)) return;
      await Store.wipeAll(); clearChat(); S.sessions = []; S.current = null; S.settings = Store.settings();
      close(); onboarding();
    };
    $("#onb", el).onclick = () => { close(); onboarding(); };
  });
}

// -------------------------------------------------------------- onboarding
function onboarding() {
  openScreen((el, close) => {
    const slides = [
      { em: "🏋️🦘🏃", h: "Move. Film. Learn.", p: "Film a squat, a jump-landing or a short run. MoveSafe tracks 33 body points and finds patterns linked to knee, hip and back injuries." },
      { em: "📱", h: "Everything on your phone", p: "Pose tracking, six expert checks, your plan and the AI coach all run here. No account, no upload, and video is never saved." },
      { em: "🎯", h: "Fix what matters", p: "Each finding comes with what we saw, why it matters and 3-4 exercises from a vetted library. Re-test to see your progress." },
    ];
    let i = 0;
    el.innerHTML = `<div class="onb"><div class="slides">${slides.map((s) => `<div class="slide"><div class="em">${s.em}</div><h1>${s.h}</h1><p>${s.p}</p></div>`).join("")}
      <div class="slide form"><h1>About you</h1>
        <label>Your name<input id="oname" placeholder="Athlete" value="${esc(S.settings.name)}"></label>
        <div class="field"><span>Language</span><div class="seg" id="olang">${["English", "Hindi", "Tamil"].map((l) => `<button data-v="${l}" class="${S.settings.lang === l ? "on" : ""}">${l === "English" ? "English" : l === "Hindi" ? "हिन्दी" : "தமிழ்"}</button>`).join("")}</div></div>
        <div class="field"><span>Training level</span><div class="seg" id="olevel">${["beginner", "intermediate"].map((l) => `<button data-v="${l}" class="${S.settings.level === l ? "on" : ""}">${l[0].toUpperCase() + l.slice(1)}</button>`).join("")}</div></div>
        <p class="small muted">MoveSafe is a screening and coaching aid, not a diagnosis. If something hurts, see a physiotherapist.</p></div></div>
      <div class="dots">${[...slides, 1].map((_, k) => `<i class="${k ? "" : "on"}"></i>`).join("")}</div>
      <div class="row between onb-nav"><button class="btn text" id="skip">Skip</button><button class="btn primary" id="next">Next</button></div></div>`;
    const track = $(".slides", el), n = slides.length + 1, onb = $(".onb", el);
    // Focusing the name field makes the browser scroll the clipped container; keep it put.
    onb.addEventListener("scroll", () => { onb.scrollLeft = 0; });
    const show = () => {
      track.style.transform = `translateX(${-100 * i}%)`;
      $$(".dots i", el).forEach((d, k) => d.classList.toggle("on", k === i));
      $("#next", el).textContent = i === n - 1 ? "Let's go" : "Next";
    };
    for (const id of ["olang", "olevel"]) $$(`#${id} button`, el).forEach((b) => b.onclick = () => $$(`#${id} button`, el).forEach((x) => x.classList.toggle("on", x === b)));
    const finish = () => {
      S.settings = Store.saveSettings({ onboarded: true, name: $("#oname", el).value.trim(),
        lang: $("#olang .on", el)?.dataset.v || "English", level: $("#olevel .on", el)?.dataset.v || "beginner" });
      close(); go("home");
    };
    $("#next", el).onclick = () => { if (i === n - 1) finish(); else { i++; show(); vibrate(8); } };
    $("#skip", el).onclick = () => { i = n - 1; show(); };
    let x0 = null;
    track.addEventListener("pointerdown", (e) => { if (!e.target.closest("input,button")) x0 = e.clientX; });
    track.addEventListener("pointerup", (e) => { if (x0 === null) return; const dx = e.clientX - x0; x0 = null; if (dx < -40 && i < n - 1) i++; else if (dx > 40 && i > 0) i--; show(); });
  }, { cls: "onb-screen" });
}

// -------------------------------------------------------------- boot
function applyTheme() {
  const t = S.settings?.theme || "auto";
  document.documentElement.dataset.theme = t === "auto" ? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light") : t;
}

async function boot() {
  const j = (f) => fetch(`data/${f}`).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });
  const [cfg, texts, lib] = await Promise.all([j("config.json"), j("texts.json"), j("exercises.json")]);
  E.setData(cfg, texts);
  C.setCoachData(texts, lib);
  S.settings = Store.settings();
  applyTheme();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
  try { S.sessions = await Store.listSessions(); } catch (e) { console.warn("history unavailable", e); S.sessions = []; }
  $$("#tabs button").forEach((b) => b.onclick = () => { vibrate(6); go(b.dataset.tab); });
  const splash = document.getElementById("splash");
  splash?.classList.add("gone");
  setTimeout(() => splash?.remove(), 450);
  go("home");
  if (!S.settings.onboarded) onboarding();
}
if (!window.__msUnsupported) boot().catch((e) => {
  console.error(e);
  document.body.innerHTML = `<div style="padding:24px;font-family:system-ui"><h2>MoveSafe couldn't start</h2><p>${esc(e.message)}</p></div>`;
});
