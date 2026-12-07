// Results screen: gauge, skeleton replay with a flagged timeline, findings in
// three languages, an interactive angle chart, the exercise plan and how the
// experts decided.
import * as E from "./engine.js";
import * as C from "./coach.js";
import * as Store from "./store.js";
import { gauge, animateGauges, lineChart, drawSkeleton, contain, ring, LEVEL_COLOR } from "./charts.js";
import { S, openScreen, go } from "./nav.js";
import { $, $$, esc, icon, sheet, toast, vibrate, shareText, speak, fmtDate } from "./ui.js";

const LANGS = { English: "EN", Hindi: "हिं", Tamil: "த" };
const LEVEL_TXT = { LOW: "Low risk", MODERATE: "Moderate risk", HIGH: "High risk" };
const FLAG_JOINTS = {
  dynamic_knee_valgus: { L: [23, 25, 27], R: [24, 26, 28] }, asymmetric_knee_valgus: { L: [23, 25, 27], R: [24, 26, 28] },
  stiff_landing: [23, 24, 25, 26, 27, 28], limited_knee_bend: [23, 24, 25, 26, 27, 28],
  upright_trunk_landing: [11, 12, 23, 24], excessive_forward_lean: [11, 12, 23, 24], lateral_trunk_lean: [11, 12, 23, 24],
  pelvic_drop: [23, 24], hip_shift: [23, 24, 27, 28], heel_lift: [27, 28, 29, 30, 31, 32], insufficient_depth: [23, 24, 25, 26, 27, 28],
  overstride: { L: [23, 25, 27, 29, 31], R: [24, 26, 28, 30, 32] }, low_cadence: [27, 28], vertical_bounce: [23, 24],
  uneven_landing_timing: [27, 28, 29, 30, 31, 32],
};
const jointsOf = (f) => { const j = FLAG_JOINTS[f.id]; return Array.isArray(j) ? j : j ? (j[f.side] || [...j.L, ...j.R]) : []; };

function metricsFor(report) {
  const th = E.config().thresholds, side = report.view === "side";
  if (!side) return [
    { key: "fppa_L", label: "Left knee inward", unit: "°", thr: th.knee_alignment.fppa_deg, flags: ["dynamic_knee_valgus", "asymmetric_knee_valgus"] },
    { key: "fppa_R", label: "Right knee inward", unit: "°", thr: th.knee_alignment.fppa_deg, flags: ["dynamic_knee_valgus", "asymmetric_knee_valgus"] },
    { key: "trunk_lean_c", label: "Trunk lean", unit: "°", thr: th.trunk_hip.trunk_lean_deg, flags: ["lateral_trunk_lean"], abs: true },
    { key: "pelvic_tilt_c", label: "Hip drop", unit: "°", thr: th.trunk_hip.pelvic_drop_deg, flags: ["pelvic_drop"], abs: true },
    { key: "knee_ankle_ratio", label: "Knee:ankle width", unit: "", thr: th.knee_alignment.knee_ankle_ratio, flags: ["dynamic_knee_valgus"] },
  ];
  return [
    { key: "knee_flex_near", label: "Knee bend", unit: "°", thr: report.movement === "squat" ? th.squat_tech.min_depth_knee_flex_deg : report.movement === "landing" ? th.landing_mech.knee_flex_ic_deg : null, flags: ["stiff_landing", "limited_knee_bend", "insufficient_depth"] },
    { key: "trunk_flex", label: "Trunk bend", unit: "°", thr: report.movement === "landing" ? th.landing_mech.trunk_flex_deg : null, flags: ["upright_trunk_landing", "excessive_forward_lean"] },
    { key: "heel_rise_max", label: "Heel rise", unit: "", thr: report.movement === "squat" ? th.squat_tech.heel_rise_frac : null, flags: ["heel_lift"] },
    { key: "hip_height", label: "Hip height", unit: "", thr: null, flags: ["vertical_bounce", "insufficient_depth"] },
  ];
}

export function openResult(session, { videoUrl = null, fresh = false } = {}) {
  S.current = session;
  const r = session.report, st = S.settings;
  let lang = st.lang;
  const pk = session.pk, lm = Store.unpackLandmarks(pk), fps = pk.fps, T = lm.length;
  const xy = E.toXY(lm, pk.aspect), A = E.computeAngles(xy), H = E.bodyHeight(xy);
  const near = E.mean(lm.map((f) => f[25][3])) >= E.mean(lm.map((f) => f[26][3])) ? "L" : "R";
  const med = (k) => E.median(A[k]);
  const series = {
    ...A, knee_flex_near: A[`knee_flex_${near}`],
    trunk_lean_c: A.trunk_lean.map((v) => Math.abs(v - med("trunk_lean"))), pelvic_tilt_c: A.pelvic_tilt.map((v) => Math.abs(v - med("pelvic_tilt"))),
    heel_rise_max: A.heel_rise_L.map((v, i) => Math.max(v, A.heel_rise_R[i])),
    hip_height: xy.map((f) => -((f[23][1] + f[24][1]) / 2) / H),
  };
  const windows = session.windows || [];
  const tOf = (i) => pk.frameIndex[i] / fps;
  let frame = r.worst ? Math.min(T - 1, r.worst.frame) : 0, pos = 0, playing = false, speed = 0.5, focus = null, chart = null;

  openScreen((el, close) => {
    const mv = S.settings && E.config() ? (C.texts().movement_labels[r.movement] || r.movement) : r.movement;
    el.innerHTML = `
      <header class="bar"><button class="icon-btn" data-x>${icon("back")}</button>
        <div class="t"><b>${esc(mv)} · ${r.view} view</b><small>${fmtDate(session.created)}${session.label ? " · sample" : ""}</small></div>
        <button class="icon-btn" id="share">${icon("send")}</button></header>
      <div class="scroll">
        <section class="hero lvl-${r.risk_level}">
          ${gauge(r.score, r.risk_level, { animate: fresh })}
          <div class="badge" style="--c:${LEVEL_COLOR[r.risk_level]}">${LEVEL_TXT[r.risk_level]}</div>
          <p class="summary" id="summary"></p>
          <div class="chips"><span class="chip">${r.n_reps} ${r.movement === "run" ? "foot strikes" : "reps"}</span>
            <span class="chip">${Math.round(r.confidence * 100)}% confidence</span>
            ${r.cadence_spm ? `<span class="chip">${r.cadence_spm} steps/min</span>` : ""}
            <span class="chip">${r.flags.length} finding${r.flags.length === 1 ? "" : "s"}</span></div>
        </section>
        <section class="player card">
          <div class="stage"><video playsinline muted preload="auto"></video><canvas></canvas>
            <div class="flagtag" id="flagtag"></div></div>
          <div class="timeline" id="tl"><div class="track">${windows.map((w) => `<i class="win" style="left:${100 * w.a / (T - 1)}%;width:${Math.max(1, 100 * (w.b - w.a) / (T - 1))}%" title="${esc(w.label)}"></i>`).join("")}
            ${(session.events || []).map((ev) => `<b class="tick" style="left:${100 * E.eventCentre(ev) / (T - 1)}%"></b>`).join("")}<span class="thumb"></span></div></div>
          <div class="controls">
            <button class="icon-btn" id="prev" aria-label="Previous frame">‹</button>
            <button class="play" id="play">${icon("play")}</button>
            <button class="icon-btn" id="next" aria-label="Next frame">›</button>
            <span class="time" id="time"></span>
            <button class="chip-btn" id="speed">0.5×</button>
            ${r.worst ? `<button class="chip-btn bad" id="worst">${icon("target")} Worst</button>` : ""}
          </div>
          <div class="jumps">${(session.events || []).map((ev, k) => `<button class="chip-btn" data-jump="${E.eventCentre(ev)}">${r.movement === "run" ? (ev.foot === "L" ? "L" : "R") + " step" : "Rep"} ${k + 1}</button>`).join("")}</div>
        </section>
        <nav class="tabs" id="rtabs"><button data-t="find" class="on">Findings</button><button data-t="angles">Angles</button><button data-t="plan">Plan</button><button data-t="why">How we decided</button></nav>
        <div id="tab"></div>
        <p class="disclaimer">${icon("info")} Screening and coaching aid, not a diagnosis. If something hurts, see a physiotherapist.</p>
      </div>
      <button class="fab" id="ask">${icon("chat")} Ask coach</button>`;
    el.querySelector("[data-x]").onclick = close;
    if (fresh) animateGauges(el);

    // ---------------------------------------------------------------- player
    const video = $("video", el), canvas = $("canvas", el), ctx = canvas.getContext("2d"), stage = $(".stage", el);
    if (videoUrl) { video.src = videoUrl; video.load(); } else { video.remove(); stage.classList.add("nofeed"); }
    const th = E.config().thresholds;
    function labelsAt(i) {
      if (r.view === "front") return [
        { i: 25, text: `${Math.round(A.fppa_L[i])}°`, bad: A.fppa_L[i] > th.knee_alignment.fppa_deg },
        { i: 26, text: `${Math.round(A.fppa_R[i])}°`, bad: A.fppa_R[i] > th.knee_alignment.fppa_deg }];
      const k = near === "L" ? 25 : 26;
      return [{ i: k, text: `knee ${Math.round(series.knee_flex_near[i])}°` }, { i: near === "L" ? 23 : 24, text: `trunk ${Math.round(A.trunk_flex[i])}°` }];
    }
    function hotAt(i) {
      const fl = focus ? [focus] : r.flags;
      const hit = windows.filter((w) => i >= w.a && i <= w.b && fl.some((f) => f.id === w.id && f.side === w.side));
      return { joints: [...new Set(hit.flatMap((w) => jointsOf(w)))], label: hit[0]?.label };
    }
    function draw() {
      const W = Math.round(stage.clientWidth * devicePixelRatio), Hh = Math.round(stage.clientHeight * devicePixelRatio);
      if (canvas.width !== W || canvas.height !== Hh) { canvas.width = W; canvas.height = Hh; }
      ctx.clearRect(0, 0, W, Hh);
      const box = contain(W, Hh, pk.aspect * 1000, 1000);
      if (!videoUrl) {
        ctx.strokeStyle = "rgba(255,255,255,.06)"; ctx.lineWidth = 1;
        for (let g = 0; g <= 10; g++) { const y = box.y + box.h * g / 10; ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke(); }
        // ghost of the previous frames for a sense of motion
        for (const k of [6, 3]) if (frame - k >= 0) drawSkeleton(ctx, lm[frame - k], { box, alpha: 0.12 * (9 - k) / 3, width: 3 * devicePixelRatio });
      }
      const hot = hotAt(frame);
      drawSkeleton(ctx, lm[frame], { box, hot: hot.joints, labels: labelsAt(frame), width: 4 * devicePixelRatio });
      $("#flagtag", el).textContent = hot.label || "";
      $("#flagtag", el).classList.toggle("on", !!hot.label);
      $(".thumb", el).style.left = `${100 * frame / Math.max(1, T - 1)}%`;
      $("#time", el).textContent = `${tOf(frame).toFixed(2)} s`;
      chart?.setCursor(frame);
    }
    function seek(i, fromVideo = false) {
      frame = Math.max(0, Math.min(T - 1, Math.round(i)));
      if (videoUrl && !fromVideo && !playing) { try { video.currentTime = tOf(frame); } catch { /* */ } }
      draw();
    }
    const frameAtTime = (t) => { let best = 0; for (let k = 0; k < T; k++) if (Math.abs(tOf(k) - t) < Math.abs(tOf(best) - t)) best = k; return best; };
    let last = 0;
    function loop(ts) {
      if (!playing) return;
      if (videoUrl) {
        seek(frameAtTime(video.currentTime), true);
        if (video.ended || frame >= T - 1) { video.currentTime = tOf(0); video.play(); }
      } else {
        const dt = last ? (ts - last) / 1000 : 0; last = ts;
        pos += dt * fps * speed;
        if (pos >= T - 1) pos = 0;
        frame = Math.floor(pos); draw();
      }
      requestAnimationFrame(loop);
    }
    function setPlaying(on) {
      playing = on; last = 0; pos = frame;
      $("#play", el).innerHTML = icon(on ? "pause" : "play");
      if (videoUrl) { video.playbackRate = speed; on ? video.play().catch(() => {}) : video.pause(); }
      if (!on) seek(frame); else requestAnimationFrame(loop);
    }
    $("#play", el).onclick = () => setPlaying(!playing);
    $("#prev", el).onclick = () => { setPlaying(false); seek(frame - 1); };
    $("#next", el).onclick = () => { setPlaying(false); seek(frame + 1); };
    $("#speed", el).onclick = (e) => { speed = speed === 0.25 ? 0.5 : speed === 0.5 ? 1 : 0.25; e.target.textContent = `${speed}×`; if (videoUrl) video.playbackRate = speed; };
    $("#worst", el)?.addEventListener("click", () => { setPlaying(false); focus = r.flags[0] || null; seek(r.worst.frame); vibrate(15); });
    $$("[data-jump]", el).forEach((b) => b.onclick = () => { setPlaying(false); seek(+b.dataset.jump); });
    const tl = $("#tl", el);
    const tlTo = (ev) => { const b = tl.getBoundingClientRect(); seek((ev.clientX - b.left) / b.width * (T - 1)); };
    tl.addEventListener("pointerdown", (ev) => { setPlaying(false); tl.setPointerCapture(ev.pointerId); tlTo(ev); tl.onpointermove = tlTo; });
    tl.addEventListener("pointerup", () => { tl.onpointermove = null; });
    // swipe on the stage to scrub
    let sx = null, sf = 0;
    stage.addEventListener("pointerdown", (ev) => { sx = ev.clientX; sf = frame; setPlaying(false); stage.setPointerCapture(ev.pointerId); });
    stage.addEventListener("pointermove", (ev) => { if (sx !== null) seek(sf + (ev.clientX - sx) / 6); });
    stage.addEventListener("pointerup", (ev) => { if (sx !== null && Math.abs(ev.clientX - sx) < 6) setPlaying(!playing); sx = null; });
    if (videoUrl) video.addEventListener("loadeddata", () => seek(frame), { once: true });
    new ResizeObserver(() => draw()).observe(stage);

    // ---------------------------------------------------------------- tabs
    const tabEl = $("#tab", el);
    const renders = { find: renderFindings, angles: renderAngles, plan: renderPlan, why: renderWhy };
    $$("#rtabs button", el).forEach((b) => b.onclick = () => {
      $$("#rtabs button", el).forEach((x) => x.classList.toggle("on", x === b));
      chart = null; renders[b.dataset.t](); tabEl.classList.remove("enter"); void tabEl.offsetWidth; tabEl.classList.add("enter");
    });

    function setSummary() {
      const ex = C.explanation(r, lang, st.pain);
      $("#summary", el).textContent = ex.summary;
      return ex;
    }
    function renderFindings() {
      const ex = setSummary();
      tabEl.innerHTML = `
        <div class="row between"><h3>What we saw</h3><div class="seg sm" id="lang">${Object.entries(LANGS).map(([k, v]) => `<button data-l="${k}" class="${lang === k ? "on" : ""}">${v}</button>`).join("")}</div></div>
        ${ex.pain_note ? `<div class="note bad">${esc(ex.pain_note)}</div>` : ""}
        ${r.flags.length ? "" : `<div class="card celebrate"><div class="confetti">${"<i></i>".repeat(18)}</div><h3>🎉 No risky patterns</h3><p class="muted">${esc(ex.summary)}</p></div>`}
        ${r.flags.map((f, k) => {
          const it = ex.items[k];
          return `<article class="finding" data-k="${k}" style="--sev:${f.severity}">
            <header><div class="sev"><i style="width:${Math.round(f.severity * 100)}%"></i></div>
              <div class="ft"><b>${esc(it.title)}</b><small>${esc(f.value)}</small></div>
              <div class="reps" title="Seen in reps">${Array.from({ length: f.n_reps }, (_, j) => `<i class="${f.reps.includes(j + 1) ? "on" : ""}"></i>`).join("")}</div>
              <span class="chev">${icon("chevron")}</span></header>
            <div class="body">
              <p><b>What we saw.</b> ${esc(it.what)}</p><p><b>Why it matters.</b> ${esc(it.why)}</p><p class="good"><b>What good looks like.</b> ${esc(it.good)}</p>
              <p class="small muted">${esc(it.evidence)} · severity ${Math.round(f.severity * 100)}%</p>
              <div class="row"><button class="btn sm primary" data-show="${k}">${icon("play")} Show me</button>
                <button class="btn sm ghost" data-say="${k}">${icon("mic")} Read aloud</button>
                <button class="btn sm ghost" data-askf="${k}">${icon("chat")} Ask coach</button></div>
            </div></article>`;
        }).join("")}
        ${r.occasional.length ? `<h4>Occasional (not counted)</h4><p class="small muted">Seen in fewer than 2 of 3 reps.</p>${r.occasional.map((f) => `<div class="mini-row">${esc(f.label)} <small>rep ${f.reps.join(", ")} · ${esc(f.value)}</small></div>`).join("")}` : ""}
        ${r.skipped.filter((s) => s.hint).length ? `<h4>Not checked from this angle</h4>${r.skipped.filter((s) => s.hint).map((s) => `<div class="unlock">${icon("camera")}<div><b>${esc(s.label)}</b><small>${esc(s.hint[0].toUpperCase() + s.hint.slice(1))}</small></div></div>`).join("")}` : ""}`;
      $$("#lang button", tabEl).forEach((b) => b.onclick = () => { lang = b.dataset.l; renderFindings(); });
      $$(".finding header", tabEl).forEach((h) => h.onclick = () => { h.parentElement.classList.toggle("open"); vibrate(8); });
      $$("[data-show]", tabEl).forEach((b) => b.onclick = () => {
        const f = r.flags[+b.dataset.show]; focus = f; setPlaying(false); seek(f.frame);
        $(".player", el).scrollIntoView({ behavior: "smooth", block: "start" }); vibrate(15);
      });
      $$("[data-say]", tabEl).forEach((b) => b.onclick = () => { const it = ex.items[+b.dataset.say]; speak(`${it.title}. ${it.text}`, lang); });
      $$("[data-askf]", tabEl).forEach((b) => b.onclick = () => askCoach(`What is ${r.flags[+b.dataset.askf].label.toLowerCase().replace(/ \(.*/, "")} and how do I fix it?`));
      if (!r.flags.length && !el.dataset.party) { el.dataset.party = 1; vibrate(30); }
    }

    function renderAngles() {
      const ms = metricsFor(r);
      let cur = ms[0];
      tabEl.innerHTML = `<h3>Angles over time</h3><p class="small muted">Drag on the chart to scrub the replay. Shaded = flagged reps, dashed = screening line.</p>
        <div class="chips scrollx" id="mchips">${ms.map((m, k) => `<button class="chip-btn ${k ? "" : "on"}" data-m="${k}">${m.label}</button>`).join("")}</div>
        <div id="chart" class="card chart-card"></div><div id="mstat" class="stats"></div>`;
      const draw1 = () => {
        const s = series[cur.key];
        const ws = windows.filter((w) => cur.flags.includes(w.id));
        chart = lineChart({ series: s, threshold: cur.thr, windows: ws, fps, unit: cur.unit, onScrub: (i) => { setPlaying(false); seek(i); } });
        $("#chart", tabEl).replaceChildren(chart.el);
        chart.setCursor(frame);
        const fmt = (v) => (cur.unit ? `${v.toFixed(0)}${cur.unit}` : v.toFixed(2));
        $("#mstat", tabEl).innerHTML = `<div><small>Min</small><b>${fmt(Math.min(...s))}</b></div><div><small>Max</small><b>${fmt(Math.max(...s))}</b></div><div><small>Now</small><b id="mnow">${fmt(s[frame])}</b></div>`;
      };
      $$("[data-m]", tabEl).forEach((b) => b.onclick = () => { cur = ms[+b.dataset.m]; $$("[data-m]", tabEl).forEach((x) => x.classList.toggle("on", x === b)); draw1(); });
      draw1();
    }

    function renderPlan() {
      let plan = session.plan;
      const active = Store.activePlan();
      const isActive = active && active.from === session.id;
      if (isActive) plan = active;
      const done = new Set(Store.ticks());
      const n = plan.exercises.filter((c) => done.has(c.id)).length;
      tabEl.innerHTML = `
        <div class="row between"><div><h3>Your plan</h3><p class="small muted">${r.flags.length ? "Picked from the library to target what we found." : "Maintenance basics: nothing to fix, keep it strong."}</p></div>
          ${isActive ? ring(n / plan.exercises.length, `${n}/${plan.exercises.length}`) : ""}</div>
        ${isActive ? "" : `<button class="btn primary" id="useplan">${icon("check")} Make this my plan</button>`}
        ${plan.exercises.map((c, k) => `
          <article class="ex ${done.has(c.id) && isActive ? "done" : ""}" data-k="${k}">
            <header>${isActive ? `<button class="tick" data-tick="${c.id}" aria-label="Done">${icon("check")}</button>` : `<span class="num">${k + 1}</span>`}
              <div class="ft"><b>${esc(c.name)}</b><small>${c.sets} × ${esc(c.reps)}${c.targets_flags.length ? " · " + esc(c.targets_flags.join(", ")) : ""}</small></div>
              <span class="chev">${icon("chevron")}</span></header>
            <div class="body"><ol>${c.how.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
              <p class="excue">“${esc(c.cue)}”</p><p class="small"><b>Why:</b> ${esc(c.why)}</p>
              <p class="small"><b>Easier:</b> ${esc(c.regression)}<br><b>Harder:</b> ${esc(c.progression)}</p>
              <div class="row"><button class="btn sm ghost" data-swap="${k}">${icon("swap")} Swap</button><button class="btn sm ghost" data-hear="${k}">${icon("mic")} Read aloud</button></div></div>
          </article>`).join("")}
        <div class="card weeks"><p><b>Week 1.</b> ${esc(plan.week1)}</p><p><b>Week 2.</b> ${esc(plan.week2)}</p></div>`;
      $("#useplan", tabEl)?.addEventListener("click", () => { Store.setActivePlan({ ...plan, from: session.id, movement: r.movement }); toast("Saved as your plan. It's on your Home screen."); renderPlan(); });
      $$(".ex header", tabEl).forEach((h) => h.onclick = (e) => { if (!e.target.closest("[data-tick]")) h.parentElement.classList.toggle("open"); });
      $$("[data-tick]", tabEl).forEach((b) => b.onclick = () => {
        const on = !done.has(b.dataset.tick); Store.setTick(b.dataset.tick, on); vibrate(on ? 25 : 8);
        if (on && plan.exercises.every((c) => c.id === b.dataset.tick || done.has(c.id))) toast("🔥 All done for today. Great work!");
        renderPlan();
      });
      $$("[data-hear]", tabEl).forEach((b) => b.onclick = () => { const c = plan.exercises[+b.dataset.hear]; speak(`${c.name}. ${c.sets} sets of ${c.reps}. ${c.how.join(" ")} ${c.cue}`, "English"); });
      $$("[data-swap]", tabEl).forEach((b) => b.onclick = () => {
        const k = +b.dataset.swap, opts = C.swapOptions(plan, plan.exercises[k].id, r, new Set(st.equipment));
        if (!opts.length) { toast("No other exercise in the library targets the same pattern with your equipment."); return; }
        const sh = sheet(`<h3>Swap ${esc(plan.exercises[k].name)}</h3><p class="small muted">Same target, your equipment.</p>
          <div class="list">${opts.map((o, j) => `<button class="item" data-o="${j}"><span><b>${esc(o.name)}</b><small>${o.sets} × ${esc(o.reps)} · ${esc(o.equipment.join(", "))}</small></span>${icon("chevron")}</button>`).join("")}</div>`);
        $$("[data-o]", sh.el).forEach((x) => x.onclick = () => {
          const ex2 = C.card(opts[+x.dataset.o], r.flags);
          plan = { ...plan, exercises: plan.exercises.map((c, j) => (j === k ? ex2 : c)) };
          Object.assign(plan, C.schedule(plan.exercises));
          session.plan = plan; Store.saveSession(session);
          if (isActive) Store.setActivePlan({ ...plan, from: session.id, movement: r.movement });
          sh.close(); toast(`Swapped in ${ex2.name}`); renderPlan();
        });
      });
    }

    function renderWhy() {
      const names = Object.keys(r.weights), wmax = Math.max(...Object.values(r.weights), 1e-9);
      const q = session.quality || {};
      tabEl.innerHTML = `
        <h3>How we decided</h3>
        <p class="small muted">The router sends your clip only to experts that can see you reliably from this angle (${r.view} view, ${esc(C.texts().movement_labels[r.movement])}). Bar = how much each expert counts; red = how strongly it flagged.</p>
        <div class="card experts">${names.map((n) => `
          <div class="exp"><div class="row between"><b>${esc(C.texts().expert_labels[n])}</b><small>weight ${Math.round(r.weights[n] * 100)}% · flagged ${Math.round((r.expert_severity[n] || 0) * 100)}%</small></div>
            <div class="wbar"><i style="width:${100 * r.weights[n] / wmax}%"></i><b style="width:${100 * (r.weights[n] / wmax) * (r.expert_severity[n] || 0)}%"></b></div></div>`).join("")}
          ${r.not_applicable.map((x) => `<div class="exp off"><b>${esc(x.label)}</b><small>${esc(x.reason)}</small></div>`).join("")}
          ${r.skipped.map((x) => `<div class="exp off"><b>${esc(x.label)}</b><small>skipped: ${esc(x.reason)}</small></div>`).join("")}</div>
        <div class="card formula"><p><b>Score ${r.score.toFixed(2)}</b> = 1 − Π(1 − weightᵢ × severityᵢ). Several moderate findings add up; one severe finding is enough on its own.</p>
          <p class="small muted">Below 0.35 low · 0.35-0.60 moderate · above 0.60 high. A pattern counts only if seen in at least 2 of 3 reps.</p></div>
        <div class="card stats4">
          <div><small>Clip</small><b>${q.duration_s ?? "-"} s</b></div><div><small>Frame rate</small><b>${q.fps ?? fps} fps</b></div>
          <div><small>Whole body</small><b>${q.full_body_share != null ? Math.round(q.full_body_share * 100) + "%" : "-"}</b></div><div><small>Movement</small><b>${Math.round((r.movement_confidence || 0) * 100)}% sure</b></div></div>`;
    }

    function askCoach(text) { close(); go("coach", { ask: text }); }
    $("#ask", el).onclick = () => askCoach(r.flags.length ? `Why is my risk ${r.risk_level.toLowerCase()}?` : "What should I work on next?");
    $("#share", el).onclick = () => {
      const ex = C.explanation(r, "English");
      const txt = `MoveSafe ${C.texts().movement_labels[r.movement]} screen: ${LEVEL_TXT[r.risk_level]} (${r.score.toFixed(2)}).\n${ex.summary}\n` +
        r.flags.map((f) => `• ${f.label}: ${f.value}`).join("\n") + `\nPlan: ${session.plan.exercises.map((c) => c.name).join(", ")}.\n(Screening aid, not a diagnosis.)`;
      if (!shareText("My MoveSafe result", txt)) { navigator.clipboard?.writeText(txt); toast("Summary copied"); }
    };
    renderFindings();
    requestAnimationFrame(() => seek(frame));
  }, { onClose: () => { playing = false; } });
}
