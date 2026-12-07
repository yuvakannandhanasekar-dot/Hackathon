// Scan tab: pick a movement, record with the camera or choose a video, then
// track the body on the phone and run the risk engine.
import * as E from "./engine.js";
import * as C from "./coach.js";
import * as Store from "./store.js";
import { processVideo, detectLive, landmarker } from "./pose.js";
import { drawSkeleton, cover, contain } from "./charts.js";
import { S, registerTab, openScreen, popScreen } from "./nav.js";
import { $, esc, icon, speak, vibrate, keepAwake, toast, sheet } from "./ui.js";
import { openResult } from "./result.js";

const MOVES = [
  { id: "auto", name: "Auto-detect", note: "We'll work out what you're doing", em: "✨" },
  { id: "squat", name: "Squat", note: "Front: knees · Side: depth, heels, chest", em: "🏋️" },
  { id: "landing", name: "Jump-landing", note: "Front: knees · Side: soft landing", em: "🦘" },
  { id: "run", name: "Running", note: "Side view: stride, cadence, bounce", em: "🏃" },
];
const VIEWS = { auto: "Auto", front: "Front", side: "Side" };
const pick = { movement: "auto", view: "auto", seconds: 8, countdown: 5 };

registerTab("scan", (view) => {
  view.innerHTML = `
    <header class="top"><div><p class="eyebrow">Scan</p><h1>What are you doing?</h1></div></header>
    <div class="moves">${MOVES.map((m) => `
      <button class="move ${pick.movement === m.id ? "on" : ""}" data-move="${m.id}">
        <span class="em">${m.em}</span><b>${m.name}</b><small>${m.note}</small></button>`).join("")}</div>
    <div class="card">
      <div class="row between"><b>Camera view</b><div class="seg" id="viewseg">${Object.entries(VIEWS).map(([k, v]) =>
        `<button data-view="${k}" class="${pick.view === k ? "on" : ""}">${v}</button>`).join("")}</div></div>
      <p class="muted small" id="viewhint"></p>
    </div>
    <button class="btn primary xl" id="rec">${icon("camera")} Record with camera</button>
    <label class="btn ghost xl file">${icon("upload")} Choose a video<input type="file" accept="video/*" id="file" hidden></label>
    <button class="btn text" id="demo">${icon("sparkle")} No camera handy? Try a sample clip</button>
    <div class="card guide">
      <h3>Film it like this</h3>
      ${guideSvg()}
      <ul class="ticks">
        <li>Phone at hip height, 2-3 m away, propped up</li>
        <li>Whole body in view, feet included</li>
        <li>Good light, plain background if you can</li>
        <li>3 or more slow, controlled reps</li>
      </ul>
    </div>`;
  const hint = () => {
    const m = pick.movement, v = pick.view;
    $("#viewhint", view).textContent = m === "run" ? "Running is analysed from the side." :
      v === "front" ? "Front view checks knee alignment, trunk and hip control and left-right symmetry." :
      v === "side" ? "Side view checks landing softness, squat depth, heel lift and chest position." :
      "Front checks knees and symmetry; side checks depth, landing softness and running. Film both over time!";
  };
  hint();
  view.querySelectorAll("[data-move]").forEach((b) => b.onclick = () => {
    pick.movement = b.dataset.move; vibrate(10);
    view.querySelectorAll("[data-move]").forEach((x) => x.classList.toggle("on", x === b));
    if (pick.movement === "run" && pick.view === "front") { pick.view = "side"; view.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x.dataset.view === "side")); }
    hint();
  });
  view.querySelectorAll("[data-view]").forEach((b) => b.onclick = () => {
    pick.view = b.dataset.view; vibrate(10);
    view.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x === b)); hint();
  });
  $("#rec", view).onclick = () => openRecorder();
  $("#file", view).onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) analyseFile(f, URL.createObjectURL(f)); };
  $("#demo", view).onclick = demoPicker;
  landmarker(S.settings.accuracy === "fast" ? "lite" : "full").catch(() => {});   // warm up
});

function guideSvg() {
  return `<svg viewBox="0 0 320 120" class="guide-svg" aria-hidden="true">
    <line x1="10" y1="104" x2="310" y2="104" stroke="var(--line)" stroke-width="2"/>
    <rect x="34" y="62" width="14" height="24" rx="3" fill="var(--brand)"/><rect x="38" y="86" width="6" height="18" fill="var(--muted)"/>
    <path d="M48 70 L232 22 M48 74 L232 104" stroke="var(--brand)" stroke-dasharray="4 4" opacity=".6"/>
    <g stroke="var(--ink)" stroke-width="4" stroke-linecap="round" fill="none">
      <circle cx="250" cy="22" r="8"/><path d="M250 30v32M250 40l-14 12M250 40l14 12M250 62l-10 20 4 20M250 62l10 20-4 20"/></g>
    <text x="140" y="118" text-anchor="middle" font-size="11" fill="var(--muted)">2–3 m</text>
    <text x="41" y="56" text-anchor="middle" font-size="10" fill="var(--muted)">hip height</text></svg>`;
}

// -------------------------------------------------------------- recorder
function openRecorder() {
  let stream = null, raf = 0, facing = "environment", recorder = null, chunks = [], stopped = false, detecting = false;
  openScreen((el, close) => {
    el.innerHTML = `
      <div class="cam">
        <video playsinline muted autoplay></video><canvas></canvas>
        <div class="cam-top"><button class="icon-btn" data-x>${icon("close")}</button>
          <span class="pill" id="frame">Starting camera…</span><button class="icon-btn" id="flip">${icon("flip")}</button></div>
        <div class="count" id="count"></div>
        <div class="cam-bottom">
          <div class="opts">
            <div class="seg dark" id="secs">${[5, 8, 10, 15].map((s) => `<button data-s="${s}" class="${pick.seconds === s ? "on" : ""}">${s}s</button>`).join("")}</div>
            <div class="seg dark" id="cd">${[0, 3, 5, 10].map((s) => `<button data-c="${s}" class="${pick.countdown === s ? "on" : ""}">${icon("timer")}${s}</button>`).join("")}</div>
          </div>
          <button class="shutter" id="shutter" aria-label="Record"><svg viewBox="0 0 84 84"><circle cx="42" cy="42" r="38" class="track"/><circle cx="42" cy="42" r="38" class="prog"/></svg><span></span></button>
          <p class="cam-tip">${esc(MOVES.find((m) => m.id === pick.movement).name)} · ${VIEWS[pick.view]} view · prop the phone up, then tap record</p>
        </div>
      </div>`;
    const video = $("video", el), canvas = $("canvas", el), ctx = canvas.getContext("2d");
    el.querySelector("[data-x]").onclick = close;
    el.querySelectorAll("[data-s]").forEach((b) => b.onclick = () => { pick.seconds = +b.dataset.s; el.querySelectorAll("[data-s]").forEach((x) => x.classList.toggle("on", x === b)); });
    el.querySelectorAll("[data-c]").forEach((b) => b.onclick = () => { pick.countdown = +b.dataset.c; el.querySelectorAll("[data-c]").forEach((x) => x.classList.toggle("on", x === b)); });

    async function start() {
      stream?.getTracks().forEach((t) => t.stop());
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
      } catch (e) {
        $("#frame", el).textContent = "Camera blocked";
        sheet(`<h3>Camera not available</h3><p class="muted">${esc(e.message || e.name)}. Allow camera access for MoveSafe in your phone settings, or choose a video instead.</p><div class="row end"><button class="btn primary" data-close>OK</button></div>`);
        return;
      }
      video.srcObject = stream;
      video.classList.toggle("mirror", facing === "user");
      canvas.classList.toggle("mirror", facing === "user");
      await video.play().catch(() => {});
      loop();
    }
    async function loop() {
      cancelAnimationFrame(raf);
      const tick = async () => {
        raf = requestAnimationFrame(tick);
        if (detecting || recorder || !video.videoWidth) return;
        detecting = true;
        try {
          const lm = await detectLive(video);
          canvas.width = canvas.clientWidth * devicePixelRatio; canvas.height = canvas.clientHeight * devicePixelRatio;
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const box = cover(canvas.width, canvas.height, video.videoWidth, video.videoHeight);
          drawSkeleton(ctx, lm, { box, width: 3 * devicePixelRatio });
          const f = $("#frame", el);
          if (!lm) { f.textContent = "Step into the frame"; f.className = "pill bad"; }
          else {
            const vis = (i) => lm[i][3] > 0.5 && lm[i][1] > 0.01 && lm[i][1] < 0.99 && lm[i][0] > 0.01 && lm[i][0] < 0.99;
            const ok = vis(0) && (vis(27) || vis(28)) && (vis(31) || vis(32) || vis(29) || vis(30));
            f.textContent = ok ? "✓ Whole body in view" : !vis(0) ? "Step back: head cut off" : "Step back: feet not visible";
            f.className = "pill " + (ok ? "good" : "warn");
          }
        } catch (e) { $("#frame", el).textContent = "Pose model loading…"; }
        detecting = false;
      };
      tick();
    }
    $("#flip", el).onclick = () => { facing = facing === "user" ? "environment" : "user"; start(); };
    $("#shutter", el).onclick = async () => {
      if (recorder) { stopRec(); return; }
      if (!stream) return;
      el.querySelector(".opts").classList.add("hide");
      const cnt = $("#count", el);
      for (let s = pick.countdown; s > 0; s--) {
        if (stopped) return;
        cnt.textContent = s; cnt.classList.remove("pop"); void cnt.offsetWidth; cnt.classList.add("pop");
        if (S.settings.voice && s <= 3) speak(String(s), S.settings.lang);
        vibrate(20);
        await new Promise((r) => setTimeout(r, 1000));
      }
      cnt.textContent = "";
      if (stopped) return;
      if (S.settings.voice) speak("Go", S.settings.lang);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const mime = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((m) => window.MediaRecorder?.isTypeSupported?.(m));
      try { recorder = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 4e6 } : undefined); }
      catch (e) { toast("Recording isn't supported here: " + e.message); return; }
      chunks = [];
      recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      const t0 = performance.now();
      recorder.onstop = () => {
        const dur = (performance.now() - t0) / 1000;
        const blob = new Blob(chunks, { type: recorder.mimeType || mime || "video/webm" });
        recorder = null;
        if (stopped) return;
        stopped = true;
        stream.getTracks().forEach((t) => t.stop());
        popScreen(true);
        if (dur < 1.5) { toast("That was too short. Try again."); return; }
        analyseFile(blob, URL.createObjectURL(blob), dur);
      };
      recorder.start(250);
      el.classList.add("recording");
      $("#frame", el).textContent = "● REC"; $("#frame", el).className = "pill rec";
      const prog = el.querySelector(".prog"), L = 2 * Math.PI * 38;
      prog.style.strokeDasharray = `${L}`;
      const anim = () => {
        if (!recorder) return;
        const k = Math.min(1, (performance.now() - t0) / 1000 / pick.seconds);
        prog.style.strokeDashoffset = `${L * (1 - k)}`;
        if (k >= 1) stopRec(); else requestAnimationFrame(anim);
      };
      anim();
    };
    function stopRec() { if (recorder?.state === "recording") { vibrate(30); recorder.stop(); } }
    keepAwake(true);
    start();
  }, { cls: "dark", onClose: () => { stopped = true; cancelAnimationFrame(raf); try { recorder?.stop(); } catch { /* */ } stream?.getTracks().forEach((t) => t.stop()); keepAwake(false); } });
}

// -------------------------------------------------------------- processing
export async function analyseFile(blob, videoUrl, durationHint = 0) {
  const ctrl = new AbortController();
  let cancelled = false;
  const el = openScreen((el, close) => {
    el.innerHTML = `
      <div class="proc">
        <div class="proc-stage"><canvas></canvas></div>
        <h2 id="stage">Loading the pose model…</h2>
        <div class="pbar"><i id="bar"></i></div>
        <p class="muted" id="sub">Everything runs on this phone. Nothing is uploaded.</p>
        <ol class="steps"><li id="s1" class="on">Track 33 body points</li><li id="s2">Measure joint angles</li><li id="s3">Route to the right experts</li><li id="s4">Score and plan</li></ol>
        <button class="btn ghost" data-x>Cancel</button>
      </div>`;
    el.querySelector("[data-x]").onclick = () => { cancelled = true; ctrl.abort(); close(); };
  }, { cls: "dark" });
  const canvas = $("canvas", el), ctx = canvas.getContext("2d");
  keepAwake(true);
  try {
    const kind = S.settings.accuracy === "fast" ? "lite" : "full";
    const t0 = performance.now();
    const scan = await processVideo(blob, {
      kind, durationHint, signal: ctrl.signal,
      onFrame: ({ i, n, landmarks, canvas: src }) => {
        if (i === 0) $("#stage", el).textContent = "Tracking your body…";
        $("#bar", el).style.width = `${(100 * (i + 1) / n).toFixed(1)}%`;
        if (i % 2 === 0) {
          const W = canvas.clientWidth * devicePixelRatio, H = canvas.clientHeight * devicePixelRatio;
          if (canvas.width !== W) { canvas.width = W; canvas.height = H; }
          const box = contain(W, H, src.width, src.height);
          ctx.clearRect(0, 0, W, H);
          ctx.globalAlpha = 0.55; ctx.drawImage(src, box.x, box.y, box.w, box.h); ctx.globalAlpha = 1;
          drawSkeleton(ctx, landmarks, { box, width: 3 * devicePixelRatio });
        }
        const left = ((performance.now() - t0) / (i + 1)) * (n - i - 1) / 1000;
        $("#sub", el).textContent = `Frame ${i + 1} of ${n}${i > 5 ? ` · about ${Math.ceil(left)} s left` : ""}`;
      },
    });
    if (cancelled) return;
    for (const id of ["s1", "s2"]) $("#" + id, el).classList.add("done");
    $("#s3", el).classList.add("on");
    $("#stage", el).textContent = "Running the experts…";
    await new Promise((r) => setTimeout(r, 30));
    const res = E.analyseLandmarks(scan.lm, scan.present, scan.fps, scan.aspect, {
      movement: pick.movement === "auto" ? null : pick.movement, view: pick.view === "auto" ? null : pick.view, brightness: scan.brightness });
    keepAwake(false);
    popScreen(true);
    if (res.status !== "ok") { showRejected(res.quality); return; }
    const session = await saveResult(res, { source: blob instanceof File ? "gallery" : "camera" });
    openResult(session, { videoUrl, fresh: true });
  } catch (e) {
    keepAwake(false);
    if (cancelled || e.name === "AbortError") return;
    console.error(e);
    popScreen(true);
    sheet(`<h3>Couldn't analyse that clip</h3><p class="muted">${esc(e.message || String(e))}</p>
      <p class="small muted">Tip: try recording again in the app, or a shorter clip (5-15 s).</p><div class="row end"><button class="btn primary" data-close>OK</button></div>`);
  }
}

function showRejected(q) {
  sheet(`<h3>${icon("info")} Let's try that again</h3>
    <p class="muted">The clip didn't pass the quality check, so we didn't score it (a bad clip could give a wrong result).</p>
    <ul class="fixes">${q.fixes.map((f) => `<li>${esc(f)}</li>`).join("")}${q.warnings.map((f) => `<li class="warnl">${esc(f)}</li>`).join("")}</ul>
    <p class="small muted">Seen: ${q.duration_s} s · person in ${Math.round(q.person_detected * 100)}% of frames · whole body in ${Math.round(q.full_body_share * 100)}%</p>
    <div class="row end"><button class="btn primary" data-close>Got it</button></div>`);
}

export async function saveResult(res, extra = {}) {
  const st = S.settings;
  const eq = new Set(st.equipment);
  const plan = C.rulePlan(res.report, st.level, eq);
  const session = {
    created: new Date().toISOString(), report: res.report, plan, quality: res.quality,
    events: res.movement.events, windows: E.flagWindows(res), pk: Store.packLandmarks(res.seq), ...extra,
  };
  session.id = await Store.saveSession(session);
  S.sessions.unshift(session);
  if (res.report.flags.length || !Store.activePlan()) Store.setActivePlan({ ...plan, from: session.id, movement: res.report.movement });
  return session;
}

// -------------------------------------------------------------- demo clips
async function demoPicker() {
  const demos = await fetch("data/demo_samples.json").then((r) => r.json());
  const sh = sheet(`<h3>Sample clips</h3><p class="muted small">Recorded stick-figure clips with known faults, so you can explore without filming.</p>
    <div class="list">${demos.map((d, i) => `<button class="item" data-i="${i}"><span class="em">${d.movement === "squat" ? "🏋️" : d.movement === "landing" ? "🦘" : "🏃"}</span><span><b>${esc(d.label)}</b></span>${icon("chevron")}</button>`).join("")}</div>`);
  sh.el.querySelectorAll("[data-i]").forEach((b) => b.onclick = async () => {
    const d = demos[+b.dataset.i];
    sh.close();
    const res = E.analyseLandmarks(d.lm, d.lm.map(() => true), d.fps, d.aspect);
    const session = await saveResult(res, { source: "sample", label: d.label });
    openResult(session, { fresh: true });
  });
}
