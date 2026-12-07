"""Phone camera component: uses the camera of the device that opened the app.

Two modes, both running in the phone's browser (no extra app needed):

* ``coach``  - live squat coach. The phone shows its own camera preview at full
  frame rate and sends a small JPEG frame to the laptop whenever the previous
  one has been processed (back-pressure, so a slow network never builds a
  queue). The laptop runs MediaPipe and the live coach and sends back only the
  landmarks, the joints to highlight, the rep count and the cue, which the phone
  draws over its preview and can speak aloud.
* ``record`` - counts down, records a short clip with MediaRecorder and sends it
  to the laptop, where the full analysis pipeline runs exactly as for an upload.

Browsers only allow the camera on HTTPS pages (or on localhost), which is why
``start.bat`` serves MoveSafe over HTTPS with a self-signed certificate.
"""
from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from agents.base import SKELETON

_HTML = """
<div class="ms">
  <div class="stage">
    <div class="mirror">
      <video playsinline muted autoplay></video>
      <canvas></canvas>
    </div>
    <div class="placeholder">Camera is off</div>
    <div class="count" aria-live="assertive"></div>
    <div class="depth" aria-hidden="true"><div class="fill"></div><div class="mark"></div><span>depth</span></div>
    <div class="hud"><span class="reps"></span><span class="cue" aria-live="polite"></span></div>
  </div>
  <div class="bar">
    <button type="button" class="start primary">Start camera</button>
    <button type="button" class="flip">Switch camera</button>
    <button type="button" class="rec primary">Record and analyse</button>
    <button type="button" class="stop">Stop</button>
  </div>
  <div class="status" role="status"></div>
  <div class="summary" role="status"></div>
</div>
"""

_CSS = """
.ms { font-family: var(--st-font); color: var(--st-text-color); }
.stage { position: relative; background: #111; border-radius: var(--st-base-radius, 0.5rem);
         overflow: hidden; min-height: 220px; display: flex; align-items: center; justify-content: center; }
.mirror { position: relative; width: 100%; line-height: 0; }
.mirror.flipped { transform: scaleX(-1); }
video { display: block; width: 100%; height: auto; max-height: 70vh; object-fit: contain; }
canvas { position: absolute; left: 0; top: 0; pointer-events: none; }   /* placed over the picture in JS */
.placeholder { position: absolute; color: #bbb; font-size: 1rem; }
.count { position: absolute; font-size: 5rem; font-weight: 700; color: #fff;
         text-shadow: 0 2px 12px rgba(0,0,0,.8); }
.hud { position: absolute; left: 0; right: 0; bottom: 0; display: flex; gap: .75rem; align-items: center;
       padding: .5rem .75rem; background: rgba(0,0,0,.55); color: #fff; font-size: 1.1rem; min-height: 1.6rem; }
.hud:empty, .hud.hidden { display: none; }
.reps { font-weight: 700; white-space: nowrap; }
.cue.bad { color: #ff8a80; } .cue.good { color: #8eeaa1; }
.bar { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .6rem; }
button { font: inherit; padding: .5rem 1rem; border-radius: var(--st-button-radius, .5rem); cursor: pointer;
         border: 1px solid var(--st-border-color, #ccc); background: var(--st-secondary-background-color);
         color: var(--st-text-color); min-height: 2.6rem; }
button.primary { background: var(--st-primary-color); border-color: var(--st-primary-color); color: #fff; }
button:disabled { opacity: .45; cursor: default; }
button.hidden { display: none; }
.depth { position: absolute; right: .6rem; top: 12%; bottom: 22%; width: 1.1rem; border-radius: .6rem;
         background: rgba(255,255,255,.18); overflow: hidden; display: none; }
.depth.on { display: block; }
.depth .fill { position: absolute; left: 0; right: 0; top: 0; height: 0; background: #f2a33a;
               transition: height .15s ease-out; }
.depth .fill.deep { background: #34c759; }
.depth .mark { position: absolute; left: -2px; right: -2px; height: 3px; background: #fff; top: 40%; }
.depth span { position: absolute; bottom: -1.4rem; left: 50%; transform: translateX(-50%); font-size: .65rem;
              color: #ddd; }
.reps.pop { animation: pop .5s ease-out; }
@keyframes pop { 0% { transform: scale(1.6); color: #8eeaa1; } 100% { transform: scale(1); } }
.summary { margin-top: .5rem; padding: .6rem .8rem; border-radius: var(--st-base-radius, .5rem);
           background: var(--st-secondary-background-color); display: none; font-size: .95rem; }
.summary.on { display: block; }
.status { margin-top: .4rem; font-size: .9rem; opacity: .85; min-height: 1.2rem; }
.status.err { color: var(--st-red-color, #c62828); opacity: 1; }
"""

_JS = """
const STATE = new WeakMap();

function say(st, text) {
  if (!st.speak || !text || !(window.speechSynthesis || window.MoveSafeApp)) return;
  const now = Date.now();
  if (text === st.lastSpoken && now - st.lastSpokenAt < 3000) return;
  st.lastSpoken = text; st.lastSpokenAt = now;
  if (window.MoveSafeApp && window.MoveSafeApp.speak) { window.MoveSafeApp.speak(text); return; }  // Android app
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

function pickMime() {
  const types = ["video/webm;codecs=vp8", "video/webm;codecs=vp9", "video/webm", "video/mp4"];
  if (!window.MediaRecorder) return null;
  for (const t of types) { if (MediaRecorder.isTypeSupported(t)) return t; }
  return "";
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const q = (s) => parentElement.querySelector(s);
  const video = q("video"), canvas = q("canvas"), mirror = q(".mirror");
  const btnStart = q(".start"), btnFlip = q(".flip"), btnRec = q(".rec"), btnStop = q(".stop");
  const status = q(".status"), countEl = q(".count"), hud = q(".hud");
  const repsEl = q(".reps"), cueEl = q(".cue"), placeholder = q(".placeholder");
  const depth = q(".depth"), depthFill = q(".depth .fill"), summary = q(".summary");
  if (!video) return;

  let st = STATE.get(parentElement);
  if (!st) {
    st = { stream: null, facing: data.facing || "user", seq: 0, waiting: false, sentAt: 0, lastSeq: -1,
           timer: null, recording: false, lastSpoken: "", lastSpokenAt: 0, grab: document.createElement("canvas"),
           lastReps: 0, cues: {}, lastCue: "", startedAt: 0 };
    STATE.set(parentElement, st);
  }
  st.trigger = setTriggerValue;
  st.data = data;
  st.speak = !!data.speak;
  const mode = data.mode;

  const setStatus = (text, err) => { status.textContent = text || ""; status.classList.toggle("err", !!err); };
  const refreshButtons = () => {
    const on = !!st.stream;
    btnStart.classList.toggle("hidden", on);
    btnFlip.classList.toggle("hidden", !on || st.recording);
    btnStop.classList.toggle("hidden", !on || st.recording);
    btnRec.classList.toggle("hidden", mode !== "record");
    btnRec.disabled = st.recording;
    btnRec.textContent = `Record ${data.seconds} s and analyse`;
    placeholder.style.display = on ? "none" : "";
    hud.classList.toggle("hidden", mode !== "coach" || !on);
    depth.classList.toggle("on", mode === "coach" && on);
    mirror.classList.toggle("flipped", st.facing === "user");
  };

  function showSummary() {
    if (mode !== "coach" || !st.startedAt) return;
    const mins = ((Date.now() - st.startedAt) / 60000).toFixed(1);
    const cues = Object.entries(st.cues).sort((a, b) => b[1] - a[1]);
    summary.innerHTML = "";
    const h = document.createElement("strong");
    h.textContent = `Session: ${st.lastReps} reps in ${mins} min`;
    summary.appendChild(h);
    const p = document.createElement("div");
    p.textContent = cues.length ? "Cues you got: " + cues.map(([c, n]) => `${c} ×${n}`).join(" · ")
                                : "No form cues. Nice and steady!";
    summary.appendChild(p);
    summary.classList.add("on");
    st.startedAt = 0;
  }

  function stopCamera(quiet) {
    if (!quiet) showSummary();
    if (st.timer) { clearInterval(st.timer); st.timer = null; }
    if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
    st.stream = null; st.waiting = false;
    video.srcObject = null;
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    refreshButtons();
  }

  async function startCamera() {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("This browser only allows the camera on a secure page. Open MoveSafe with its https:// address " +
                "(start.bat prints it) and accept the certificate warning.", true);
      return false;
    }
    stopCamera(true);      // switching cameras keeps the session going
    try {
      st.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: st.facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      });
    } catch (e) {
      setStatus("Could not open the camera: " + (e && e.message ? e.message : e) +
                ". Allow camera access for this site and try again.", true);
      st.stream = null; refreshButtons();
      return false;
    }
    video.srcObject = st.stream;
    await video.play().catch(() => {});
    setStatus(mode === "coach" ? "Stand back so your whole body is in view, then squat."
                               : "Prop the phone up, step back so your whole body is in view.");
    if (mode === "coach") {
      st.timer = setInterval(tick, 40);
      if (!st.startedAt) { st.startedAt = Date.now(); st.cues = {}; st.lastCue = ""; }
      summary.classList.remove("on");
    }
    refreshButtons();
    return true;
  }

  function tick() {
    const d = st.data;
    if (!st.stream || d.mode !== "coach" || st.recording || video.readyState < 2) return;
    const now = performance.now();
    if (st.waiting && now - st.sentAt < 4000) return;          // wait for the laptop's answer
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    const w = Math.min(d.frame_width || 384, vw), h = Math.round(vh * w / vw);
    st.grab.width = w; st.grab.height = h;
    st.grab.getContext("2d").drawImage(video, 0, 0, w, h);
    const img = st.grab.toDataURL("image/jpeg", 0.65).split(",")[1];
    st.seq += 1; st.waiting = true; st.sentAt = now;
    st.trigger("frame", { seq: st.seq, img, w, h });
  }

  function drawResult(r) {
    const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
    if (canvas.width !== vw) canvas.width = vw;
    if (canvas.height !== vh) canvas.height = vh;
    fitCanvas();
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, vw, vh);
    if (r.lm) {
      const hot = new Set(r.hot || []);
      const P = (i) => [r.lm[i][0] * vw, r.lm[i][1] * vh];
      ctx.lineWidth = Math.max(3, vw / 160);
      for (const [a, b] of d_skeleton()) {
        if (Math.min(r.lm[a][2] ?? 1, r.lm[b][2] ?? 1) < 0.3) continue;   // [x, y, visibility]
        ctx.strokeStyle = hot.has(a) && hot.has(b) ? "#ff3b30" : "rgba(255,255,255,0.9)";
        const [x1, y1] = P(a), [x2, y2] = P(b);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
      for (let i = 11; i < r.lm.length; i++) {
        const [x, y] = P(i);
        ctx.fillStyle = hot.has(i) ? "#ff3b30" : "#34c759";
        ctx.beginPath(); ctx.arc(x, y, Math.max(4, vw / 130), 0, 2 * Math.PI); ctx.fill();
      }
    }
    repsEl.textContent = `Reps ${r.reps ?? 0}`;
    if ((r.reps ?? 0) > st.lastReps) {
      repsEl.classList.remove("pop"); void repsEl.offsetWidth; repsEl.classList.add("pop");
      if (navigator.vibrate) navigator.vibrate(60);
    }
    st.lastReps = r.reps ?? 0;
    const dv = Math.max(0, Math.min(1, (r.drop || 0) / 0.25));     // 0 standing .. 1 very deep
    depthFill.style.height = `${dv * 100}%`;
    depthFill.classList.toggle("deep", (r.drop || 0) >= 0.10);
    if (r.cue && !r.cue.startsWith("Good") && r.cue !== st.lastCue) st.cues[r.cue] = (st.cues[r.cue] || 0) + 1;
    st.lastCue = r.cue || "";
    const cue = r.person === false ? "Step into the frame" : (r.cue || (r.reps ? "" : "Squat when ready"));
    cueEl.textContent = cue;
    cueEl.className = "cue " + (cue.startsWith("Good") ? "good" : (r.cue || r.person === false) ? "bad" : "");
    if (r.cue) say(st, r.cue);
  }
  const d_skeleton = () => st.data.skeleton || [];

  // The video is letterboxed inside its element (object-fit: contain): put the canvas exactly over the picture.
  function fitCanvas() {
    const vw = video.videoWidth, vh = video.videoHeight, ew = video.clientWidth, eh = video.clientHeight;
    if (!vw || !vh || !ew || !eh) return;
    const k = Math.min(ew / vw, eh / vh), cw = vw * k, ch = vh * k;
    Object.assign(canvas.style, { left: `${(ew - cw) / 2}px`, top: `${(eh - ch) / 2}px`,
                                  width: `${cw}px`, height: `${ch}px` });
  }

  async function record() {
    if (!st.stream && !(await startCamera())) return;
    const mime = pickMime();
    if (mime === null) { setStatus("This browser cannot record video. Use Upload on the Analyse page.", true); return; }
    st.recording = true; refreshButtons();
    for (let n = data.countdown; n > 0; n--) {
      countEl.textContent = n; say(st, String(n));
      await new Promise((r) => setTimeout(r, 1000));
    }
    countEl.textContent = "";
    say(st, "Go");
    const chunks = [];
    let rec;
    try {
      rec = new MediaRecorder(st.stream, mime ? { mimeType: mime, videoBitsPerSecond: 2500000 } : undefined);
    } catch (e) {
      st.recording = false; refreshButtons();
      setStatus("Recording failed: " + e.message, true); return;
    }
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    const t0 = performance.now();
    const done = new Promise((r) => { rec.onstop = r; });
    rec.start(500);
    const secs = data.seconds;
    for (let left = secs; left > 0; left--) {
      setStatus(`Recording... ${left} s left`);
      await new Promise((r) => setTimeout(r, 1000));
    }
    rec.stop();
    await done;
    const duration = (performance.now() - t0) / 1000;
    say(st, "Done");
    const blob = new Blob(chunks, { type: rec.mimeType || mime || "video/webm" });
    setStatus(`Sending the ${(blob.size / 1e6).toFixed(1)} MB clip to the laptop...`);
    const b64 = await new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(String(fr.result).split(",")[1]);
      fr.onerror = rej;
      fr.readAsDataURL(blob);
    });
    st.recording = false;
    stopCamera(true);
    setStatus("Clip sent. The analysis appears below.");
    st.trigger("clip", { b64, mime: blob.type, duration, w: video.videoWidth, h: video.videoHeight, at: Date.now() });
  }

  btnStart.onclick = () => startCamera();
  btnStop.onclick = () => { stopCamera(); setStatus("Camera off."); };
  btnFlip.onclick = () => { st.facing = st.facing === "user" ? "environment" : "user"; startCamera(); };
  btnRec.onclick = () => record();

  if (mode === "coach" && st.stream && !st.timer) st.timer = setInterval(tick, 40);
  if (mode !== "coach" && st.timer) { clearInterval(st.timer); st.timer = null; }
  const r = data.result;
  if (mode === "coach" && r && r.seq !== st.lastSeq) {
    st.lastSeq = r.seq;
    if (r.seq >= st.seq) st.waiting = false;
    drawResult(r);
  }
  if (mode !== "coach") canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  refreshButtons();

  return () => {
    if (st.timer) clearInterval(st.timer);
    if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
    STATE.delete(parentElement);
  };
}
"""

_COMPONENT = st.components.v2.component("movesafe_phone_camera", html=_HTML, css=_CSS, js=_JS)


def phone_camera(*, mode: str, key: str, result: dict | None = None, seconds: int = 8, countdown: int = 5,
                 speak: bool = False, frame_width: int = 384,
                 on_frame: Callable[[], None] | None = None, on_clip: Callable[[], None] | None = None):
    """Mount the phone camera.

    ``on_frame`` fires for every live frame (payload in ``st.session_state[key].frame``:
    ``{seq, img (base64 JPEG), w, h}``); ``on_clip`` fires once per recorded clip
    (``st.session_state[key].clip``: ``{b64, mime, duration, w, h}``).
    """
    return _COMPONENT(
        key=key,
        data={"mode": mode, "result": result, "seconds": int(seconds), "countdown": int(countdown),
              "speak": bool(speak), "frame_width": int(frame_width), "skeleton": [list(e) for e in SKELETON]},
        on_frame_change=on_frame or (lambda: None),
        on_clip_change=on_clip or (lambda: None),
        height="content",
    )
