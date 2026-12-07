// Live squat coach tab and screen. Pose runs on the phone every frame.
import { detectLive, landmarker } from "./pose.js";
import { LiveSquatCoach } from "./livecoach.js";
import { drawSkeleton, cover } from "./charts.js";
import { S, registerTab, openScreen } from "./nav.js";
import { $, esc, icon, speak, vibrate, keepAwake, sheet } from "./ui.js";

let liveView = "auto";

registerTab("live", (view) => {
  view.innerHTML = `
    <header class="top"><div><p class="eyebrow">Live coach</p><h1>Squat with a coach</h1></div></header>
    <div class="card live-hero">
      <div class="live-anim" aria-hidden="true">${squatAnim()}</div>
      <p>Prop the phone up, step back until your whole body shows, and squat. The coach counts reps, measures depth and talks you through it.</p>
    </div>
    <div class="card"><div class="row between"><b>Where's the phone?</b>
      <div class="seg" id="lv">${["auto", "front", "side"].map((v) => `<button data-v="${v}" class="${liveView === v ? "on" : ""}">${v[0].toUpperCase() + v.slice(1)}</button>`).join("")}</div></div>
      <p class="small muted">Facing the phone: knee and chest-level cues. Side-on: depth, chest-up and heel cues.</p></div>
    <button class="btn primary xl" id="go">${icon("live")} Start live coach</button>
    <p class="small muted center">Frames are processed on this phone and never saved.</p>`;
  view.querySelectorAll("[data-v]").forEach((b) => b.onclick = () => { liveView = b.dataset.v; view.querySelectorAll("[data-v]").forEach((x) => x.classList.toggle("on", x === b)); vibrate(10); });
  $("#go", view).onclick = openLive;
  landmarker("lite").catch(() => {});
});

function squatAnim() {
  return `<svg viewBox="0 0 120 120"><g class="sq" stroke="var(--brand)" stroke-width="6" stroke-linecap="round" fill="none">
    <circle cx="60" cy="18" r="9"/><path class="torso" d="M60 28 L60 62"/><path class="arms" d="M60 38 L86 46"/>
    <path class="thigh" d="M60 62 L76 82"/><path class="shin" d="M76 82 L66 108"/></g><line x1="20" y1="110" x2="100" y2="110" stroke="var(--line)" stroke-width="3"/></svg>`;
}

function openLive() {
  let stream = null, raf = 0, facing = "user", busy = false, coach = new LiveSquatCoach(liveView === "auto" ? null : liveView), closed = false;
  const st = S.settings;
  openScreen((el, close) => {
    el.innerHTML = `
      <div class="cam live">
        <video playsinline muted autoplay></video><canvas></canvas>
        <div class="cam-top"><button class="icon-btn" data-x>${icon("close")}</button>
          <span class="pill" id="vw">Starting…</span><button class="icon-btn" id="flip">${icon("flip")}</button></div>
        <div class="reps" id="reps"><b>0</b><small>reps</small></div>
        <div class="depth"><div class="mark" title="A rep counts below this line"></div><i id="depth"></i><small>depth</small></div>
        <div class="cue" id="cue">Loading the pose model…</div>
        <div class="cam-bottom row center"><button class="btn danger" id="stop">${icon("stop")} Finish</button>
          <button class="btn ghost light" id="mute">${st.voice ? "🔊 Voice on" : "🔇 Voice off"}</button></div>
      </div>`;
    const video = $("video", el), canvas = $("canvas", el), ctx = canvas.getContext("2d");
    let voice = st.voice;
    el.querySelector("[data-x]").onclick = close;
    $("#mute", el).onclick = (e) => { voice = !voice; e.target.textContent = voice ? "🔊 Voice on" : "🔇 Voice off"; };
    $("#flip", el).onclick = () => { facing = facing === "user" ? "environment" : "user"; start(); };
    $("#stop", el).onclick = () => { const sm = coach.summary(); close(); showSummary(sm); };
    async function start() {
      stream?.getTracks().forEach((t) => t.stop());
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 960 }, height: { ideal: 720 } } });
      } catch (e) {
        $("#cue", el).textContent = "Camera blocked: allow camera access for MoveSafe in your phone settings.";
        return;
      }
      video.srcObject = stream;
      video.classList.toggle("mirror", facing === "user"); canvas.classList.toggle("mirror", facing === "user");
      await video.play().catch(() => {});
      cancelAnimationFrame(raf);
      tick();
    }
    let lastReps = 0, lastPhase = "up";
    async function tick() {
      if (closed) return;
      raf = requestAnimationFrame(tick);
      if (busy || !video.videoWidth) return;
      busy = true;
      try {
        const lm = await detectLive(video);
        const aspect = video.videoWidth / video.videoHeight;
        const s = coach.process(lm, aspect);
        canvas.width = canvas.clientWidth * devicePixelRatio; canvas.height = canvas.clientHeight * devicePixelRatio;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const box = cover(canvas.width, canvas.height, video.videoWidth, video.videoHeight);
        if (s.lm) drawSkeleton(ctx, s.lm, { box, hot: s.hot, width: 5 * devicePixelRatio, color: s.phase === "down" ? "#ffd166" : "#2fe0b5" });
        $("#vw", el).textContent = s.view ? `${s.view} view` : "no one in view";
        const cue = $("#cue", el);
        cue.textContent = s.cue || "";
        cue.className = "cue" + (s.good ? " good" : s.cue && s.phase === "down" ? " bad" : "");
        $("#depth", el).style.height = `${Math.min(100, Math.max(0, s.drop / 0.25 * 100))}%`;
        $("#depth", el).classList.toggle("deep", s.drop > 0.10);
        if (s.reps !== lastReps) {
          lastReps = s.reps;
          const r = $("#reps", el); r.querySelector("b").textContent = s.reps;
          r.classList.remove("pop"); void r.offsetWidth; r.classList.add("pop");
          vibrate(st.vibrate ? 60 : 0);
        }
        if (s.phase !== lastPhase) { lastPhase = s.phase; }
        if (s.newCue && voice) speak(s.newCue.replace(/^Good rep! (\d+)$/, "$1"), "English");
      } catch (e) { $("#cue", el).textContent = "Pose model loading…"; }
      busy = false;
    }
    keepAwake(true);
    start();
  }, { cls: "dark", onClose: () => { closed = true; cancelAnimationFrame(raf); stream?.getTracks().forEach((t) => t.stop()); keepAwake(false); } });
}

function showSummary(sm) {
  const grade = sm.reps === 0 ? "No reps counted yet" : sm.avgDepth > 0.2 ? "Deep, strong squats 💪" : sm.avgDepth > 0.14 ? "Solid depth 👍" : "Try sitting a little deeper";
  sheet(`<h3>Session summary</h3>
    <div class="stats4"><div><small>Reps</small><b>${sm.reps}</b></div><div><small>Avg depth</small><b>${Math.round(sm.avgDepth * 100)}%</b></div>
      <div><small>Best depth</small><b>${Math.round(sm.bestDepth * 100)}%</b></div><div><small>Cues</small><b>${sm.cues.reduce((a, c) => a + c[1], 0)}</b></div></div>
    <p><b>${grade}</b></p>
    ${sm.cues.length ? `<p class="small muted">Most common cues:</p><ul class="fixes">${sm.cues.slice(0, 4).map(([c, n]) => `<li>${esc(c)} <small>× ${n}</small></li>`).join("")}</ul>` : ""}
    <p class="small muted">Depth = how far your hips dropped, as a share of your height. A rep counts below 10%.</p>
    <div class="row end"><button class="btn primary" data-close>Done</button></div>`);
}
