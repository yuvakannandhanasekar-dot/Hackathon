// MoveSafe risk engine: a faithful JavaScript port of the Python agents
// (kinematics, capture quality, movement classifier, router, six experts,
// risk coordinator). Thresholds and labels come from data/config.json and
// data/texts.json, exported from the Python source by mobile/export_data.py.
// Parity with Python is checked on the synthetic clips (tests.html).

export const NOSE = 0, L_SH = 11, R_SH = 12, L_HIP = 23, R_HIP = 24, L_KNEE = 25, R_KNEE = 26,
  L_ANK = 27, R_ANK = 28, L_HEEL = 29, R_HEEL = 30, L_FOOT = 31, R_FOOT = 32;
export const PARTS = { shoulder: [11, 12], hip: [23, 24], knee: [25, 26], ankle: [27, 28], heel: [29, 30] };
export const CONNECTIONS = [
  [11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31], [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
];

let CFG = null, TX = null;
export function setData(config, texts) { CFG = config; TX = texts; }
export const config = () => CFG;

// ------------------------------------------------------------------ numeric helpers (NumPy/SciPy semantics)
export function percentile(arr, q) {
  const s = Float64Array.from(arr).sort();
  const n = s.length;
  if (!n) return NaN;
  const pos = (n - 1) * q / 100, lo = Math.floor(pos), hi = Math.min(n - 1, lo + 1), t = pos - lo;
  return t >= 0.5 ? s[hi] - (s[hi] - s[lo]) * (1 - t) : s[lo] + (s[hi] - s[lo]) * t;
}
export const median = (a) => percentile(a, 50);
export const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
export function argmax(a, lo = 0, hi = a.length) { let j = lo; for (let i = lo; i < hi; i++) if (a[i] > a[j]) j = i; return j; }
export function argmin(a, lo = 0, hi = a.length) { let j = lo; for (let i = lo; i < hi; i++) if (a[i] < a[j]) j = i; return j; }
export function pyRound(x, nd = 0) {               // Python round(): half to even
  const f = 10 ** nd, y = x * f, r = Math.round(y);
  return (Math.abs(y % 1) === 0.5 ? 2 * Math.round(y / 2) : r) / f;
}
const r3 = (x) => Math.round(x * 1000) / 1000;
const deg = (r) => r * 180 / Math.PI;
const clip = (v, a, b) => Math.min(b, Math.max(a, v));

function corrcoef(a, b) {
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb);
}

// Savitzky-Golay with SciPy's default mode="interp": interior points use the
// centre row of the least-squares hat matrix, edges evaluate the polynomial
// fitted to the first / last window.
const _hat = new Map();
function hatMatrix(w, p) {
  const key = w * 100 + p;
  if (_hat.has(key)) return _hat.get(key);
  const A = [...Array(w)].map((_, i) => [...Array(p + 1)].map((__, k) => i ** k));
  const n = p + 1, M = [...Array(n)].map((_, r) => [...Array(n)].map((__, c) => A.reduce((s, row) => s + row[r] * row[c], 0)));
  const inv = [...Array(n)].map((_, r) => [...Array(n)].map((__, c) => (r === c ? 1 : 0)));
  for (let c = 0; c < n; c++) {                 // Gauss-Jordan
    let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]]; [inv[c], inv[piv]] = [inv[piv], inv[c]];
    const d = M[c][c];
    for (let k = 0; k < n; k++) { M[c][k] /= d; inv[c][k] /= d; }
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = M[r][c];
      for (let k = 0; k < n; k++) { M[r][k] -= f * M[c][k]; inv[r][k] -= f * inv[c][k]; }
    }
  }
  const H = [...Array(w)].map((_, i) => [...Array(w)].map((__, j) => {
    let s = 0;
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) s += A[i][a] * inv[a][b] * A[j][b];
    return s;
  }));
  _hat.set(key, H);
  return H;
}
export function savgol(x, w, p) {
  const n = x.length, H = hatMatrix(w, p), h = (w - 1) / 2, out = new Array(n);
  const mid = H[h];
  for (let i = h; i < n - h; i++) { let s = 0; for (let j = 0; j < w; j++) s += mid[j] * x[i - h + j]; out[i] = s; }
  for (let i = 0; i < h; i++) {
    let a = 0, b = 0;
    for (let j = 0; j < w; j++) { a += H[i][j] * x[j]; b += H[w - h + i][j] * x[n - w + j]; }
    out[i] = a; out[n - h + i] = b;
  }
  return out;
}
export function smoothSeries(x, window = 7, poly = 2) {
  const n = x.length;
  if (n < 5) return x.slice();
  const w = Math.min(window, n % 2 === 1 ? n : n - 1);
  if (w <= poly) return x.slice();
  return savgol(x, w, poly);
}

// scipy.signal.find_peaks(x, prominence=, distance=)
export function findPeaks(x, { prominence = 0, distance = 1 } = {}) {
  let peaks = [];
  const n = x.length;
  let i = 1;
  while (i < n - 1) {                            // local maxima incl. plateaus (middle sample)
    if (x[i - 1] < x[i]) {
      let ahead = i + 1;
      while (ahead < n - 1 && x[ahead] === x[i]) ahead++;
      if (x[ahead] < x[i]) { peaks.push(Math.floor((i + ahead - 1) / 2)); i = ahead; }
    }
    i++;
  }
  if (distance > 1 && peaks.length > 1) {        // keep the highest peaks first
    const keep = peaks.map(() => true);
    const order = peaks.map((_, k) => k).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
    for (let o = order.length - 1; o >= 0; o--) {
      const j = order[o];
      if (!keep[j]) continue;
      for (let k = j - 1; k >= 0 && peaks[j] - peaks[k] < distance; k--) keep[k] = false;
      for (let k = j + 1; k < peaks.length && peaks[k] - peaks[j] < distance; k++) keep[k] = false;
    }
    peaks = peaks.filter((_, k) => keep[k]);
  }
  if (prominence > 0) {
    peaks = peaks.filter((p) => {
      let lmin = x[p], rmin = x[p];
      for (let k = p; k >= 0 && x[k] <= x[p]; k--) lmin = Math.min(lmin, x[k]);
      for (let k = p; k < n && x[k] <= x[p]; k++) rmin = Math.min(rmin, x[k]);
      return x[p] - Math.max(lmin, rmin) >= prominence;
    });
  }
  return peaks;
}

function runs(mask) {
  const out = []; let start = null;
  mask.forEach((v, i) => {
    if (v && start === null) start = i;
    else if (!v && start !== null) { out.push([start, i]); start = null; }
  });
  if (start !== null) out.push([start, mask.length]);
  return out;
}

// ------------------------------------------------------------------ kinematics
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const mid2 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const norm = (v) => Math.hypot(v[0], v[1]);
export function angle3(a, b, c) {
  const ba = sub(a, b), bc = sub(c, b);
  const cos = (ba[0] * bc[0] + ba[1] * bc[1]) / (norm(ba) * norm(bc) + 1e-9);
  return deg(Math.acos(clip(cos, -1, 1)));
}
const fromVertical = (top, bottom) => { const v = sub(top, bottom); return deg(Math.atan2(Math.abs(v[0]), -v[1] + 1e-12)); };
const signedFromVertical = (top, bottom) => { const v = sub(top, bottom); return deg(Math.atan2(v[0], -v[1] + 1e-12)); };
function fppa(hip, knee, ankle, midX) {
  const mag = 180 - angle3(hip, knee, ankle);
  const dy = ankle[1] - hip[1];
  const frac = (knee[1] - hip[1]) / (Math.abs(dy) < 1e-9 ? 1e-9 : dy);
  const lineX = hip[0] + (ankle[0] - hip[0]) * frac;
  const offset = knee[0] - lineX, medial = Math.sign(midX - hip[0]);
  return mag * (offset * medial >= 0 ? 1 : -1);
}
export const toXY = (lm, aspect) => lm.map((f) => f.map((p) => [p[0] * aspect, p[1]]));

export function bodyHeight(xy) {
  return Math.max(percentile(xy.map((f) => ((f[L_ANK][1] + f[R_ANK][1]) / 2 - f[NOSE][1]) * 1.1), 90), 1e-3);
}
export function legLength(xy) {
  const lens = [];
  for (const [h, k, a] of [[L_HIP, L_KNEE, L_ANK], [R_HIP, R_KNEE, R_ANK]])
    for (const f of xy) lens.push(norm(sub(f[h], f[k])) + norm(sub(f[k], f[a])));
  return Math.max(median(lens), 1e-3);
}
export function detectView(xy, threshold = 0.35) {
  const r = xy.map((f) => {
    const shW = Math.abs(f[L_SH][0] - f[R_SH][0]), hipW = Math.abs(f[L_HIP][0] - f[R_HIP][0]);
    const torso = norm(sub(mid2(f[L_SH], f[R_SH]), mid2(f[L_HIP], f[R_HIP]))) + 1e-9;
    return (shW + hipW * 1.3) / 2 / torso;
  });
  const ratio = median(r);
  return [ratio >= threshold ? "front" : "side", ratio];
}
function facingDirection(xy) {
  let d = median(xy.map((f) => (f[L_FOOT][0] + f[R_FOOT][0]) / 2 - (f[L_HEEL][0] + f[R_HEEL][0]) / 2));
  if (Math.abs(d) < 1e-6) d = median(xy.map((f) => f[NOSE][0] - (f[L_SH][0] + f[R_SH][0]) / 2));
  return d >= 0 ? 1 : -1;
}

export function computeAngles(xy) {
  const H = bodyHeight(xy), out = {};
  const col = (fn) => xy.map(fn);
  const sides = { L: [L_SH, L_HIP, L_KNEE, L_ANK], R: [R_SH, R_HIP, R_KNEE, R_ANK] };
  for (const [s, [sh, hip, knee, ank]] of Object.entries(sides)) {
    out[`knee_flex_${s}`] = col((f) => 180 - angle3(f[hip], f[knee], f[ank]));
    out[`hip_flex_${s}`] = col((f) => 180 - angle3(f[sh], f[hip], f[knee]));
    out[`shin_${s}`] = col((f) => fromVertical(f[knee], f[ank]));
    out[`fppa_${s}`] = col((f) => fppa(f[hip], f[knee], f[ank], (f[L_HIP][0] + f[R_HIP][0]) / 2));
  }
  out.trunk_flex = col((f) => fromVertical(mid2(f[L_SH], f[R_SH]), mid2(f[L_HIP], f[R_HIP])));
  out.trunk_lean = col((f) => signedFromVertical(mid2(f[L_SH], f[R_SH]), mid2(f[L_HIP], f[R_HIP])));
  out.knee_ankle_ratio = col((f) => Math.abs(f[L_KNEE][0] - f[R_KNEE][0]) / Math.max(Math.abs(f[L_ANK][0] - f[R_ANK][0]), 1e-6));
  out.pelvic_tilt = col((f) => { const dv = sub(f[L_HIP], f[R_HIP]); return deg(Math.atan2(dv[1], Math.abs(dv[0]) + 1e-9)); });
  for (const [s, heel, toe] of [["L", L_HEEL, L_FOOT], ["R", R_HEEL, R_FOOT]]) {
    const gap = col((f) => f[toe][1] - f[heel][1]), base = percentile(gap, 20);
    out[`heel_rise_${s}`] = gap.map((g) => Math.max(0, (g - base) / H));
  }
  const hipW = median(col((f) => Math.max(Math.abs(f[L_HIP][0] - f[R_HIP][0]), 1e-6)));
  out.hip_shift = col((f) => ((f[L_HIP][0] + f[R_HIP][0]) / 2 - (f[L_ANK][0] + f[R_ANK][0]) / 2) / hipW);
  return out;
}

function interpolateGaps(lm, present, maxGap) {
  lm = lm.slice(); present = present.slice();
  const idx = present.flatMap((p, i) => (p ? [i] : []));
  for (let k = 0; k + 1 < idx.length; k++) {
    const a = idx[k], b = idx[k + 1], gap = b - a - 1;
    if (gap > 0 && gap <= maxGap) {
      for (let g = 1; g <= gap; g++) {
        const w = g / (gap + 1);
        lm[a + g] = lm[a].map((p, j) => p.map((v, c) => (1 - w) * v + w * lm[b][j][c]));
        present[a + g] = true;
      }
    }
  }
  return [lm, present];
}

export function buildSequence(lm, present, fps, aspect, view = null) {
  const pc = CFG.pose;
  [lm, present] = interpolateGaps(lm, present, pc.max_gap_frames);
  const idx = present.flatMap((p, i) => (p ? [i] : []));
  if (idx.length < 10) throw new Error("No person was detected in enough frames. Make sure your whole body is in view.");
  const frames = [], frameIndex = [];
  for (let i = idx[0]; i <= idx[idx.length - 1]; i++) if (present[i]) { frames.push(lm[i]); frameIndex.push(i); }
  const T = frames.length;
  const sm = frames.map((f) => f.map((p) => p.slice()));
  for (let j = 0; j < 33; j++) for (let c = 0; c < 3; c++) {
    const s = smoothSeries(frames.map((f) => f[j][c]), pc.smoothing_window, pc.smoothing_poly);
    for (let t = 0; t < T; t++) sm[t][j][c] = s[t];
  }
  const xy = toXY(sm, aspect);
  const [autoView, ratio] = detectView(xy, CFG.capture_quality.side_view_ratio);
  const visibility = {};
  for (const [part, ids] of Object.entries(PARTS)) {
    let s = 0; for (const f of sm) for (const id of ids) s += clip(f[id][3], 0, 1);
    visibility[part] = s / (T * ids.length);
  }
  return {
    fps, aspect, lm: sm, frameIndex, T, view: view || autoView, viewRatio: ratio, xy,
    angles: computeAngles(xy), H: bodyHeight(xy), leg: legLength(xy), facing: facingDirection(xy), visibility,
    timeOf: (i) => frameIndex[i] / fps, keyframeOf: (i) => frameIndex[i], a(k) { return this.angles[k]; },
  };
}

// ------------------------------------------------------------------ capture quality
function partOk(frame, ids, margin = 0.005) {
  let vmax = -Infinity;
  for (const id of ids) {
    const [x, y, , v] = frame[id];
    if (!(x > margin && x < 1 - margin && y > margin && y < 1 - margin)) return false;
    vmax = Math.max(vmax, v);
  }
  return vmax > 0.5;
}

export function captureQuality(lm, present, fps, aspect, { brightness = null } = {}) {
  const c = CFG.capture_quality, checks = {}, fixes = [], warnings = [];
  const n = present.length, duration = n / Math.max(fps, 1e-6);
  checks.duration = c.min_duration_s <= duration && duration <= c.max_duration_s;
  if (duration < c.min_duration_s) fixes.push(`The clip is only ${duration.toFixed(1)} s. Record 5-10 seconds with at least 2-3 reps.`);
  else if (duration > c.max_duration_s) fixes.push(`The clip is ${duration.toFixed(0)} s long. Trim it to 5-10 seconds (max ${c.max_duration_s.toFixed(0)} s).`);
  checks.fps = fps >= c.min_fps;
  if (!checks.fps) warnings.push(`Frame rate is ${fps.toFixed(0)} fps. Use the normal video mode (30 fps or more) for fast moves.`);
  const detected = n ? present.filter(Boolean).length / n : 0;
  checks.person = detected >= 0.6;
  if (!checks.person) fixes.push("We could not see a person in most of the clip. Stand 2-3 m from the phone, facing it or side-on, with your whole body in view.");
  let visibleShare = 0;
  const pl = lm.filter((_, i) => present[i]);
  if (pl.length) {
    const body = TX.body, share = {};
    let full = 0;
    for (const f of pl) {
      let all = true;
      for (const [p, ids] of Object.entries(body)) {
        const ok = partOk(f, ids);
        share[p] = (share[p] || 0) + (ok ? 1 : 0);
        all = all && ok;
      }
      if (all) full++;
    }
    visibleShare = full / pl.length;
    checks.full_body = visibleShare >= c.min_body_visible;
    if (!checks.full_body) {
      const worst = Object.keys(body).reduce((a, b) => (share[b] < share[a] ? b : a));
      fixes.push(TX.capture_fixes[worst]);
    }
    if (bodyHeight(toXY(pl, aspect)) < 0.35) warnings.push("You look small in the frame. Move closer so your body fills about two-thirds of the frame height.");
  } else checks.full_body = false;
  if (brightness && brightness.length) {
    checks.light = median(brightness) >= c.min_brightness;
    if (!checks.light) fixes.push("The video is too dark. Turn on a light or face a window.");
  }
  let view = "front", ratio = 0;
  if (pl.length >= 5) [view, ratio] = detectView(toXY(pl, aspect), c.side_view_ratio);
  const passed = ["duration", "person", "full_body", "light"].every((k) => checks[k] ?? true);
  return { pass: passed, checks, fixes, warnings, view, view_ratio: r3(ratio), duration_s: pyRound(duration, 2),
    fps: pyRound(fps, 1), person_detected: r3(detected), full_body_share: r3(visibleShare) };
}

// ------------------------------------------------------------------ movement classifier
function signals(seq) {
  const { xy, H } = seq;
  const hip_y = xy.map((f) => (f[L_HIP][1] + f[R_HIP][1]) / 2 / H);
  const lifts = {};
  for (const [s, ank, heel, toe] of [["L", L_ANK, L_HEEL, L_FOOT], ["R", R_ANK, R_HEEL, R_FOOT]]) {
    const y = xy.map((f) => Math.max(f[ank][1], f[heel][1], f[toe][1]));
    const ground = percentile(y, 95);
    lifts[s] = y.map((v) => (ground - v) / H);
  }
  return { hip_y, lift_L: lifts.L, lift_R: lifts.R };
}

function classify(sig, fps, cc) {
  const { lift_L: lL, lift_R: lR, hip_y } = sig;
  const ampL = percentile(lL, 95), ampR = percentile(lR, 95);
  const corr = std(lL) > 1e-6 && std(lR) > 1e-6 ? corrcoef(lL, lR) : 0;
  const bothOff = lL.map((v, i) => Math.min(v, lR[i]) > cc.flight_min_height);
  const flights = runs(bothOff).filter(([a, b]) => b - a >= Math.max(2, Math.trunc(0.08 * fps)));
  const hipRange = percentile(hip_y, 98) - percentile(hip_y, 2);
  if (Math.min(ampL, ampR) > cc.run_min_ankle_amp && corr < cc.run_max_ankle_corr)
    return ["run", Math.min(0.97, 0.6 + 0.4 * Math.abs(corr)), `feet lift alternately (left/right correlation ${corr.toFixed(2)})`];
  if (flights.length && corr > 0.3)
    return ["landing", Math.min(0.95, 0.7 + 0.08 * flights.length), `${flights.length} flight phase(s) with both feet off the ground`];
  if (hipRange > cc.squat_min_depth)
    return ["squat", Math.min(0.95, 0.6 + hipRange), `hips travel ${(hipRange * 100).toFixed(0)}% of body height with feet planted`];
  if (flights.length) return ["landing", 0.55, "flight phase found"];
  return ["squat", 0.4, "little movement detected; assuming squat"];
}

function squatEvents(seq, sig) {
  const hip = sig.hip_y;
  const prom = Math.max(0.02, 0.5 * (percentile(hip, 98) - percentile(hip, 2)));
  const bottoms = findPeaks(hip, { prominence: prom, distance: Math.max(1, Math.trunc(0.8 * seq.fps)) });
  return bottoms.map((b, k) => {
    const lo = k > 0 ? bottoms[k - 1] : 0, hi = k + 1 < bottoms.length ? bottoms[k + 1] : seq.T - 1;
    const start = argmin(hip, lo, b + 1), end = argmin(hip, b, hi + 1);
    return { rep: k + 1, start: seq.timeOf(start), bottom: seq.timeOf(b), end: seq.timeOf(end),
      i_start: start, i_bottom: b, i_end: end };
  });
}

function landingEvents(seq, sig, cc) {
  const thr = cc.flight_min_height, { lift_L: lL, lift_R: lR, hip_y } = sig, down = thr * 0.5;
  const bothOff = lL.map((v, i) => Math.min(v, lR[i]) > thr);
  const flights = runs(bothOff).filter(([a, b]) => b - a >= Math.max(2, Math.trunc(0.08 * seq.fps)));
  const win = Math.max(3, Math.trunc(0.45 * seq.fps)), events = [];
  flights.forEach(([, fEnd], k) => {
    if (fEnd >= seq.T - 3) return;
    const ic = {};
    for (const [s, lift] of [["L", lL], ["R", lR]]) { let j = fEnd; while (j < seq.T - 1 && lift[j] > down) j++; ic[s] = j; }
    const iC = Math.min(ic.L, ic.R);
    const nxt = k + 1 < flights.length ? flights[k + 1][0] : seq.T;
    const hi = Math.min(seq.T, iC + win, nxt);
    const iMax = argmax(hip_y, iC, hi), iEnd = Math.min(seq.T - 1, hi - 1);
    events.push({ rep: events.length + 1, initial_contact: seq.timeOf(iC), max_knee_flex: seq.timeOf(iMax),
      end: seq.timeOf(iEnd), contact_L: seq.timeOf(ic.L), contact_R: seq.timeOf(ic.R),
      i_contact: iC, i_max: iMax, i_end: iEnd });
  });
  return events;
}

function runEvents(seq, sig) {
  const events = [];
  for (const s of ["L", "R"]) {
    const lift = sig[`lift_${s}`], amp = percentile(lift, 95);
    const down = lift.map((v) => v < Math.max(0.012, 0.12 * amp));
    for (const [a] of runs(down)) if (a !== 0) events.push({ foot: s, contact: seq.timeOf(a), i_contact: a });
  }
  events.sort((a, b) => a.i_contact - b.i_contact);
  events.forEach((e, k) => { e.rep = k + 1; });
  return events;
}

export function classifyMovement(seq, override = null) {
  const cc = CFG.classifier, sig = signals(seq);
  let [guess, conf, why] = classify(sig, seq.fps, cc);
  const ok = ["squat", "landing", "run"].includes(override);
  const movement = ok ? override : guess;
  if (ok && override !== guess) { conf = 0.6; why = `user selected ${override} (auto-detect suggested ${guess})`; }
  const events = { squat: squatEvents, landing: landingEvents, run: runEvents }[movement](seq, sig, cc);
  const out = { movement, confidence: pyRound(conf, 2), auto_guess: guess, reason: why, events, signals: sig };
  if (movement === "run") {
    out.cadence_spm = events.length < 3 ? null
      : pyRound(60 * (events.length - 1) / Math.max(events[events.length - 1].contact - events[0].contact, 1e-6), 1);
  }
  return out;
}

// ------------------------------------------------------------------ router
export function route(movement, view, visibility) {
  const rc = CFG.router, logits = {}, skipped = [], quality = {};
  for (const [name, spec] of Object.entries(rc.experts)) {
    if (!spec.movements.includes(movement)) {
      skipped.push({ expert: name, reason: `not used for ${(TX.movement_labels[movement] || movement).toLowerCase()}`, hint: null });
      continue;
    }
    if (!spec.views.includes(view)) {
      skipped.push({ expert: name, reason: `needs ${spec.views.join(" or ")} view`, hint: TX.unlock_hints[name] });
      continue;
    }
    const q = spec.parts.reduce((s, p) => s + (visibility[p] || 0), 0) / spec.parts.length;
    quality[name] = r3(q);
    if (q < rc.q_min) {
      const worst = spec.parts.reduce((a, b) => ((visibility[b] || 0) < (visibility[a] || 0) ? b : a));
      skipped.push({ expert: name, reason: `${worst}s not clearly visible (${q.toFixed(2)})`, hint: `make sure your ${worst}s are in frame and well lit` });
      continue;
    }
    logits[name] = Math.log(spec.prior) + rc.beta * q;
  }
  const weights = {};
  const vals = Object.values(logits);
  if (vals.length) {
    const m = Math.max(...vals), z = vals.reduce((s, v) => s + Math.exp(v - m), 0);
    for (const [n, v] of Object.entries(logits)) weights[n] = Math.round(Math.exp(v - m) / z * 1e4) / 1e4;
  }
  return { weights, skipped, quality, movement, view };
}

// ------------------------------------------------------------------ experts
export function severity(value, threshold, span, lowerIsWorse = false) {
  const excess = lowerIsWorse ? threshold - value : value - threshold;
  if (excess <= 0) return 0;
  return Math.min(1, 0.4 + 0.6 * excess / Math.max(span, 1e-6));
}
export function flagLabel(id, side = "-") {
  const label = TX.flag_labels[id] || id.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  const s = TX.side_labels[side] || "";
  return s ? `${label} (${s})` : label;
}
const win = (seq, c, half = 0.15) => { const w = Math.max(1, pyRound(half * seq.fps)); return [Math.max(0, c - w), Math.min(seq.T, c + w + 1)]; };
function peak(arr, [a, b], mode = "max") { const j = mode === "max" ? argmax(arr, a, b) : argmin(arr, a, b); return [arr[j], j]; }
const nearSide = (seq) => (mean(seq.lm.map((f) => f[25][3])) >= mean(seq.lm.map((f) => f[26][3])) ? "L" : "R");
function anchorOf(movement, ev) {
  const m = movement.movement;
  if (m === "squat") return [ev.i_bottom, null];
  if (m === "landing") return [ev.i_max, [ev.i_contact, ev.i_end + 1]];
  return [ev.i_contact, null];
}
const LR = (s) => (s === "L" ? "left" : "right");
const pct0 = (v) => `${(v * 100).toFixed(0)}%`;

function makeFlagger(seq, out) {
  return (id, { value, threshold, span, lower = false, side = "-", rep = 1, frame = 0, text, cap = 1, global = false }) => {
    const sev = severity(value, threshold, span, lower) * cap;
    if (sev <= 0) return false;
    const f = { id, side, rep, severity: r3(clip(sev, 0, 1)), value: text, value_num: Math.round(value * 100) / 100,
      t: r3(seq.timeOf(frame)), keyframe: seq.keyframeOf(frame), frame };
    if (global) f.global = true;
    out.flags.push(f);
    return true;
  };
}

const EXPERTS = {
  knee_alignment: { parts: ["hip", "knee", "ankle"], evaluate(seq, mv, out, th, flag) {
    for (const ev of mv.events) {
      const [anchor, sl0] = anchorOf(mv, ev), sl = sl0 || win(seq, anchor, 0.3);
      const row = { rep: ev.rep };
      let flagged = false;
      for (const s of ["L", "R"]) {
        const [val, i] = peak(seq.a(`fppa_${s}`), sl);
        row[`fppa_${s}`] = pyRound(val, 1);
        flagged = flag("dynamic_knee_valgus", { value: val, threshold: th.fppa_deg, span: th.fppa_span, side: s, rep: ev.rep,
          frame: i, text: `FPPA ${val.toFixed(0)}° (${LR(s)} knee)` }) || flagged;
      }
      const [ratio, i] = peak(seq.a("knee_ankle_ratio"), sl, "min");
      row.knee_ankle_ratio = pyRound(ratio, 2);
      if (!flagged) {
        const worse = row.fppa_L >= row.fppa_R ? "L" : "R";
        flag("dynamic_knee_valgus", { value: ratio, threshold: th.knee_ankle_ratio, span: 0.3, lower: true, side: worse,
          rep: ev.rep, frame: i, text: `knee:ankle ratio ${ratio.toFixed(2)}` });
      }
      out.measures.push(row);
    }
    const ms = out.measures;
    out.summary = { fppa_L_max: Math.max(...ms.map((r) => r.fppa_L)), fppa_R_max: Math.max(...ms.map((r) => r.fppa_R)),
      knee_ankle_ratio_min: Math.min(...ms.map((r) => r.knee_ankle_ratio)) };
  } },

  landing_mech: { parts: ["shoulder", "hip", "knee", "ankle"], evaluate(seq, mv, out, th, flag) {
    const s = nearSide(seq), kf = seq.a(`knee_flex_${s}`), trunk = seq.a("trunk_flex");
    for (const ev of mv.events) {
      const ic = ev.i_contact, kfIc = kf[ic];
      const [kfMax, iMax] = peak(kf, [ic, ev.i_end + 1]);
      const disp = kfMax - kfIc, tr = trunk[iMax];
      out.measures.push({ rep: ev.rep, knee_flex_ic: pyRound(kfIc, 1), knee_flex_max: pyRound(kfMax, 1),
        knee_disp: pyRound(disp, 1), trunk_flex_at_max: pyRound(tr, 1) });
      flag("stiff_landing", { value: kfIc, threshold: th.knee_flex_ic_deg, span: 20, lower: true, rep: ev.rep, frame: ic,
        text: `knee bend at contact ${kfIc.toFixed(0)}° (aim > ${th.knee_flex_ic_deg.toFixed(0)}°)` });
      flag("limited_knee_bend", { value: disp, threshold: th.knee_disp_deg, span: 25, lower: true, rep: ev.rep, frame: iMax,
        text: `knee bends only ${disp.toFixed(0)}° after contact (aim > ${th.knee_disp_deg.toFixed(0)}°)` });
      flag("upright_trunk_landing", { value: tr, threshold: th.trunk_flex_deg, span: 10, lower: true, rep: ev.rep, frame: iMax,
        cap: 0.7, text: `trunk bend ${tr.toFixed(0)}° at deepest point (aim > ${th.trunk_flex_deg.toFixed(0)}°)` });
    }
    const ms = out.measures;
    out.summary = { knee_flex_ic_min: Math.min(...ms.map((r) => r.knee_flex_ic)), knee_disp_min: Math.min(...ms.map((r) => r.knee_disp)) };
  } },

  trunk_hip: { parts: ["shoulder", "hip"], evaluate(seq, mv, out, th, flag) {
    const mL = median(seq.a("trunk_lean")), mT = median(seq.a("pelvic_tilt"));
    const lean = seq.a("trunk_lean").map((v) => v - mL), tilt = seq.a("pelvic_tilt").map((v) => v - mT);
    const absLean = lean.map(Math.abs), absTilt = tilt.map(Math.abs), shift = seq.a("hip_shift"), m = mv.movement;
    for (const ev of mv.events) {
      const [anchor, sl0] = anchorOf(mv, ev), sl = sl0 || win(seq, anchor, m === "run" ? 0.12 : 0.25);
      const [vLean, iLean] = peak(absLean, sl), [vTilt, iTilt] = peak(absTilt, sl);
      const row = { rep: ev.rep, trunk_lean: pyRound(vLean, 1), pelvic_drop: pyRound(vTilt, 1) };
      const sideLean = lean[iLean] > 0 ? "L" : "R";
      flag("lateral_trunk_lean", { value: vLean, threshold: th.trunk_lean_deg, span: 10, side: sideLean, rep: ev.rep, frame: iLean,
        text: `trunk leans ${vLean.toFixed(0)}° to the ${LR(sideLean)}` });
      const sideDrop = tilt[iTilt] > 0 ? "L" : "R";
      flag("pelvic_drop", { value: vTilt, threshold: th.pelvic_drop_deg, span: 5, side: sideDrop, rep: ev.rep, frame: iTilt,
        cap: 0.8, text: `${LR(sideDrop)} hip drops ${vTilt.toFixed(0)}°` });
      if (m === "squat") {
        const base = shift[ev.i_start], d = shift.slice(sl[0], sl[1]).map((v) => v - base);
        const j = argmax(d.map(Math.abs)), v = Math.abs(d[j]), side = d[j] > 0 ? "L" : "R";
        row.hip_shift = r3(v);
        flag("hip_shift", { value: v, threshold: th.hip_shift_frac, span: 0.15, side, rep: ev.rep, frame: sl[0] + j, cap: 0.8,
          text: `hips shift ${pct0(v)} of hip width to the ${LR(side)}` });
      }
      out.measures.push(row);
    }
    const ms = out.measures;
    out.summary = { trunk_lean_max: Math.max(...ms.map((r) => r.trunk_lean)), pelvic_drop_max: Math.max(...ms.map((r) => r.pelvic_drop)) };
  } },

  squat_tech: { parts: ["shoulder", "hip", "knee", "ankle", "heel"], evaluate(seq, mv, out, th, flag) {
    const sideView = seq.view === "side", near = nearSide(seq);
    for (const ev of mv.events) {
      const repSl = [ev.i_start, ev.i_end + 1], bsl = win(seq, ev.i_bottom, 0.2), row = { rep: ev.rep };
      const heel = { L: peak(seq.a("heel_rise_L"), repSl), R: peak(seq.a("heel_rise_R"), repSl) };
      row.heel_rise = r3(Math.max(heel.L[0], heel.R[0]));
      const lifted = sideView ? ["L", "R"].filter((s) => heel[s][0] > th.heel_rise_frac) : [];
      if (lifted.length) {
        const s = lifted.length === 1 ? lifted[0] : "both";
        const best = heel.L[0] > heel.R[0] || (heel.L[0] === heel.R[0] && heel.L[1] >= heel.R[1]) ? heel.L : heel.R;
        flag("heel_lift", { value: best[0], threshold: th.heel_rise_frac, span: 0.03, side: s, rep: ev.rep, frame: best[1],
          text: `heels rise ${(best[0] * 100).toFixed(1)}% of body height` });
      }
      if (sideView) {
        const shin = seq.a(`shin_${near}`), diff = seq.a("trunk_flex").map((v, i) => v - shin[i]);
        const [v, i] = peak(diff, bsl);
        row.trunk_shin_diff = pyRound(v, 1);
        flag("excessive_forward_lean", { value: v, threshold: th.trunk_shin_diff_deg, span: 20, rep: ev.rep, frame: i,
          text: `chest ${v.toFixed(0)}° further forward than shins` });
        const [depth, i2] = peak(seq.a(`knee_flex_${near}`), bsl);
        row.depth_knee_flex = pyRound(depth, 1);
        flag("insufficient_depth", { value: depth, threshold: th.min_depth_knee_flex_deg, span: 30, lower: true, rep: ev.rep,
          frame: i2, cap: 0.6, text: `knee bend ${depth.toFixed(0)}° at the bottom (aim > ${th.min_depth_knee_flex_deg.toFixed(0)}°)` });
      }
      out.measures.push(row);
    }
    const ms = out.measures;
    out.summary = { heel_rise_max: Math.max(...ms.map((r) => r.heel_rise)) };
    if (sideView) out.summary.depth_min = Math.min(...ms.map((r) => r.depth_knee_flex));
  } },

  running_gait: { parts: ["hip", "knee", "ankle", "heel"], evaluate(seq, mv, out, th, flag) {
    const xy = seq.xy, hipX = xy.map((f) => (f[L_HIP][0] + f[R_HIP][0]) / 2);
    for (const ev of mv.events) {
      const i = ev.i_contact, s = ev.foot, ank = s === "L" ? L_ANK : R_ANK;
      const ahead = (xy[i][ank][0] - hipX[i]) * seq.facing / seq.leg;
      out.measures.push({ rep: ev.rep, foot: s, ankle_ahead: r3(ahead) });
      flag("overstride", { value: ahead, threshold: th.overstride_frac, span: 0.15, side: s, rep: ev.rep, frame: i,
        text: `foot lands ${pct0(ahead)} of leg length ahead of hips` });
    }
    out.n_reps_by_side = { L: mv.events.filter((e) => e.foot === "L").length, R: mv.events.filter((e) => e.foot === "R").length };
    const cad = mv.cadence_spm, hipY = xy.map((f) => (f[L_HIP][1] + f[R_HIP][1]) / 2 / seq.H);
    const contacts = mv.events.map((e) => e.i_contact), bounces = [];
    for (let k = 0; k + 1 < contacts.length; k++) {
      const a = contacts[k], b = contacts[k + 1];
      if (b > a) { const seg = hipY.slice(a, b + 1); bounces.push(Math.max(...seg) - Math.min(...seg)); }
    }
    const bounce = bounces.length ? median(bounces) : 0, midI = contacts.length ? contacts[Math.floor(contacts.length / 2)] : 0;
    if (cad) flag("low_cadence", { value: cad, threshold: th.low_cadence_spm, span: 20, lower: true, frame: midI, cap: 0.6, global: true,
      text: `${cad.toFixed(0)} steps/min (many runners do well at 165-180)` });
    flag("vertical_bounce", { value: bounce, threshold: th.vertical_osc_frac, span: 0.05, frame: midI, cap: 0.7, global: true,
      text: `hips bounce ${(bounce * 100).toFixed(1)}% of body height each step` });
    out.summary = { overstride_median: r3(median(out.measures.map((r) => r.ankle_ahead))), bounce: r3(bounce) };
    if (cad) Object.assign(out.summary, { cadence_spm: cad, target_spm: [pyRound(cad * 1.05), pyRound(cad * 1.1)] });
  } },

  symmetry: { parts: ["hip", "knee", "ankle"], evaluate(seq, mv, out, th, flag) {
    for (const ev of mv.events) {
      const [anchor, sl0] = anchorOf(mv, ev), sl = sl0 || win(seq, anchor, 0.3);
      const [fl, il] = peak(seq.a("fppa_L"), sl), [fr, ir] = peak(seq.a("fppa_R"), sl);
      const diff = Math.abs(fl - fr), [worse, i] = fl > fr ? ["L", il] : ["R", ir];
      const row = { rep: ev.rep, fppa_diff: pyRound(diff, 1) };
      flag("asymmetric_knee_valgus", { value: diff, threshold: th.fppa_diff_deg, span: 10, side: worse, rep: ev.rep, frame: i,
        text: `${LR(worse)} knee angle ${diff.toFixed(0)}° more than the other` });
      if (mv.movement === "landing") {
        const dt = Math.abs(ev.contact_L - ev.contact_R) * 1000, later = ev.contact_L > ev.contact_R ? "L" : "R";
        row.contact_diff_ms = pyRound(dt);
        flag("uneven_landing_timing", { value: dt, threshold: th.contact_diff_ms, span: 60, side: later, rep: ev.rep,
          frame: ev.i_contact, cap: 0.7, text: `${LR(later)} foot lands ${dt.toFixed(0)} ms later` });
      }
      out.measures.push(row);
    }
    out.summary = { fppa_diff_max: Math.max(...out.measures.map((r) => r.fppa_diff)) };
  } },
};

export function runExpert(name, seq, mv) {
  const spec = EXPERTS[name];
  const q = spec.parts.length ? mean(spec.parts.map((p) => seq.visibility[p] || 0)) : 1;
  const out = { expert: name, applicable: true, quality: r3(q), flags: [], measures: [], n_reps: mv.events.length, summary: {} };
  if (!mv.events.length) return Object.assign(out, { applicable: false, reason: "no reps, landings or strides were found" });
  try {
    spec.evaluate(seq, mv, out, CFG.thresholds[name], makeFlagger(seq, out));
  } catch (e) {
    Object.assign(out, { applicable: false, reason: `could not measure: ${e.message}`, flags: [] });
  }
  return out;
}

// ------------------------------------------------------------------ risk coordinator
export function coordinate(expertOutputs, routing, mv, view) {
  const cc = CFG.coordinator, weights = routing.weights;
  const wvals = Object.values(weights), wmax = wvals.length ? Math.max(...wvals) : 1;
  const flags = [], occasional = [], consistencies = [], expertSev = {}, quality = {};
  for (const [name, out] of Object.entries(expertOutputs)) {
    if (!out.applicable || !(name in weights)) continue;
    quality[name] = out.quality;
    const nReps = Math.max(1, out.n_reps || 1), groups = new Map(), bySide = out.n_reps_by_side || {};
    for (const f of out.flags) {
      const k = `${f.id}|${f.side}`;
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(f);
    }
    let best = 0;
    for (const occ of groups.values()) {
      const { id, side } = occ[0];
      const reps = [...new Set(occ.map((f) => f.rep))].sort((a, b) => a - b);
      const nSide = Math.max(1, bySide[side] ?? nReps);
      const frac = occ[0].global ? 1 : Math.min(1, reps.length / nSide);
      const worst = occ.reduce((a, b) => (b.severity > a.severity ? b : a));
      const item = { id, side, expert: name, label: flagLabel(id, side), severity: r3(median(occ.map((f) => f.severity))),
        reps, n_reps: nSide, consistency: Math.round(frac * 100) / 100, value: worst.value, value_num: worst.value_num,
        t: worst.t, keyframe: worst.keyframe, frame: worst.frame ?? 0, weight: weights[name] };
      if (frac >= cc.consistency || nSide <= 1 || occ[0].global) {
        flags.push(item); consistencies.push(frac); best = Math.max(best, item.severity);
      } else occasional.push(item);
    }
    expertSev[name] = best;
  }
  const names = Object.keys(expertSev);
  let score = 1;
  for (const n of names) score *= 1 - (weights[n] / wmax) * expertSev[n];
  score = names.length ? 1 - score : 0;
  const qn = Object.keys(quality);
  const q = qn.length ? qn.reduce((s, n) => s + weights[n] * quality[n], 0) / qn.reduce((s, n) => s + weights[n], 0) : 0;
  const consistency = consistencies.length ? mean(consistencies) : 1;
  const nUnits = mv.events.length;
  const confidence = q * consistency * (nUnits < 2 ? 0.85 : 1);
  const level = score < cc.low_max ? "LOW" : score < cc.moderate_max ? "MODERATE" : "HIGH";
  flags.sort((a, b) => -(a.weight / wmax) * a.severity + (b.weight / wmax) * b.severity);
  const worst = flags[0] || null;
  const skipped = routing.skipped.map((s) => ({ expert: s.expert, label: TX.expert_labels[s.expert] || s.expert, reason: s.reason, hint: s.hint }));
  const notApplicable = Object.entries(expertOutputs).filter(([, o]) => !o.applicable)
    .map(([n, o]) => ({ expert: n, label: TX.expert_labels[n] || n, reason: o.reason || "" }));
  const metrics = {};
  for (const [n, o] of Object.entries(expertOutputs)) if (o.applicable) metrics[n] = o.summary || {};
  const sev = {};
  for (const [k, v] of Object.entries(expertSev)) sev[k] = r3(v);
  return {
    risk_level: level, score: r3(score), confidence: r3(confidence), movement: mv.movement, movement_confidence: mv.confidence,
    view, n_reps: nUnits, flags, occasional, weights, expert_severity: sev, skipped, not_applicable: notApplicable,
    next_steps: skipped.filter((s) => s.hint).map((s) => s.hint),
    worst: worst && { label: worst.label, t: worst.t, keyframe: worst.keyframe, frame: worst.frame, rep: worst.reps.length ? worst.reps[worst.reps.length - 1] : 1 },
    metrics, cadence_spm: mv.cadence_spm ?? null,
  };
}

// ------------------------------------------------------------------ pipeline
export function analyseLandmarks(lm, present, fps, aspect, { movement = null, view = null, brightness = null } = {}) {
  const quality = captureQuality(lm, present, fps, aspect, { brightness });
  if (!quality.pass) return { status: "rejected", quality };
  const seq = buildSequence(lm, present, fps, aspect, ["front", "side"].includes(view) ? view : null);
  const mv = classifyMovement(seq, movement);
  const routing = route(mv.movement, seq.view, seq.visibility);
  const experts = {};
  for (const name of Object.keys(routing.weights)) experts[name] = runExpert(name, seq, mv);
  const report = coordinate(experts, routing, mv, seq.view);
  report.view_auto = quality.view;
  report.view_ratio = r3(seq.viewRatio);
  return { status: "ok", quality, seq, movement: mv, routing, experts, report };
}

// Flagged windows around each flagged rep, as in agents/annotate.py (_flag_windows);
// landings also cover the moment of contact, where stiff-landing flags point.
export function eventCentre(ev) { return ev.i_max ?? ev.i_bottom ?? ev.i_contact ?? 0; }
export function flagWindows(res) {
  const out = [], pad = Math.trunc(0.25 * res.seq.fps), last = res.seq.T - 1;
  for (const f of res.report.flags) {
    for (const ev of res.movement.events) {
      if (!f.reps.includes(ev.rep)) continue;
      if (f.id === "overstride" && ev.foot !== f.side) continue;
      const c = eventCentre(ev), from = ev.i_contact !== undefined && ev.i_max !== undefined ? Math.min(ev.i_contact - 2, c - pad) : c - pad;
      out.push({ id: f.id, side: f.side, label: f.label, a: Math.max(0, from), b: Math.min(last, c + pad) });
    }
  }
  return out;
}
