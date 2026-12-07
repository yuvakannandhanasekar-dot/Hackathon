// Small SVG/canvas visuals: risk gauge, angle chart, trend chart, skeleton.
import { CONNECTIONS } from "./engine.js";

export const LEVEL_COLOR = { LOW: "var(--ok)", MODERATE: "var(--warn)", HIGH: "var(--bad)" };
const NS = "http://www.w3.org/2000/svg";

// Semicircle gauge with green / amber / red bands and an animated needle.
export function gauge(score, level, { size = 220, animate = true } = {}) {
  const w = size, h = size * 0.62, cx = w / 2, cy = h - 10, r = w / 2 - 18;
  const pt = (v, rr = r) => { const a = Math.PI * (1 - v); return [cx + rr * Math.cos(a), cy - rr * Math.sin(a)]; };
  const arc = (a, b) => { const [x1, y1] = pt(a), [x2, y2] = pt(b); return `M${x1} ${y1} A${r} ${r} 0 0 1 ${x2} ${y2}`; };
  const id = "g" + Math.random().toString(36).slice(2, 7);
  return `<svg class="gauge" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="Risk score ${score.toFixed(2)}, ${level}">
    <path d="${arc(0, 1)}" stroke="var(--track)" stroke-width="16" fill="none" stroke-linecap="round"/>
    <path d="${arc(0, 0.35)}" stroke="var(--ok)" stroke-width="16" fill="none" stroke-linecap="round" opacity=".9"/>
    <path d="${arc(0.35, 0.6)}" stroke="var(--warn)" stroke-width="16" fill="none" opacity=".9"/>
    <path d="${arc(0.6, 1)}" stroke="var(--bad)" stroke-width="16" fill="none" stroke-linecap="round" opacity=".9"/>
    <g class="needle" id="${id}" style="transform-origin:${cx}px ${cy}px;transform:rotate(${animate ? -90 : -90 + 180 * score}deg)" data-to="${-90 + 180 * score}">
      <line x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy - r + 8}" stroke="var(--ink)" stroke-width="4" stroke-linecap="round"/>
    </g>
    <circle cx="${cx}" cy="${cy}" r="9" fill="var(--ink)"/>
    <text x="${cx}" y="${cy - 28}" text-anchor="middle" class="gauge-num" data-count="${score}">${animate ? "0.00" : score.toFixed(2)}</text>
  </svg>`;
}
export function animateGauges(root) {
  root.querySelectorAll(".needle[data-to]").forEach((n) => requestAnimationFrame(() => {
    n.style.transition = "transform 1.1s cubic-bezier(.2,1.3,.4,1)";
    n.style.transform = `rotate(${n.dataset.to}deg)`;
  }));
  root.querySelectorAll("[data-count]").forEach((el) => {
    const to = +el.dataset.count, t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / 1000); el.textContent = (to * (1 - (1 - k) ** 3)).toFixed(2); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  });
}

export function miniGauge(score, level) {
  const r = 18, c = 2 * Math.PI * r;
  return `<svg class="mini" viewBox="0 0 44 44" width="44" height="44"><circle cx="22" cy="22" r="${r}" stroke="var(--track)" stroke-width="5" fill="none"/>
    <circle cx="22" cy="22" r="${r}" stroke="${LEVEL_COLOR[level]}" stroke-width="5" fill="none" stroke-linecap="round"
      stroke-dasharray="${c * score} ${c}" transform="rotate(-90 22 22)"/><text x="22" y="26" text-anchor="middle">${Math.round(score * 100)}</text></svg>`;
}

export function ring(frac, label) {
  const r = 26, c = 2 * Math.PI * r;
  return `<svg class="ring" viewBox="0 0 64 64" width="64" height="64"><circle cx="32" cy="32" r="${r}" stroke="var(--track)" stroke-width="7" fill="none"/>
    <circle class="ring-fg" cx="32" cy="32" r="${r}" stroke="var(--brand)" stroke-width="7" fill="none" stroke-linecap="round" opacity="${frac > 0 ? 1 : 0}"
      stroke-dasharray="${c * frac} ${c}" transform="rotate(-90 32 32)"/><text x="32" y="37" text-anchor="middle">${label}</text></svg>`;
}

/**
 * Interactive angle chart. Returns { el, setCursor(i) }.
 * series: number[]; threshold: number|null; windows: [{a, b}] flagged spans; fps; onScrub(i)
 */
export function lineChart({ series, threshold = null, windows = [], fps = 30, unit = "°", onScrub, height = 170 }) {
  const W = 340, H = height, pl = 34, pr = 10, pt = 10, pb = 22, n = series.length;
  let lo = Math.min(...series), hi = Math.max(...series);
  if (threshold !== null) { lo = Math.min(lo, threshold); hi = Math.max(hi, threshold); }
  const pad = (hi - lo) * 0.12 || 1; lo -= pad; hi += pad;
  const X = (i) => pl + (W - pl - pr) * i / Math.max(1, n - 1), Y = (v) => pt + (H - pt - pb) * (1 - (v - lo) / (hi - lo));
  const d = series.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const ticks = [lo + pad, (lo + hi) / 2, hi - pad];
  const dur = (n - 1) / fps, tstep = dur > 8 ? 2 : 1;
  let xt = "";
  for (let s = 0; s <= dur + 1e-6; s += tstep) xt += `<text x="${X(s * fps)}" y="${H - 6}" text-anchor="middle">${s}s</text>`;
  const fmt = (v) => (Math.abs(hi - lo) < 2 ? v.toFixed(2) : v.toFixed(0));
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "chart");
  svg.innerHTML = `
    ${windows.map((w) => `<rect x="${X(w.a)}" y="${pt}" width="${Math.max(2, X(w.b) - X(w.a))}" height="${H - pt - pb}" fill="var(--bad)" opacity=".13" rx="3"/>`).join("")}
    ${ticks.map((v) => `<line x1="${pl}" x2="${W - pr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${pl - 5}" y="${Y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join("")}
    ${xt}
    ${threshold !== null ? `<line x1="${pl}" x2="${W - pr}" y1="${Y(threshold)}" y2="${Y(threshold)}" stroke="var(--bad)" stroke-dasharray="5 4" stroke-width="1.5"/>
      <text x="${W - pr}" y="${Y(threshold) - 5}" text-anchor="end" fill="var(--bad)" class="thr">screening line ${fmt(threshold)}${unit}</text>` : ""}
    <path d="${d}" fill="none" stroke="var(--brand)" stroke-width="2.4" stroke-linejoin="round" class="draw"/>
    <g class="cursor"><line y1="${pt}" y2="${H - pb}" stroke="var(--ink)" stroke-width="1.2"/><circle r="5" fill="var(--brand)" stroke="var(--card)" stroke-width="2"/>
      <rect class="tip-bg" rx="6" height="20" fill="var(--ink)"/><text class="tip" fill="var(--card)"></text></g>
    <rect x="${pl}" y="0" width="${W - pl - pr}" height="${H}" fill="transparent" class="hit"/>`;
  const cur = svg.querySelector(".cursor"), tip = svg.querySelector(".tip"), tipBg = svg.querySelector(".tip-bg");
  const path = svg.querySelector("path.draw");
  requestAnimationFrame(() => { try { const L = path.getTotalLength(); path.style.strokeDasharray = L; path.style.strokeDashoffset = L; path.getBoundingClientRect(); path.style.transition = "stroke-dashoffset 900ms ease-out"; path.style.strokeDashoffset = 0; } catch { /* not rendered */ } });
  function setCursor(i) {
    i = Math.max(0, Math.min(n - 1, Math.round(i)));
    const x = X(i), y = Y(series[i]);
    cur.querySelector("line").setAttribute("x1", x); cur.querySelector("line").setAttribute("x2", x);
    cur.querySelector("circle").setAttribute("cx", x); cur.querySelector("circle").setAttribute("cy", y);
    tip.textContent = `${fmt(series[i])}${unit}`;
    const tw = tip.textContent.length * 7 + 12, tx = Math.min(W - pr - tw, Math.max(pl, x - tw / 2));
    tipBg.setAttribute("x", tx); tipBg.setAttribute("y", Math.max(0, y - 30)); tipBg.setAttribute("width", tw);
    tip.setAttribute("x", tx + 6); tip.setAttribute("y", Math.max(0, y - 30) + 14);
  }
  const hit = svg.querySelector(".hit");
  const toIndex = (ev) => { const b = svg.getBoundingClientRect(), x = (ev.clientX - b.left) * W / b.width; return (x - pl) / (W - pl - pr) * (n - 1); };
  let down = false;
  hit.addEventListener("pointerdown", (ev) => { down = true; hit.setPointerCapture(ev.pointerId); onScrub?.(Math.round(toIndex(ev))); });
  hit.addEventListener("pointermove", (ev) => { if (down) onScrub?.(Math.round(toIndex(ev))); });
  hit.addEventListener("pointerup", () => { down = false; });
  setCursor(0);
  return { el: svg, setCursor };
}

// Risk score over time (one line per movement).
export function trendChart(sessions) {
  const W = 340, H = 150, pl = 30, pr = 10, pt = 10, pb = 22;
  const pts = sessions.slice().reverse();
  if (pts.length < 2) return "";
  const t0 = new Date(pts[0].created).getTime(), t1 = new Date(pts[pts.length - 1].created).getTime() || t0 + 1;
  const X = (s) => pl + (W - pl - pr) * ((new Date(s.created).getTime() - t0) / Math.max(1, t1 - t0)), Y = (v) => pt + (H - pt - pb) * (1 - v);
  const colors = { squat: "var(--brand)", landing: "var(--accent)", run: "var(--violet)" };
  let lines = "";
  for (const mv of ["squat", "landing", "run"]) {
    const ss = pts.filter((s) => s.report.movement === mv);
    if (!ss.length) continue;
    lines += `<path d="${ss.map((s, i) => `${i ? "L" : "M"}${X(s)} ${Y(s.report.score)}`).join("")}" stroke="${colors[mv]}" stroke-width="2.4" fill="none"/>`;
    lines += ss.map((s) => `<circle cx="${X(s)}" cy="${Y(s.report.score)}" r="4.5" fill="${colors[mv]}" data-sid="${s.id}"/>`).join("");
  }
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">
    <rect x="${pl}" y="${Y(0.35)}" width="${W - pl - pr}" height="${Y(0) - Y(0.35)}" fill="var(--ok)" opacity=".08"/>
    <rect x="${pl}" y="${Y(0.6)}" width="${W - pl - pr}" height="${Y(0.35) - Y(0.6)}" fill="var(--warn)" opacity=".08"/>
    <rect x="${pl}" y="${Y(1)}" width="${W - pl - pr}" height="${Y(0.6) - Y(1)}" fill="var(--bad)" opacity=".08"/>
    ${[0, 0.35, 0.6, 1].map((v) => `<text x="${pl - 5}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}
    <text x="${pl}" y="${H - 6}">${new Date(t0).toLocaleDateString()}</text><text x="${W - pr}" y="${H - 6}" text-anchor="end">${new Date(t1).toLocaleDateString()}</text>
    ${lines}</svg>`;
}

// Skeleton on a canvas. lm: 33 x [x, y, z, vis] normalised to the frame (fit = drawing box in canvas px).
export function drawSkeleton(ctx, lm, { box, hot = [], labels = null, alpha = 1, color = "#2fe0b5", width = 4 } = {}) {
  if (!lm) return;
  const { x: bx, y: by, w: bw, h: bh } = box, P = (i) => [bx + lm[i][0] * bw, by + lm[i][1] * bh];
  const hotSet = new Set(hot);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineCap = "round";
  for (const [a, b] of CONNECTIONS) {
    if (lm[a][3] < 0.3 || lm[b][3] < 0.3) continue;
    const [x1, y1] = P(a), [x2, y2] = P(b);
    ctx.strokeStyle = hotSet.has(a) && hotSet.has(b) ? "#ff4d4d" : color;
    ctx.lineWidth = hotSet.has(a) && hotSet.has(b) ? width + 2 : width;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
  for (let i = 11; i < 33; i++) {
    if (lm[i][3] < 0.3 || (i > 16 && i < 23)) continue;
    const [x, y] = P(i);
    ctx.fillStyle = hotSet.has(i) ? "#ff4d4d" : "#ffffff";
    ctx.beginPath(); ctx.arc(x, y, hotSet.has(i) ? 7 : 4.5, 0, 7); ctx.fill();
  }
  const [nx, ny] = P(0);
  if (lm[0][3] > 0.3) { ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(nx, ny, Math.max(8, bh * 0.035), 0, 7); ctx.stroke(); }
  if (labels) {
    ctx.font = "600 13px system-ui, sans-serif";
    for (const { i, text, bad } of labels) {
      const [x, y] = P(i), tw = ctx.measureText(text).width + 10;
      ctx.fillStyle = bad ? "rgba(214,69,69,.92)" : "rgba(15,23,30,.78)";
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x + 10, y - 11, tw, 22, 6) : ctx.rect(x + 10, y - 11, tw, 22); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.fillText(text, x + 15, y + 5);
    }
  }
  ctx.restore();
}

// Fit content of size (cw x ch) inside (W x H), like object-fit: contain.
export function contain(W, H, cw, ch) {
  const s = Math.min(W / cw, H / ch), w = cw * s, h = ch * s;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}
export function cover(W, H, cw, ch) {
  const s = Math.max(W / cw, H / ch), w = cw * s, h = ch * s;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}
