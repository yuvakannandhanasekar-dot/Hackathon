// UI helpers and the bridge to the Android app (falls back to web APIs in a browser).

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const icon = (name, cls = "") => `<span class="ms ${cls}" aria-hidden="true">${ICONS[name] || ""}</span>`;

// Inline SVG icons (Material Symbols outlines, simplified) so the app has no font download.
const P = (d) => `<svg viewBox="0 0 24 24" width="1em" height="1em" fill="currentColor"><path d="${d}"/></svg>`;
const ICONS = {
  home: P("M4 21V9l8-6 8 6v12h-6v-7h-4v7z"),
  scan: P("M3 7V3h4v2H5v2zm14-4h4v4h-2V5h-2zM3 17h2v2h2v2H3zm16 2v-2h2v4h-4v-2zM12 8a4 4 0 110 8 4 4 0 010-8z"),
  live: P("M17 10.5V7a1 1 0 00-1-1H4a1 1 0 00-1 1v10a1 1 0 001 1h12a1 1 0 001-1v-3.5l4 4v-11z"),
  chat: P("M4 4h16a2 2 0 012 2v10a2 2 0 01-2 2H8l-4 4V6a2 2 0 012-2zm3 6v2h2v-2zm4 0v2h2v-2zm4 0v2h2v-2z"),
  chart: P("M5 9h3v10H5zm5.5-5h3v15h-3zM16 13h3v6h-3z"),
  gear: P("M19.4 13a7.6 7.6 0 000-2l2.1-1.6-2-3.5-2.5 1a7.4 7.4 0 00-1.7-1L15 3h-4l-.4 2.9a7.4 7.4 0 00-1.7 1l-2.5-1-2 3.5L6.6 11a7.6 7.6 0 000 2l-2.1 1.6 2 3.5 2.5-1a7.4 7.4 0 001.7 1L11 21h4l.4-2.9a7.4 7.4 0 001.7-1l2.5 1 2-3.5zM13 15.5a3.5 3.5 0 110-7 3.5 3.5 0 010 7z"),
  back: P("M20 11H7.8l5.6-5.6L12 4l-8 8 8 8 1.4-1.4L7.8 13H20z"),
  camera: P("M9 3L7.2 5H4a2 2 0 00-2 2v12a2 2 0 002 2h16a2 2 0 002-2V7a2 2 0 00-2-2h-3.2L15 3zm3 15a5 5 0 110-10 5 5 0 010 10z"),
  video: P("M18 4l2 4h-3l-2-4h-2l2 4h-3l-2-4H8l2 4H7L5 4H4a2 2 0 00-2 2v12a2 2 0 002 2h16a2 2 0 002-2V4z"),
  flip: P("M20 5h-3.2L15 3H9L7.2 5H4a2 2 0 00-2 2v12a2 2 0 002 2h16a2 2 0 002-2V7a2 2 0 00-2-2zm-8 13a5 5 0 01-4.9-4H5l3-3 3 3H9.1a3 3 0 005.5 1.3l1.4 1.4A5 5 0 0112 18zm4-4l-3-3h1.9a3 3 0 00-5.5-1.3L8 8.3A5 5 0 0116.9 10H19z"),
  stop: P("M6 6h12v12H6z"),
  play: P("M8 5v14l11-7z"),
  pause: P("M6 5h4v14H6zm8 0h4v14h-4z"),
  send: P("M3 20.5v-7l9-1.5-9-1.5v-7L22 12z"),
  check: P("M9 16.2L4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4z"),
  swap: P("M16 17.01V10h-2v7.01h-3L15 21l4-3.99zM9 3L5 6.99h3V14h2V6.99h3z"),
  bolt: P("M11 21h-1l1-7H7.5c-.9 0 .2-.8.2-.8C9.3 10.4 11.6 6.4 14.6 3h1l-1 7h3.5c.5 0 .6.3.5.5C14.5 16.3 11 21 11 21z"),
  fire: P("M13.5.7s.7 2.6.7 4.7c0 2-1.3 3.6-3.3 3.6S7.4 7.4 7.4 5.4l.1-.4C5.5 7.4 4.3 10.5 4.3 14A7.7 7.7 0 0012 21.7a7.7 7.7 0 007.7-7.7c0-5.4-2.6-10.2-6.2-13.3zM11.7 19a2.8 2.8 0 01-2.8-2.7c0-1.4.9-2.4 2.4-2.7 1.5-.3 3.1-1 4-2.3.3 1.1.5 2.3.5 3.5a4.1 4.1 0 01-4.1 4.2z"),
  info: P("M11 7h2v2h-2zm0 4h2v6h-2zm1-9a10 10 0 100 20 10 10 0 000-20z"),
  sparkle: P("M12 2l2.4 6.6L21 11l-6.6 2.4L12 20l-2.4-6.6L3 11l6.6-2.4zM19 15l1 3 3 1-3 1-1 3-1-3-3-1 3-1z"),
  trash: P("M6 19a2 2 0 002 2h8a2 2 0 002-2V7H6zM19 4h-3.5l-1-1h-5l-1 1H5v2h14z"),
  download: P("M5 20h14v-2H5zM19 9h-4V3H9v6H5l7 7z"),
  close: P("M19 6.4L17.6 5 12 10.6 6.4 5 5 6.4 10.6 12 5 17.6 6.4 19 12 13.4 17.6 19 19 17.6 13.4 12z"),
  mic: P("M12 14a3 3 0 003-3V5a3 3 0 00-6 0v6a3 3 0 003 3zm5-3a5 5 0 01-10 0H5a7 7 0 006 6.9V21h2v-3.1a7 7 0 006-6.9z"),
  target: P("M12 2a10 10 0 100 20 10 10 0 000-20zm0 18a8 8 0 110-16 8 8 0 010 16zm0-14a6 6 0 100 12 6 6 0 000-12zm0 10a4 4 0 110-8 4 4 0 010 8zm0-6a2 2 0 100 4 2 2 0 000-4z"),
  chevron: P("M10 6L8.6 7.4 13.2 12l-4.6 4.6L10 18l6-6z"),
  person: P("M12 12a4 4 0 100-8 4 4 0 000 8zm0 2c-2.7 0-8 1.3-8 4v2h16v-2c0-2.7-5.3-4-8-4z"),
  timer: P("M15 1H9v2h6zm-4 13h2V8h-2zm8-6.6l1.4-1.4-1.4-1.4-1.4 1.4A9 9 0 1021 13a9 9 0 00-2-5.6zM12 20a7 7 0 110-14 7 7 0 010 14z"),
  upload: P("M5 20h14v-2H5zM9 16h6v-6h4l-7-7-7 7h4z"),
};

// -------------------------------------------------------------- Android bridge
const app = window.MoveSafeApp;
export const inApp = !!app;
const LANG_TAG = { English: "en-IN", Hindi: "hi-IN", Tamil: "ta-IN" };
export function speak(text, lang = "English") {
  if (!text) return;
  if (app?.speak) { app.speak(text, LANG_TAG[lang] || "en-IN"); return; }
  if ("speechSynthesis" in window) {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = LANG_TAG[lang] || "en-IN"; u.rate = 1.05;
    speechSynthesis.speak(u);
  }
}
export function vibrate(ms = 40) { try { app?.vibrate ? app.vibrate(ms) : navigator.vibrate?.(ms); } catch { /* ignore */ } }
export function keepAwake(on) {
  if (app?.keepScreenOn) { app.keepScreenOn(!!on); return; }
  if (on && navigator.wakeLock) navigator.wakeLock.request("screen").then((l) => { keepAwake.lock = l; }).catch(() => {});
  else keepAwake.lock?.release?.();
}
export function saveText(name, text, mime = "application/json") {
  if (app?.saveFile) { app.saveFile(name, text, mime); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
export function shareText(title, text) {
  if (app?.share) { app.share(title, text); return true; }
  if (navigator.share) { navigator.share({ title, text }).catch(() => {}); return true; }
  return false;
}

// -------------------------------------------------------------- toasts and sheets
export function toast(msg, ms = 2600) {
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg;
  document.body.appendChild(t);
  requestAnimationFrame(() => t.classList.add("on"));
  setTimeout(() => { t.classList.remove("on"); setTimeout(() => t.remove(), 300); }, ms);
}

const sheets = [];
export function sheet(html, { onClose, cls = "" } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "sheet-wrap";
  wrap.innerHTML = `<div class="sheet ${cls}" role="dialog" aria-modal="true"><div class="grab"></div>${html}</div>`;
  document.body.appendChild(wrap);
  requestAnimationFrame(() => wrap.classList.add("on"));
  const close = () => {
    const i = sheets.indexOf(close); if (i >= 0) sheets.splice(i, 1);
    wrap.classList.remove("on"); setTimeout(() => wrap.remove(), 250); onClose?.();
  };
  wrap.addEventListener("click", (e) => { if (e.target === wrap || e.target.closest("[data-close]")) close(); });
  // drag down to dismiss
  const s = wrap.querySelector(".sheet"); let y0 = null;
  s.querySelector(".grab").addEventListener("pointerdown", (e) => { y0 = e.clientY; s.setPointerCapture(e.pointerId); });
  s.addEventListener("pointermove", (e) => { if (y0 !== null) s.style.transform = `translateY(${Math.max(0, e.clientY - y0)}px)`; });
  s.addEventListener("pointerup", (e) => { if (y0 !== null) { if (e.clientY - y0 > 90) close(); else s.style.transform = ""; y0 = null; } });
  sheets.push(close);
  return { el: s, close };
}
export function closeTopSheet() { const c = sheets[sheets.length - 1]; if (c) { c(); return true; } return false; }

export function confirmSheet(title, text, okLabel = "OK", danger = false) {
  return new Promise((res) => {
    let done = false;
    const sh = sheet(`<h3>${esc(title)}</h3><p class="muted">${esc(text)}</p>
      <div class="row end"><button class="btn ghost" data-close>Cancel</button><button class="btn ${danger ? "danger" : "primary"}" data-ok>${esc(okLabel)}</button></div>`,
    { onClose: () => { if (!done) res(false); } });
    sh.el.querySelector("[data-ok]").onclick = () => { done = true; res(true); sh.close(); };
  });
}

export function fmtDate(iso) {
  const d = new Date(iso), now = new Date(), days = Math.floor((now - d) / 864e5);
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (days === 0 && d.getDate() === now.getDate()) return `Today, ${time}`;
  if (days <= 1) return `Yesterday, ${time}`;
  return d.toLocaleDateString([], { day: "numeric", month: "short" }) + `, ${time}`;
}
