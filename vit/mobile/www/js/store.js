// On-device storage. Sessions (report, plan, compact landmarks for replay)
// live in IndexedDB; profile, settings and plan ticks in localStorage.
// Video is never stored.

const DB = "movesafe", STORE = "sessions";
let dbp = null;
function db() {
  if (!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  return dbp;
}
async function tx(mode, fn) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(STORE, mode), s = t.objectStore(STORE), out = fn(s);
    t.oncomplete = () => res(out?.result ?? out);
    t.onerror = () => rej(t.error);
  });
}
export const saveSession = (s) => tx("readwrite", (st) => st.put(s));
export const deleteSession = (id) => tx("readwrite", (st) => st.delete(id));
export const clearSessions = () => tx("readwrite", (st) => st.clear());
export async function listSessions() {
  const all = await tx("readonly", (st) => st.getAll());
  return all.sort((a, b) => b.created.localeCompare(a.created));
}
export const getSession = (id) => tx("readonly", (st) => st.get(id));

// Landmarks at 3 decimals, x/y/visibility only: about 60 KB for a 10 s clip.
export function packLandmarks(seq) {
  return { fps: seq.fps, aspect: seq.aspect, frameIndex: seq.frameIndex,
    lm: seq.lm.map((f) => f.map((p) => [Math.round(p[0] * 1000), Math.round(p[1] * 1000), Math.round(p[3] * 100)])) };
}
export function unpackLandmarks(pk) {
  return pk.lm.map((f) => f.map(([x, y, v]) => [x / 1000, y / 1000, 0, v / 100]));
}

// -------------------------------------------------------------- settings
const DEFAULTS = { name: "", lang: "English", level: "beginner", equipment: ["none"], age: "teen", voice: true,
  vibrate: true, accuracy: "full", pain: false, onboarded: false, llm: false, theme: "auto" };
export function settings() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("ms_settings") || "{}") }; } catch { return { ...DEFAULTS }; }
}
export function saveSettings(patch) {
  const s = { ...settings(), ...patch };
  localStorage.setItem("ms_settings", JSON.stringify(s));
  return s;
}

// Plan ticks per day: { "2026-12-07": ["glute_bridge", ...] }
const day = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const today = () => day(new Date());
export function ticks(on = today()) { try { return JSON.parse(localStorage.getItem("ms_ticks") || "{}")[on] || []; } catch { return []; } }
export function setTick(id, on) {
  const all = JSON.parse(localStorage.getItem("ms_ticks") || "{}"), d = today(), cur = new Set(all[d] || []);
  on ? cur.add(id) : cur.delete(id);
  all[d] = [...cur];
  localStorage.setItem("ms_ticks", JSON.stringify(all));
}
export function streak() {
  const all = JSON.parse(localStorage.getItem("ms_ticks") || "{}");
  let n = 0;
  const d = new Date();
  if (!(all[today()] || []).length) d.setDate(d.getDate() - 1);   // today not done yet: count up to yesterday
  for (;;) {
    const k = day(d);
    if ((all[k] || []).length) { n++; d.setDate(d.getDate() - 1); } else break;
  }
  return n;
}
export function activePlan() { try { return JSON.parse(localStorage.getItem("ms_plan") || "null"); } catch { return null; } }
export function setActivePlan(plan) { localStorage.setItem("ms_plan", JSON.stringify(plan)); }

export const chatLog = () => { try { return JSON.parse(localStorage.getItem("ms_chat") || "[]"); } catch { return []; } };
export const saveChat = (msgs) => localStorage.setItem("ms_chat", JSON.stringify(msgs.slice(-40)));

export async function exportAll() {
  return JSON.stringify({ exported: new Date().toISOString(), settings: settings(), sessions: await listSessions(),
    ticks: JSON.parse(localStorage.getItem("ms_ticks") || "{}") }, null, 1);
}
export async function wipeAll() {
  await clearSessions();
  for (const k of ["ms_settings", "ms_ticks", "ms_plan", "ms_chat"]) localStorage.removeItem(k);
}
