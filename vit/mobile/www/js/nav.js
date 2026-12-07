// Shared state, tab navigation and the full-screen screen stack.
import { closeTopSheet } from "./ui.js";

export const S = {
  settings: null,
  sessions: [],
  current: null,       // the result shown on the Results screen
  tab: "home",
};

const tabs = {};             // name -> render(container)
export function registerTab(name, render) { tabs[name] = render; }

export function go(name, opts = {}) {
  while (stack.length) popScreen(true);
  S.tab = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  const view = document.getElementById("view");
  view.classList.remove("enter");
  void view.offsetWidth;
  view.classList.add("enter");
  view.scrollTop = 0;
  tabs[name](view, opts);
}
export const refresh = () => tabs[S.tab](document.getElementById("view"), {});

// Screens (result, recorder, live coach) cover the tabs and stack.
const stack = [];
export function openScreen(render, { cls = "", onClose } = {}) {
  const el = document.createElement("section");
  el.className = `screen ${cls}`;
  document.getElementById("screens").appendChild(el);
  const entry = { el, onClose };
  stack.push(entry);
  render(el, () => popScreen());
  requestAnimationFrame(() => el.classList.add("on"));
  return el;
}
export function popScreen(instant = false) {
  const s = stack.pop();
  if (!s) return false;
  s.onClose?.();
  if (instant) s.el.remove();
  else { s.el.classList.remove("on"); setTimeout(() => s.el.remove(), 260); }
  return true;
}
export const screenDepth = () => stack.length;

// Android back button: sheet -> screen -> home tab -> leave app.
window.msBack = () => {
  if (closeTopSheet()) return true;
  if (popScreen()) return true;
  if (S.tab !== "home") { go("home"); return true; }
  return false;
};
