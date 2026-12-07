// Coach tab: chat with the MoveSafe assistant (built-in, optionally Qwen on the phone).
import * as A from "./assistant.js";
import * as Store from "./store.js";
import { S, registerTab, go } from "./nav.js";
import { $, esc, icon, sheet, toast, vibrate, speak, confirmSheet } from "./ui.js";

let msgs = null, busy = false, abort = null;

function context() {
  return { result: S.current || S.sessions[0] || null, sessions: S.sessions, plan: Store.activePlan(), ticks: Store.ticks(), settings: S.settings };
}
const fmt = (t) => esc(t).replace(/\n/g, "<br>").replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");

registerTab("coach", (view, opts = {}) => {
  msgs = msgs || Store.chatLog();
  const useLlm = S.settings.llm;
  view.innerHTML = `
    <div class="chat">
      <header class="top"><div><p class="eyebrow">AI coach</p><h1>Ask me anything</h1></div>
        <button class="pill ${useLlm ? "ai" : ""}" id="brain">${icon(useLlm ? "sparkle" : "bolt")} ${useLlm ? "Qwen on phone" : "Built-in"}</button></header>
      <div class="msgs" id="msgs"></div>
      <div class="sugg" id="sugg"></div>
      <form class="composer" id="form"><input id="q" placeholder="Ask about your result, plan, progress…" autocomplete="off" enterkeyhint="send">
        <button class="send" aria-label="Send">${icon("send")}</button></form>
    </div>`;
  const box = $("#msgs", view);
  const render = () => {
    box.innerHTML = (msgs.length ? "" : `<div class="hello">${icon("sparkle", "big")}<p>I know your results, your plan and the exercise library. Everything stays on this phone.</p></div>`) +
      msgs.map((m, i) => `<div class="msg ${m.role}"><div class="bubble">${fmt(m.text)}</div>${m.role === "assistant" ? `<div class="meta">${m.source === "qwen" ? "Qwen3 · on device" : "built-in"} <button data-say="${i}" aria-label="Read aloud">🔊</button></div>` : ""}</div>`).join("");
    box.querySelectorAll("[data-say]").forEach((b) => b.onclick = () => speak(msgs[+b.dataset.say].text, "English"));
    box.scrollTop = box.scrollHeight;
  };
  const chips = (list) => {
    $("#sugg", view).innerHTML = list.map((c) => `<button class="chip-btn">${esc(c)}</button>`).join("");
    $("#sugg", view).querySelectorAll("button").forEach((b) => b.onclick = () => ask(b.textContent));
  };
  async function ask(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true; vibrate(10);
    $("#q", view).value = "";
    msgs.push({ role: "user", text });
    const base = A.builtInAnswer(text, context());
    const reply = { role: "assistant", text: "", source: "built-in" };
    msgs.push(reply);
    render();
    const bubble = () => box.lastElementChild.querySelector(".bubble");
    bubble().innerHTML = `<span class="typing"><i></i><i></i><i></i></span>`;
    chips([]);
    if (S.settings.llm) {
      try {
        if (!A.modelLoaded()) bubble().innerHTML = `<span class="typing"><i></i><i></i><i></i></span> <small>waking Qwen up…</small>`;
        abort = new AbortController();
        const out = await A.llmAnswer(text, base, msgs.slice(0, -2), (partial) => { bubble().innerHTML = fmt(partial) + "▍"; box.scrollTop = box.scrollHeight; }, abort.signal);
        Object.assign(reply, out);
      } catch (e) {
        console.warn("Qwen failed, using built-in", e);
        Object.assign(reply, { text: base.text, source: "built-in" });
      }
    } else {
      await new Promise((r) => setTimeout(r, 350));        // feels less abrupt
      await typeOut(bubble(), base.text);
      Object.assign(reply, { text: base.text, source: "built-in" });
    }
    Store.saveChat(msgs);
    busy = false;
    render();
    chips(base.chips.length ? base.chips : defaultChips());
  }
  async function typeOut(el, text) {
    const words = text.split(/(\s+)/);
    let out = "";
    for (let i = 0; i < words.length; i += 3) {
      out += words.slice(i, i + 3).join("");
      el.innerHTML = fmt(out); box.scrollTop = box.scrollHeight;
      await new Promise((r) => setTimeout(r, 12));
    }
  }
  const defaultChips = () => {
    const r = context().result?.report;
    return r ? [`Why is my risk ${r.risk_level.toLowerCase()}?`, "What should I work on?", "Am I improving?", "How is the score calculated?"]
      : ["What does MoveSafe check?", "How do I record a good clip?", "What is FPPA?"];
  };
  $("#form", view).onsubmit = (e) => { e.preventDefault(); ask($("#q", view).value); };
  $("#brain", view).onclick = () => modelSheet(() => go("coach"));
  render();
  chips(defaultChips());
  if (opts.ask) ask(opts.ask);
});

// -------------------------------------------------------------- model management
export async function modelSheet(onChange) {
  const has = await A.modelDownloaded();
  const mem = navigator.deviceMemory;
  const sh = sheet(`
    <h3>${icon("sparkle")} On-phone AI (optional)</h3>
    <p class="muted">The built-in coach answers instantly on any phone. Turn on <b>${A.MODEL.name}</b> for more natural, conversational answers. It runs entirely on this phone, still using only your own results.</p>
    <div class="card"><div class="row between"><span>Download</span><b>${Math.round(A.MODEL.bytes / 1e6)} MB, once</b></div>
      <div class="row between"><span>Works best with</span><b>4 GB RAM or more${mem ? ` (this phone: ~${mem} GB)` : ""}</b></div>
      <div class="row between"><span>Status</span><b id="mst">${has ? (A.modelLoaded() ? "Loaded" : "Downloaded") : "Not downloaded"}</b></div>
      <div class="pbar" id="mbarw" hidden><i id="mbar"></i></div></div>
    ${mem && mem < 4 ? `<p class="note warnl">This phone may be short on memory for the model; the built-in coach is the safer choice.</p>` : ""}
    <div class="row end">
      ${has ? `<button class="btn ghost danger-text" id="mdel">${icon("trash")} Delete model</button>` : ""}
      ${S.settings.llm ? `<button class="btn ghost" id="moff">Use built-in</button>` : `<button class="btn primary" id="mon">${has ? "Turn on" : `${icon("download")} Download & turn on`}</button>`}
    </div>`);
  $("#mon", sh.el)?.addEventListener("click", async (e) => {
    e.target.disabled = true;
    $("#mbarw", sh.el).hidden = false;
    $("#mst", sh.el).textContent = has ? "Loading…" : "Downloading…";
    try {
      await A.loadModel((p) => { $("#mbar", sh.el).style.width = `${(p * 100).toFixed(1)}%`; $("#mst", sh.el).textContent = `${has ? "Loading" : "Downloading"} ${(p * 100).toFixed(0)}%`; });
      S.settings = Store.saveSettings({ llm: true });
      toast("Qwen is ready on your phone ✨");
      sh.close(); onChange?.();
    } catch (err) {
      console.error(err);
      $("#mst", sh.el).textContent = "Failed";
      toast(`Couldn't load the model: ${err.message || err}. The built-in coach still works.`, 5000);
      e.target.disabled = false;
    }
  });
  $("#moff", sh.el)?.addEventListener("click", () => { S.settings = Store.saveSettings({ llm: false }); sh.close(); onChange?.(); });
  $("#mdel", sh.el)?.addEventListener("click", async () => {
    if (!await confirmSheet("Delete the AI model?", `This frees about ${Math.round(A.MODEL.bytes / 1e6)} MB. You can download it again later.`, "Delete", true)) return;
    await A.deleteModel();
    S.settings = Store.saveSettings({ llm: false });
    toast("Model deleted"); sh.close(); onChange?.();
  });
}

export function clearChat() { msgs = []; Store.saveChat([]); }
