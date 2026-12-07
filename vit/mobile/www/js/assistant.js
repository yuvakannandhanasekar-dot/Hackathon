// MoveSafe Coach: the AI assistant.
//
// 1. A built-in assistant that works instantly and offline on any phone. It
//    answers from the user's own results, history, plan and the exercise
//    library (intent matching + templates), so every number is real.
// 2. Optionally, Qwen3-0.6B running on the phone (llama.cpp in WebAssembly via
//    wllama, ~400 MB downloaded once). Qwen only rephrases the facts the
//    built-in assistant gathered; its reply is softened and checked for
//    diagnosis words, and falls back to the built-in answer if it fails.

import * as C from "./coach.js";

export const MODEL = {
  name: "Qwen3 0.6B (Q4_K_M)",
  url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
  bytes: 396705472,
};

// ------------------------------------------------------------------ intents
const FLAG_WORDS = {
  dynamic_knee_valgus: /knee.*(cav|in(ward|side)|collaps)|valgus|fppa|knock/,
  asymmetric_knee_valgus: /one knee|asymmetr|uneven knee|left.*right knee|more than the other/,
  stiff_landing: /stiff|straight (leg|knee)|land(ing)? hard/,
  limited_knee_bend: /knee bend|bend (more|enough)|absorb/,
  upright_trunk_landing: /upright/,
  lateral_trunk_lean: /trunk lean|lean(ing)? (to )?(one )?side|side.?lean|chest level/,
  pelvic_drop: /hip drop|pelvi|trendelenburg/,
  hip_shift: /hip(s)? shift|shift(ing)? (to )?(one )?side/,
  heel_lift: /heel/,
  excessive_forward_lean: /chest (fall|forward|up)|forward lean|lean(ing)? forward/,
  insufficient_depth: /depth|deep(er)?|lower|shallow|parallel/,
  overstride: /overstrid|stride|foot land.*ahead/,
  low_cadence: /cadence|step rate|steps? per min|spm|metronome/,
  vertical_bounce: /bounc|vertical osc/,
  uneven_landing_timing: /timing|one foot (first|later)|land at different/,
};
const GLOSSARY = {
  fppa: "FPPA (frontal plane projection angle) is the angle at your knee seen from the front: the line hip→knee against knee→ankle. 0° means the knee is straight over the foot. MoveSafe flags more than 10° inward as knee caving in.",
  less: "LESS (Landing Error Scoring System) is a published screening test for jump landings. MoveSafe uses its 2D checks: knee bend at first contact (aim > 30°), how much the knee bends after landing (aim > 45°) and trunk position.",
  cadence: "Cadence is your step rate in steps per minute. Raising it by 5-10% shortens your stride and usually lowers the impact on knees and shins.",
  noisy: "The risk score combines the experts with a weighted noisy-OR: risk = 1 − Π(1 − wᵢ·sᵢ). Several moderate findings add up, and one severe finding is enough on its own. Below 0.35 is LOW, below 0.60 MODERATE, else HIGH.",
};

const has = (q, re) => re.test(q);
function exerciseIn(q) {
  const lib = C.library();
  return lib.find((e) => q.includes(e.name.toLowerCase()) || q.includes(e.id.replace(/_/g, " ")))
    || lib.find((e) => e.name.toLowerCase().split(/\s+/).filter((w) => w.length > 4).some((w) => q.includes(w)) && /how|do|what|explain|show/.test(q));
}
const movementIn = (q) => (/squat/.test(q) ? "squat" : /land|jump|drop/.test(q) ? "landing" : /run|jog|stride|cadence/.test(q) ? "run" : null);
const pct = (v) => `${Math.round(v * 100)}%`;
const levelWord = { LOW: "low", MODERATE: "moderate", HIGH: "high" };

/**
 * Build the grounded answer.
 * ctx: { result (latest analysis: {report, plan, explanation, created}), sessions, plan, ticks, settings }
 * returns { text, chips, facts, intent }
 */
export function builtInAnswer(question, ctx) {
  const q = question.toLowerCase().trim(), T = C.texts();
  const r = ctx.result?.report, lang = ctx.settings?.lang || "English";
  const pain = T.pain_words.some((w) => q.includes(w));
  const out = (intent, text, chips = []) => ({ intent, text: (pain ? T.physio + "\n\n" : "") + text, chips, pain });

  if (!q || /^(hi|hello|hey|namaste|vanakkam)\b|what can you do|help me$|^help/.test(q)) {
    return out("hello", `Hi${ctx.settings?.name ? " " + ctx.settings.name : ""}! I'm your MoveSafe coach. I can explain your results, why a pattern matters, your exercise plan and how to do each exercise, and whether you're improving.` +
      (r ? ` Your latest ${T.movement_labels[r.movement].toLowerCase()} came out ${levelWord[r.risk_level]} risk.` : " Record a movement first and I'll explain the result."),
      r ? ["Why is my risk " + levelWord[r.risk_level] + "?", "What should I work on?", "Am I improving?"] : ["How do I record a good clip?", "What does MoveSafe check?"]);
  }
  for (const [k, text] of Object.entries(GLOSSARY)) {
    if ((k === "fppa" && /fppa|what is valgus|frontal plane/.test(q)) || (k === "less" && /\bless\b|landing error/.test(q))
      || (k === "cadence" && /what is cadence|cadence mean/.test(q)) || (k === "noisy" && /how .*(score|calculat|comput)|noisy/.test(q)))
      return out("glossary", text, ["Why is my risk " + (r ? levelWord[r.risk_level] : "high") + "?"]);
  }

  const ex = exerciseIn(q);
  if (ex && !has(q, /swap|replace|instead/)) {
    return out("howto", `${ex.name} — ${ex.sets} sets × ${ex.reps}.\n` + ex.how.map((s, i) => `${i + 1}. ${s}`).join("\n") +
      `\nCue: ${ex.cue}\nWhy: ${ex.why}\nEasier: ${ex.regression}\nHarder: ${ex.progression}`,
    ["What should I work on?", "Show my plan for today"]);
  }

  const flagId = Object.keys(FLAG_WORDS).find((id) => FLAG_WORDS[id].test(q));
  if (flagId && !has(q, /improv|progress|better than|compare/)) {
    const e = C.explainFlag({ id: flagId, side: "-", reps: [] }, lang);
    const seen = r?.flags.find((f) => f.id === flagId);
    const occ = r?.occasional.find((f) => f.id === flagId);
    const exs = C.library().filter((x) => x.targets.includes(flagId)).slice(0, 3);
    let text = `${e.title}: ${e.what} ${e.why}\nWhat good looks like: ${e.good}`;
    if (seen) text += `\n\nIn your latest clip: ${seen.label}, ${seen.value}, seen in ${seen.reps.length} of ${seen.n_reps} reps (severity ${pct(seen.severity)}).`;
    else if (occ) text += `\n\nIn your latest clip it showed up only occasionally (rep ${occ.reps.join(", ")}: ${occ.value}), so it isn't counted as a finding.`;
    else if (r) text += "\n\nGood news: it wasn't flagged in your latest clip.";
    if (exs.length) text += `\n\nExercises that help: ${exs.map((x) => x.name).join(", ")}.`;
    return out("flag", text, exs.length ? [`How do I do ${exs[0].name.toLowerCase()}?`, "What should I work on?"] : []);
  }

  if (has(q, /improv|progress|better|worse|compare|last (week|time)|history|trend/)) {
    const mv = movementIn(q) || r?.movement;
    const same = (ctx.sessions || []).filter((s) => !mv || s.report.movement === mv);
    if (same.length < 2) {
      return out("progress", `I found ${same.length} saved ${mv ? T.movement_labels[mv].toLowerCase() : ""} session${same.length === 1 ? "" : "s"}. Record at least two of the same movement and I'll compare them for you.`,
        ["How do I record a good clip?"]);
    }
    const cmp = C.compare(same[1], same[0]);
    const scores = same.slice(0, 6).reverse().map((s) => s.report.score.toFixed(2)).join(" → ");
    return out("progress", C.describe(cmp) + (same.length > 2 ? `\nScore trend (oldest → newest): ${scores}.` : ""), ["What should I work on?"]);
  }

  if (has(q, /plan|exercis|workout|routine|what should i|work on|fix|today|train|drill/)) {
    const plan = ctx.plan || ctx.result?.plan;
    if (!plan) return out("plan", "You don't have a plan yet. Record a squat, landing or run and I'll pick 3-4 exercises from the library for whatever we find.", ["How do I record a good clip?"]);
    const done = new Set(ctx.ticks || []);
    const lines = plan.exercises.map((c) => `${done.has(c.id) ? "✓" : "○"} ${c.name}: ${c.sets} × ${c.reps}${c.targets_flags?.length ? ` — for ${c.targets_flags.join(", ").toLowerCase()}` : ""}`);
    const left = plan.exercises.filter((c) => !done.has(c.id));
    return out("plan", `Your plan (${done.size}/${plan.exercises.length} done today):\n${lines.join("\n")}\n\n${plan.week1}`,
      left.length ? [`How do I do ${left[0].name.toLowerCase()}?`, "Why these exercises?"] : ["Am I improving?"]);
  }

  if (has(q, /record|film|camera|video|clip|angle|front|side|phone/)) {
    const hints = r?.next_steps?.length ? `\n\nTo unlock more checks: ${r.next_steps.join("; ")}.` : "";
    return out("filming", "For a good clip: prop the phone at hip height about 2-3 m away, whole body in view including feet, good light, and do 3 or more reps. Film squats and landings from the front for knee alignment, and from the side for landing softness, squat depth and running." + hints,
      ["What does MoveSafe check?"]);
  }

  if (has(q, /what does|check|how does|work|expert|moveSafe/i)) {
    return out("about", "MoveSafe tracks 33 body points with MediaPipe, measures joint angles, and works out whether you're squatting, landing or running. A router then picks the experts that can see you reliably from that camera angle: knee alignment, landing mechanics, trunk & hip, squat technique, running gait and left-right symmetry. A pattern counts only if it shows up in at least 2 of 3 reps. Everything runs on this phone, and no video is saved.",
      ["How is the score calculated?", "What is FPPA?"]);
  }

  if (r && has(q, /why|risk|score|result|high|moderate|low|mean|explain|summary/)) {
    const ex2 = C.explanation(r, lang);
    let text = `Your latest ${T.movement_labels[r.movement].toLowerCase()} (${r.view} view, ${r.n_reps} reps) scored ${r.score.toFixed(2)}: ${levelWord[r.risk_level]} risk. ${ex2.summary}`;
    if (r.flags.length) {
      text += "\n\nWhat drove it:\n" + r.flags.slice(0, 4).map((f) => `• ${f.label}: ${f.value} (in ${f.reps.length}/${f.n_reps} reps, severity ${pct(f.severity)})`).join("\n");
    }
    if (r.next_steps.length) text += `\n\nNot checked from this angle: ${r.next_steps[0]}.`;
    return out("risk", text, r.flags.length ? [`What is ${r.flags[0].label.toLowerCase().replace(/ \(.*/, "")}?`, "What should I work on?", "How is the score calculated?"] : ["Am I improving?"]);
  }

  if (has(q, /speak|voice|language|hindi|tamil|setting|dark|delete|data|privacy/)) {
    return out("app", "Open Settings (the gear on Home) to change language (English, Hindi, Tamil), voice cues, your level and equipment, the on-phone AI model, or to export or delete your data. Video is never stored: only angles, findings and scores stay on this phone.");
  }

  if (pain) {
    const seen = r?.flags.length ? `Your latest ${T.movement_labels[r.movement].toLowerCase()} showed ${r.flags.slice(0, 3).map((f) => f.label.toLowerCase()).join(", ")}. A physiotherapist may find that useful: open the result and use the share button to show them. ` : "";
    return out("pain", `${seen}Until you've been checked, skip any exercise or movement that hurts, and don't push through pain to finish a plan.`, ["What does MoveSafe check?"]);
  }

  return out("fallback", r
    ? "I'm not sure about that one. I can explain your result, a specific pattern (for example knee caving in or heel lift), your plan, how to do an exercise, or your progress."
    : "I'm not sure about that one. Record a movement first, then ask me about your result, your plan or how to improve.",
  r ? ["Why is my risk " + levelWord[r.risk_level] + "?", "What should I work on?", "Am I improving?"] : ["How do I record a good clip?"]);
}

// ------------------------------------------------------------------ on-phone Qwen (optional)
let wllama = null, loadedPromise = null;
const asset = (p) => new URL(p, import.meta.url).href;

async function getWllama() {
  if (!wllama) {
    const { Wllama } = await import("../vendor/wllama/index.js");
    wllama = new Wllama({ default: asset("../vendor/wllama/wasm/wllama.wasm") }, { allowOffline: true });
    wllama.setCompat({ wasm: asset("../vendor/wllama-compat/wasm/wllama.wasm") });
  }
  return wllama;
}

export async function modelDownloaded() {
  try {
    const w = await getWllama();
    const models = await w.modelManager.getModels();
    return models.some((m) => m.url === MODEL.url);
  } catch { return false; }
}
export const modelLoaded = () => !!wllama?.isModelLoaded?.();

export function loadModel(onProgress) {
  if (!loadedPromise) {
    loadedPromise = (async () => {
      const w = await getWllama();
      await w.loadModelFromUrl(MODEL.url, {
        n_ctx: 2048, n_batch: 256,
        default_template_kwargs: { enable_thinking: false },
        progressCallback: ({ loaded, total }) => onProgress?.(loaded / (total || MODEL.bytes)),
      });
      return w;
    })().catch((e) => { loadedPromise = null; throw e; });
  }
  return loadedPromise;
}
export async function deleteModel() {
  const w = await getWllama();
  try { await w.exit(); } catch { /* not loaded */ }
  loadedPromise = null;
  await w.cacheManager.clear();
  wllama = null;
}

const SYSTEM = "You are MoveSafe Coach, a friendly sports-movement coach inside a phone app. " +
  "Answer the athlete's question in simple words in at most 90 words, using ONLY the FACTS given. " +
  "Keep every number exactly as written. Say 'may increase the risk', never diagnose or name an injury as certain. " +
  "If the facts don't answer the question, say so and suggest recording a clip. No lists longer than 4 items.";

/**
 * Answer with Qwen, grounded on the built-in answer. Streams tokens through onToken.
 * Returns { text, source } and falls back to the built-in text when the output is unsafe.
 */
export async function llmAnswer(question, base, history, onToken, signal) {
  const w = await loadModel();
  const messages = [{ role: "system", content: SYSTEM }];
  for (const m of history.slice(-4)) messages.push({ role: m.role, content: m.text.slice(0, 400) });
  messages.push({ role: "user", content: `FACTS:\n${base.text}\n\nQUESTION: ${question}` });
  let text = "";
  await w.createChatCompletion({
    messages, stream: true, max_tokens: 220, temperature: 0.4, top_p: 0.9,
    chat_template_kwargs: { enable_thinking: false }, abortSignal: signal,
    onData: (chunk) => {
      const d = chunk?.choices?.[0]?.delta?.content || chunk?.choices?.[0]?.text || "";
      if (d) { text += d; onToken?.(text.replace(/<think>[\s\S]*?(<\/think>|$)/g, "").trimStart()); }
    },
  });
  text = text.replace(/<think>[\s\S]*?(<\/think>|$)/g, "").trim();
  if (!text || C.hasBanned(text) || text.length > 1400) return { text: base.text, source: "built-in" };
  text = C.soften(text);
  if (base.pain && !/physio|doctor/i.test(text)) text = C.texts().physio + "\n\n" + text;
  return { text, source: "qwen" };
}
