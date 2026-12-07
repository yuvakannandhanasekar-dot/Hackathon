// Explanations, exercise plans and progress comparison: port of
// agents/templates.py, exercise_planner.py (rule plan + validator),
// coach_explainer.py (soften / banned words) and progress_agent.py (compare).

let TX = null, LIB = [];
export function setCoachData(texts, exercises) { TX = texts; LIB = exercises.exercises; }
export const library = () => LIB;
export const byId = () => Object.fromEntries(LIB.map((e) => [e.id, e]));
export const texts = () => TX;

const langKey = (lang) => (TX.text[lang] ? lang : "English");

export function explainFlag(flag, lang = "English") {
  const lk = langKey(lang), f = TX.flags[flag.id] || {};
  const [title, what, why, good] = f[lk] || f.English || [flag.label || flag.id, "", "", ""];
  const side = TX.side[lk][flag.side || "-"] || "";
  return { id: flag.id, side: flag.side || "-", title: side ? `${title} (${side})` : title,
    what, why, good, text: [what, why, good].filter(Boolean).join(" "),
    evidence: `${TX.text[lk].seen}: ${(flag.reps || []).join(", ")} - ${flag.value || ""}` };
}

export function explanation(report, lang = "English", pain = false) {
  const lk = langKey(lang), items = (report.flags || []).map((f) => explainFlag(f, lk));
  let summary = TX.text[lk].summary[report.risk_level || "LOW"];
  if (!items.length) summary = `${TX.text[lk].none} ${summary}`;
  return { summary, items, pain_note: pain ? TX.text[lk].pain : null, disclaimer: TX.text[lk].disclaimer, language: lk };
}

// -------------------------------------------------------------- wording guard for any generated text
const CERTAIN = /\b(?:will |does |can |could )?(?<!may )(?:increases?|raises?|causes?|leads? to|results? in)\s+(?:the\s+|your\s+|a\s+)?(risk|injur)/gi;
export function soften(text) {
  const out = text.replace(CERTAIN, (_, w) => (w.toLowerCase() === "risk" ? "may increase the risk" : "may increase the chance of injur"));
  return /^[A-Z]/.test(text) ? out.charAt(0).toUpperCase() + out.slice(1) : out;
}
export const hasBanned = (text) => TX.banned.some((b) => text.toLowerCase().includes(b));

// -------------------------------------------------------------- exercise plan
const equipmentOk = (ex, equipment) => !equipment || ex.equipment.some((e) => equipment.has(e) || TX.always_available.includes(e));

export function card(ex, flags) {
  return { id: ex.id, name: ex.name, sets: ex.sets, reps: ex.reps, cue: ex.cue, why: ex.why, how: ex.how,
    equipment: ex.equipment, regression: ex.regression, progression: ex.progression,
    targets_flags: flags.filter((f) => ex.targets.includes(f.id)).map((f) => f.label) };
}
export function schedule(cards) {
  return {
    week1: "3 sessions this week (e.g. Mon/Wed/Fri), about 15 minutes: " + cards.map((c) => `${c.name} ${c.sets} x ${c.reps}`).join("; ") + ".",
    week2: "3-4 sessions: " + cards.map((c) => `${c.name}: ${c.progression}`).join("; ") + " Then re-test with MoveSafe.",
  };
}

export function rulePlan(report, level = "beginner", equipment = null) {
  const flags = report.flags || [], flagIds = flags.map((f) => f.id), chosen = [];
  if (flagIds.length) {
    const fset = new Set(flagIds);
    const cands = (fid) => {
      const pool = LIB.filter((e) => e.targets.includes(fid) && equipmentOk(e, equipment));
      const lvl = pool.filter((e) => e.levels.includes(level));
      return (lvl.length ? lvl : pool).map((e, i) => [e, i])
        .sort((a, b) => b[0].targets.filter((t) => fset.has(t)).length - a[0].targets.filter((t) => fset.has(t)).length || a[1] - b[1])
        .map(([e]) => e);
    };
    const queues = new Map([...new Set(flagIds)].map((fid) => [fid, cands(fid)]));
    while (chosen.length < 4 && [...queues.values()].some((q) => q.length)) {
      for (const q of queues.values()) {
        while (q.length && chosen.includes(q[0])) q.shift();
        if (q.length && chosen.length < 4) chosen.push(q.shift());
      }
    }
    if (chosen.length < 3) {
      for (const id of TX.maintenance[report.movement || "squat"] || []) {
        const e = LIB.find((x) => x.id === id);
        if (e && !chosen.includes(e) && chosen.length < 3) chosen.push(e);
      }
    }
  } else {
    for (const id of TX.maintenance[report.movement || "squat"] || TX.maintenance.squat) {
      const e = LIB.find((x) => x.id === id);
      if (e && chosen.length < 3) chosen.push(e);
    }
  }
  const cards = chosen.map((e) => card(e, flags));
  return { exercises: cards, ...schedule(cards), source: "rules", level };
}

export function validatePlan(plan, flagIds) {
  const lib = byId(), items = plan?.exercises, problems = [];
  if (!Array.isArray(items) || items.length < 3 || items.length > 4) return ["plan must contain 3-4 exercises"];
  const ids = items.map((it) => it?.id);
  if (new Set(ids).size !== ids.length) problems.push("duplicate exercises");
  for (const i of ids) if (!lib[i]) problems.push(`unknown exercise id: ${i}`);
  if (flagIds.size) {
    for (const i of ids) if (lib[i] && !lib[i].targets.some((t) => flagIds.has(t))) problems.push(`${i} does not target any detected flag`);
    if (!ids.some((i) => lib[i] && lib[i].targets.some((t) => flagIds.has(t)))) problems.push("plan does not cover the detected flags");
  }
  return problems;
}

// Alternatives for "swap": library exercises that target the same detected patterns.
export function swapOptions(plan, cardId, report, equipment = null) {
  const lib = byId(), cur = lib[cardId], inPlan = new Set(plan.exercises.map((c) => c.id));
  const flagIds = new Set((report.flags || []).map((f) => f.id));
  const want = flagIds.size ? cur.targets.filter((t) => flagIds.has(t)) : cur.targets;
  return LIB.filter((e) => !inPlan.has(e.id) && e.targets.some((t) => want.includes(t)) && equipmentOk(e, equipment));
}

// -------------------------------------------------------------- progress
export function flattenMetrics(metrics) {
  const out = {};
  for (const ex of Object.values(metrics || {})) for (const [k, v] of Object.entries(ex)) if (TX.metric_labels[k] && typeof v === "number") out[k] = v;
  return out;
}

export function compare(a, b) {
  const key = (f) => `${f.id}|${f.side}`;
  const fa = new Map(a.report.flags.map((f) => [key(f), f])), fb = new Map(b.report.flags.map((f) => [key(f), f]));
  const ma = flattenMetrics(a.report.metrics), mb = flattenMetrics(b.report.metrics), metrics = [];
  for (const k of Object.keys(ma)) {
    if (!(k in mb)) continue;
    const [label, unit, better] = TX.metric_labels[k], delta = mb[k] - ma[k];
    const improved = better === "lower" ? delta < 0 : delta > 0;
    metrics.push({ metric: k, label, unit, before: ma[k], after: mb[k], improved: improved && Math.abs(delta) > 1e-6 });
  }
  return {
    older: a, newer: b, score_change: Math.round((b.report.score - a.report.score) * 1000) / 1000,
    resolved: [...fa.keys()].filter((k) => !fb.has(k)).map((k) => fa.get(k).label),
    added: [...fb.keys()].filter((k) => !fa.has(k)).map((k) => fb.get(k).label),
    persisting: [...fb.keys()].filter((k) => fa.has(k)).map((k) => ({ label: fb.get(k).label, before: fa.get(k).severity, after: fb.get(k).severity })),
    metrics: metrics.sort((x, y) => x.label.localeCompare(y.label)),
  };
}

export const fmtMetric = (m, v) => (m.unit === "°" || m.unit === " spm" ? `${v.toFixed(0)}${m.unit}` : v.toFixed(2));

export function describe(cmp) {
  const o = cmp.older, n = cmp.newer, d = (s) => new Date(s.created).toLocaleDateString();
  const lines = [`Comparing ${d(o)} with ${d(n)}: risk ${o.report.risk_level} ${o.report.score.toFixed(2)} → ${n.report.risk_level} ${n.report.score.toFixed(2)}.`];
  if (cmp.score_change < -0.05) lines.push("Overall, that is an improvement. Well done!");
  else if (cmp.score_change > 0.05) lines.push("The risk score went up, so keep practising the plan and film again with good light.");
  else lines.push("The overall score is about the same.");
  for (const m of cmp.metrics) if (Math.abs(m.after - m.before) > 1e-6)
    lines.push(`• ${m.label[0].toUpperCase() + m.label.slice(1)}: ${fmtMetric(m, m.before)} → ${fmtMetric(m, m.after)} (${m.improved ? "better" : "worse"})`);
  if (cmp.resolved.length) lines.push("Fixed: " + cmp.resolved.join(", ") + ".");
  if (cmp.added.length) lines.push("New: " + cmp.added.join(", ") + ".");
  return lines.join("\n");
}
