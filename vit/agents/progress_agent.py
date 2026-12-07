"""Agent 14 - Progress & Q&A (Qwen3 + tools).

Answers questions like "Is my landing better than last week?" using only tool
results over the SQLite history (get_sessions, compare_flags). Without Qwen, a
rule-based comparison of the two latest matching sessions answers instead.
Any mention of pain triggers advice to see a physiotherapist.
"""
from __future__ import annotations

import json
import re

from . import llm
from .base import BaseAgent, FLAG_LABELS, MOVEMENT_LABELS
from storage import db

METRIC_LABELS = {
    "fppa_L_max": ("left knee inward angle (FPPA)", "°", "lower"),
    "fppa_R_max": ("right knee inward angle (FPPA)", "°", "lower"),
    "knee_ankle_ratio_min": ("knee:ankle width ratio", "", "higher"),
    "knee_flex_ic_min": ("knee bend at landing contact", "°", "higher"),
    "knee_disp_min": ("knee bend after landing", "°", "higher"),
    "trunk_lean_max": ("sideways trunk lean", "°", "lower"),
    "pelvic_drop_max": ("hip drop", "°", "lower"),
    "heel_rise_max": ("heel rise (share of height)", "", "lower"),
    "depth_min": ("squat depth (knee bend)", "°", "higher"),
    "fppa_diff_max": ("left-right knee difference", "°", "lower"),
    "overstride_median": ("foot landing ahead of hips (share of leg)", "", "lower"),
    "cadence_spm": ("step rate", " spm", "higher"),
    "bounce": ("vertical bounce (share of height)", "", "lower"),
}

PAIN_WORDS = ("pain", "hurt", "sore", "ache", "injur", "दर्द", "வலி")
PHYSIO = ("You mentioned pain. MoveSafe can't assess injuries: please see a physiotherapist or doctor "
          "before continuing the exercises.")


def detect_movement(question: str) -> str | None:
    q = question.lower()
    if "squat" in q:
        return "squat"
    if any(w in q for w in ("land", "jump", "drop")):
        return "landing"
    if any(w in q for w in ("run", "stride", "cadence", "jog")):
        return "run"
    return None


def flatten_metrics(metrics: dict) -> dict[str, float]:
    out = {}
    for expert in (metrics or {}).values():
        for k, v in expert.items():
            if k in METRIC_LABELS and isinstance(v, (int, float)):
                out[k] = float(v)
    return out


def compare(a: dict, b: dict) -> dict:
    """Compare session a (older) with session b (newer)."""
    fa = {(f["flag_id"], f["side"]): f for f in a["flags"]}
    fb = {(f["flag_id"], f["side"]): f for f in b["flags"]}
    ma, mb = flatten_metrics(a.get("metrics", {})), flatten_metrics(b.get("metrics", {}))
    metrics = []
    for k in ma.keys() & mb.keys():
        label, unit, better = METRIC_LABELS[k]
        delta = mb[k] - ma[k]
        improved = (delta < 0) if better == "lower" else (delta > 0)
        metrics.append({"metric": k, "label": label, "before": round(ma[k], 3), "after": round(mb[k], 3),
                        "unit": unit, "improved": bool(improved and abs(delta) > 1e-6)})
    return {
        "older": {"id": a["id"], "date": a["created_at"], "risk_level": a["risk_level"], "score": a["score"]},
        "newer": {"id": b["id"], "date": b["created_at"], "risk_level": b["risk_level"], "score": b["score"]},
        "score_change": round((b["score"] or 0) - (a["score"] or 0), 3),
        "resolved_flags": [fa[k]["label"] for k in fa.keys() - fb.keys()],
        "new_flags": [fb[k]["label"] for k in fb.keys() - fa.keys()],
        "persisting_flags": [{"label": fb[k]["label"], "severity_before": fa[k]["severity"],
                              "severity_after": fb[k]["severity"]} for k in fa.keys() & fb.keys()],
        "metrics": sorted(metrics, key=lambda m: m["label"]),
    }


def describe(cmp: dict) -> str:
    o, n = cmp["older"], cmp["newer"]
    lines = [f"Comparing session #{o['id']} ({o['date'][:10]}) with #{n['id']} ({n['date'][:10]}): "
             f"risk {o['risk_level']} {o['score']:.2f} → {n['risk_level']} {n['score']:.2f}."]
    if cmp["score_change"] < -0.05:
        lines.append("Overall, that is an improvement. Well done!")
    elif cmp["score_change"] > 0.05:
        lines.append("The risk score went up, so keep practising the plan and film again with good light.")
    else:
        lines.append("The overall score is about the same.")
    for m in cmp["metrics"]:
        if abs(m["after"] - m["before"]) > 1e-6:
            fmt = (lambda v: f"{v:.0f}{m['unit']}") if m["unit"] in ("°", " spm") else (lambda v: f"{v:.2f}")
            lines.append(f"- {m['label'][0].upper() + m['label'][1:]}: {fmt(m['before'])} → {fmt(m['after'])}"
                         f" ({'better' if m['improved'] else 'worse'})")
    if cmp["resolved_flags"]:
        lines.append("Fixed: " + ", ".join(cmp["resolved_flags"]) + ".")
    if cmp["new_flags"]:
        lines.append("New: " + ", ".join(cmp["new_flags"]) + ".")
    return "\n\n".join(lines)


SYSTEM = ("You answer an athlete's questions about their MoveSafe screening history. "
          "Always call the tools to get data, and answer ONLY from tool results, citing the numbers "
          "with units and dates. If there is not enough data, say so and suggest recording another session. "
          "Keep answers under 120 words, friendly and simple. Never diagnose. "
          "If the user mentions pain, advise seeing a physiotherapist.")


class ProgressAgent(BaseAgent):
    name = "progress_agent"

    def run(self, user: str, question: str, lang: str = "English") -> dict:
        pain = any(w in question.lower() for w in PAIN_WORDS)
        fallback = self.rule_answer(user, question)
        if pain:
            fallback["answer"] = PHYSIO + "\n\n" + fallback["answer"]
        if not llm.available_model(self.config) or not db.list_sessions(user, limit=1):
            return fallback

        def get_sessions(movement: str = "", limit: int = 10) -> list:
            """List the user's past screening sessions, newest first.

            Args:
                movement: squat, landing or run; empty for all movements
                limit: maximum number of sessions
            """
            rows = db.list_sessions(user, movement or None, int(limit or 10))
            return [{"id": r["id"], "date": r["created_at"], "movement": r["movement"], "view": r["view"],
                     "risk_level": r["risk_level"], "score": r["score"],
                     "flags": [f["label"] for f in r["flags"]],
                     "metrics": {METRIC_LABELS[k][0]: v for k, v in flatten_metrics(r.get("metrics", {})).items()}}
                    for r in rows]

        def compare_flags(session_a: int, session_b: int) -> dict:
            """Compare two sessions by id: flags fixed, new or persisting and metric changes.

            Args:
                session_a: id of the older session
                session_b: id of the newer session
            """
            a, b = db.get_session(int(session_a)), db.get_session(int(session_b))
            if not a or not b or a["user"] != user or b["user"] != user:
                return {"error": "session not found"}
            return compare(a, b)

        tools = {"get_sessions": get_sessions, "compare_flags": compare_flags}
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"(Answer in {lang}.) {question}"}]
        try:
            for _ in range(4):
                r = llm.chat(messages, tools=list(tools.values()), cfg=self.config)
                if not r["tool_calls"]:
                    answer = r["content"].strip()
                    if not answer:
                        break
                    if pain and "physio" not in answer.lower():
                        answer = PHYSIO + "\n\n" + answer
                    return {"answer": answer, "source": f"qwen ({r['model']})", "data": fallback.get("data")}
                messages.append({"role": "assistant", "content": r["content"],
                                 "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                                for c in r["tool_calls"]]})
                for c in r["tool_calls"]:
                    fn = tools.get(c["name"])
                    try:
                        res = fn(**c["arguments"]) if fn else {"error": "unknown tool"}
                    except Exception as exc:  # bad arguments from the model
                        res = {"error": str(exc)}
                    messages.append({"role": "tool", "content": json.dumps(res, default=str),
                                     "tool_name": c["name"]})
        except Exception as exc:
            fallback["note"] = f"Qwen unavailable ({exc.__class__.__name__})"
        return fallback

    @staticmethod
    def rule_answer(user: str, question: str) -> dict:
        mv = detect_movement(question)
        rows = db.list_sessions(user, mv, limit=2)
        what = MOVEMENT_LABELS.get(mv, "any movement").lower() if mv else "any movement"
        if len(rows) < 2:
            n = len(rows)
            return {"answer": f"I found {n} saved session{'s' if n != 1 else ''} for {what}. "
                              "Record at least two sessions of the same movement and I can compare them.",
                    "source": "rules", "data": None}
        newer, older = db.get_session(rows[0]["id"]), db.get_session(rows[1]["id"])
        cmp = compare(older, newer)
        return {"answer": describe(cmp), "source": "rules", "data": cmp}

    def mock_output(self, user="athlete", question="", lang="English") -> dict:
        return {"answer": "Your left knee angle on landing improved from 16° to 9° over 3 sessions.",
                "source": "mock", "data": None}


def flag_name(flag_id: str) -> str:
    return FLAG_LABELS.get(flag_id, re.sub("_", " ", flag_id))
