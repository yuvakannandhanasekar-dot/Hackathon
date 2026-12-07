"""Agent 13 - Corrective Exercise Planner (Qwen3 + library).

Qwen retrieves candidates through tool calling (``find_exercises``) and
returns a JSON plan. ``validate_plan`` rejects any plan that uses an exercise
ID not in data/exercises.json, does not target a detected flag, or has the
wrong size; the rule-based planner is used instead. So the AI can only choose
from vetted exercises: it cannot invent unsafe advice.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from . import llm
from .base import ROOT, BaseAgent

LIBRARY_PATH = ROOT / "data" / "exercises.json"
ALWAYS_AVAILABLE = {"none", "wall", "chair", "stick"}

# Fallback "maintenance" picks when no flag is raised (FIFA 11+ style basics).
MAINTENANCE = {
    "squat": ["glute_bridge", "lateral_band_walk", "single_leg_balance", "side_plank"],
    "landing": ["drop_landing_drill", "single_leg_balance", "lateral_band_walk", "side_plank"],
    "run": ["a_skip", "single_leg_balance", "side_plank", "calf_stretch"],
}


@functools.lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> tuple:
    with open(path, encoding="utf-8") as fh:
        return tuple(json.load(fh)["exercises"])


def library(path: Path = LIBRARY_PATH) -> list[dict]:
    return list(_load(str(path), path.stat().st_mtime))


def by_id() -> dict[str, dict]:
    return {e["id"]: e for e in library()}


def _equipment_ok(ex: dict, equipment: set[str] | None) -> bool:
    if equipment is None:
        return True
    have = equipment | ALWAYS_AVAILABLE
    return any(e in have for e in ex["equipment"])


def find_exercises(flag_id: str, level: str = "beginner") -> list:
    """Return library exercises that target a movement flag.

    Args:
        flag_id: the flag id from the risk report, e.g. dynamic_knee_valgus
        level: beginner or intermediate
    """
    return [{"id": e["id"], "name": e["name"], "targets": e["targets"], "equipment": e["equipment"],
             "sets": e["sets"], "reps": e["reps"], "cue": e["cue"]}
            for e in library() if flag_id in e["targets"] and level in e["levels"]]


def validate_plan(plan: dict, flag_ids: set[str], lib: dict[str, dict] | None = None) -> list[str]:
    """Return a list of problems; an empty list means the plan is valid."""
    lib = lib or by_id()
    problems = []
    items = plan.get("exercises") if isinstance(plan, dict) else None
    if not isinstance(items, list) or not 3 <= len(items) <= 4:
        return ["plan must contain 3-4 exercises"]
    ids = [it.get("id") if isinstance(it, dict) else None for it in items]
    if len(set(ids)) != len(ids):
        problems.append("duplicate exercises")
    for i in ids:
        if i not in lib:
            problems.append(f"unknown exercise id: {i}")
    if flag_ids:
        for i in ids:
            if i in lib and not set(lib[i]["targets"]) & flag_ids:
                problems.append(f"{i} does not target any detected flag")
        covered = {t for i in ids if i in lib for t in lib[i]["targets"]}
        if not covered & flag_ids:
            problems.append("plan does not cover the detected flags")
    return problems


def _card(ex: dict, flags: list[dict], sets=None, reps=None, cue=None, why=None) -> dict:
    hit = [f["label"] for f in flags if f["id"] in ex["targets"]]
    return {"id": ex["id"], "name": ex["name"], "sets": sets or ex["sets"], "reps": reps or ex["reps"],
            "cue": cue or ex["cue"], "why": why or ex["why"], "how": ex["how"],
            "equipment": ex["equipment"], "regression": ex["regression"], "progression": ex["progression"],
            "targets_flags": hit}


def _schedule(cards: list[dict]) -> dict:
    return {
        "week1": "3 sessions this week (e.g. Mon/Wed/Fri), about 15 minutes: "
                 + "; ".join(f"{c['name']} {c['sets']} x {c['reps']}" for c in cards) + ".",
        "week2": "3-4 sessions: " + "; ".join(f"{c['name']}: {c['progression']}" for c in cards)
                 + " Then re-test with MoveSafe.",
    }


def rule_plan(report: dict, level: str = "beginner", equipment: set[str] | None = None) -> dict:
    """Deterministic plan: best-covering library exercises, round-robin over flags."""
    lib = library()
    flags = report.get("flags", [])
    flag_ids = [f["id"] for f in flags]
    chosen: list[dict] = []
    if flag_ids:
        def cands(fid):
            pool = [e for e in lib if fid in e["targets"] and _equipment_ok(e, equipment)]
            lvl = [e for e in pool if level in e["levels"]] or pool
            return sorted(lvl, key=lambda e: -len(set(e["targets"]) & set(flag_ids)))
        queues = {fid: cands(fid) for fid in dict.fromkeys(flag_ids)}
        while len(chosen) < 4 and any(queues.values()):
            for fid in list(queues):
                while queues[fid] and queues[fid][0] in chosen:
                    queues[fid].pop(0)
                if queues[fid] and len(chosen) < 4:
                    chosen.append(queues[fid].pop(0))
        if len(chosen) < 3:   # top up with general exercises for the movement
            for i in MAINTENANCE.get(report.get("movement", "squat"), []):
                e = next(x for x in lib if x["id"] == i)
                if e not in chosen and len(chosen) < 3:
                    chosen.append(e)
    else:
        ids = MAINTENANCE.get(report.get("movement", "squat"), MAINTENANCE["squat"])
        chosen = [e for i in ids for e in lib if e["id"] == i][:3]
    cards = [_card(e, flags) for e in chosen]
    return {"exercises": cards, **_schedule(cards), "source": "rules", "level": level}


PLANNER_PROMPT = (
    "You are a sports physiotherapy assistant building a corrective exercise plan. "
    "Call find_exercises for each flag to see the allowed exercises. Then choose 3-4 exercises "
    "ONLY from the tool results that best cover the flags, most severe first. "
    "Reply with JSON only: {\"exercises\": [{\"id\": \"<library id>\", \"sets\": <int>, "
    "\"reps\": \"<text>\", \"cue\": \"<short cue>\", \"why\": \"<one sentence>\"}], "
    "\"week1\": \"<plan for week 1>\", \"week2\": \"<progression for week 2>\"}"
)


class ExercisePlannerAgent(BaseAgent):
    name = "exercise_planner"

    def run(self, report: dict, level: str = "beginner", equipment: set[str] | None = None) -> dict:
        fallback = rule_plan(report, level, equipment)
        flags = report.get("flags", [])
        if not flags or not llm.available_model(self.config):
            return fallback
        try:
            plan, model = self._qwen_plan(flags, level, equipment)
        except Exception as exc:
            fallback["note"] = f"Qwen unavailable, rule-based plan ({exc.__class__.__name__})"
            return fallback
        lib = by_id()
        if isinstance(plan, dict) and isinstance(plan.get("exercises"), list):
            plan["exercises"] = [e for e in plan["exercises"]
                                 if isinstance(e, dict) and (equipment is None or
                                                            e.get("id") not in lib or
                                                            _equipment_ok(lib[e["id"]], equipment))]
        problems = validate_plan(plan, {f["id"] for f in flags}, lib)
        if problems:
            fallback["note"] = "Qwen plan rejected by validator: " + "; ".join(problems[:3])
            return fallback
        cards = []
        for it in plan["exercises"]:
            ex = lib[it["id"]]
            sets = it.get("sets") if isinstance(it.get("sets"), int) and 1 <= it["sets"] <= 5 else None
            cards.append(_card(ex, flags, sets=sets, reps=str(it.get("reps") or "") or None,
                               cue=str(it.get("cue") or "")[:160] or None,
                               why=str(it.get("why") or "")[:240] or None))
        # The week-by-week text is built from the validated cards only, so free text
        # from the model can never introduce an exercise outside the plan.
        sched = _schedule(cards)
        return {"exercises": cards, **sched, "source": f"qwen ({model})", "level": level}

    def _qwen_plan(self, flags: list[dict], level: str, equipment: set[str] | None):
        user = {"level": level, "equipment": sorted((equipment or set()) | ALWAYS_AVAILABLE),
                "flags": [{"id": f["id"], "side": f["side"], "pattern": f["label"],
                           "severity": f["severity"], "measured": f["value"]} for f in flags]}
        messages = [{"role": "system", "content": PLANNER_PROMPT},
                    {"role": "user", "content": json.dumps(user)}]
        model = None
        for _ in range(3):   # tool-calling rounds
            r = llm.chat(messages, tools=[find_exercises], cfg=self.config)
            model = r["model"]
            if not r["tool_calls"]:
                break
            messages.append({"role": "assistant", "content": r["content"],
                             "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                            for c in r["tool_calls"]]})
            for c in r["tool_calls"]:
                result = find_exercises(**{k: v for k, v in c["arguments"].items() if k in ("flag_id", "level")}) \
                    if c["name"] == "find_exercises" else []
                messages.append({"role": "tool", "content": json.dumps(result), "tool_name": c["name"]})
        messages.append({"role": "user", "content": "Now reply with the JSON plan only."})
        r = llm.chat(messages, json_mode=True, cfg=self.config)
        return llm.parse_json(r["content"]), r["model"] or model

    def mock_output(self, report=None, level="beginner", equipment=None) -> dict:
        return rule_plan(report or {"flags": [], "movement": "squat"}, level, equipment)
