"""Qwen agents (with fallbacks and validators), storage, progress and the app UI."""
from pathlib import Path

import pytest

from agents.coach_explainer import CoachExplainerAgent, soften
from agents.exercise_planner import ExercisePlannerAgent, by_id, library, rule_plan, validate_plan
from agents.pipeline import analyse_sample
from agents.progress_agent import ProgressAgent
from agents.synth import make_sample
from agents.templates import FLAGS, template_explanation
from storage import db

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def valgus_report():
    return analyse_sample(make_sample("landing_valgus_front")).report


@pytest.fixture(scope="module")
def good_report():
    return analyse_sample(make_sample("landing_good_front")).report


# ------------------------------------------------------------------- library
def test_library_has_30_plus_exercises_covering_every_flag():
    lib = library()
    assert len(lib) >= 30
    targets = {t for e in lib for t in e["targets"]}
    assert set(FLAGS) <= targets
    for e in lib:
        assert {"id", "name", "targets", "levels", "cue", "how", "sets", "reps"} <= set(e)


def test_validator_rejects_unknown_and_off_target():
    probs = validate_plan({"exercises": [{"id": "made_up"}, {"id": "clamshell"}, {"id": "a_skip"}]},
                          {"dynamic_knee_valgus"})
    assert any("unknown" in p for p in probs) and any("a_skip" in p for p in probs)
    assert validate_plan({"exercises": [{"id": "clamshell"}]}, {"dynamic_knee_valgus"})
    ok = {"exercises": [{"id": "clamshell"}, {"id": "lateral_band_walk"}, {"id": "single_leg_step_down"}]}
    assert validate_plan(ok, {"dynamic_knee_valgus"}) == []


def test_rule_plan_targets_flags_and_respects_equipment(valgus_report):
    plan = rule_plan(valgus_report, "beginner", equipment=set())
    assert 3 <= len(plan["exercises"]) <= 4
    lib = by_id()
    flags = {f["id"] for f in valgus_report["flags"]}
    for ex in plan["exercises"]:
        assert set(lib[ex["id"]]["targets"]) & flags
        assert set(lib[ex["id"]]["equipment"]) & {"none", "wall", "chair", "stick"}
    assert validate_plan(plan, flags) == []


def test_rule_plan_without_flags_gives_maintenance(good_report):
    plan = rule_plan(good_report)
    assert len(plan["exercises"]) == 3 and plan["source"] == "rules"


def test_planner_falls_back_without_qwen(no_llm, valgus_report):
    plan = ExercisePlannerAgent()(valgus_report)
    assert plan["source"] == "rules" and plan["exercises"]


def test_planner_uses_valid_qwen_plan(monkeypatch, valgus_report):
    from agents import exercise_planner as ep, llm
    monkeypatch.setattr(llm, "available_model", lambda *a, **k: "qwen-test")
    good = {"exercises": [{"id": "clamshell", "sets": 3, "reps": "12", "cue": "c", "why": "w"},
                          {"id": "lateral_band_walk"}, {"id": "single_leg_step_down"}]}
    monkeypatch.setattr(ep.ExercisePlannerAgent, "_qwen_plan", lambda self, *a: (good, "qwen-test"))
    plan = ExercisePlannerAgent()(valgus_report)
    assert plan["source"] == "qwen (qwen-test)" and [e["id"] for e in plan["exercises"]][0] == "clamshell"
    bad = {"exercises": [{"id": "invented_jump"}, {"id": "clamshell"}, {"id": "a_skip"}]}
    monkeypatch.setattr(ep.ExercisePlannerAgent, "_qwen_plan", lambda self, *a: (bad, "qwen-test"))
    plan = ExercisePlannerAgent()(valgus_report)
    assert plan["source"] == "rules" and "rejected" in plan["note"]


# ----------------------------------------------------------------- explainer
@pytest.mark.parametrize("lang", ["English", "Tamil", "Hindi"])
def test_templates_in_every_language(valgus_report, lang):
    e = template_explanation(valgus_report, lang, pain=True)
    assert e["summary"] and len(e["items"]) == len(valgus_report["flags"])
    assert e["pain_note"] and e["language"] == lang


def test_explainer_validation_replaces_unsafe_and_missing(valgus_report):
    base = template_explanation(valgus_report)
    data = {"summary": "Landing like this increases risk of injury.",
            "items": [{"id": "dynamic_knee_valgus", "side": "L", "text": "We diagnose an ACL tear."},
                      {"id": "made_up_flag", "side": "-", "text": "ignored"}]}
    out = CoachExplainerAgent.validate(data, valgus_report, base, "qwen-test")
    assert "may increase the risk" in out["summary"]
    assert len(out["items"]) == len(valgus_report["flags"])
    assert all("diagnose" not in i["text"].lower() for i in out["items"])


def test_soften():
    assert soften("This raises the risk of strain") == "This may increase the risk of strain"
    assert soften("It may increase the risk") == "It may increase the risk"


def test_explainer_fallback(no_llm, valgus_report):
    assert CoachExplainerAgent()(valgus_report, "Hindi")["source"] == "templates"


# ------------------------------------------------------- storage + progress
def test_db_roundtrip_and_progress(no_llm, valgus_report, good_report):
    a = db.save_session("asha", valgus_report, created_at="2026-11-30T10:00:00")
    b = db.save_session("asha", good_report, created_at="2026-12-07T10:00:00")
    assert db.list_users() == ["asha"]
    rows = db.list_sessions("asha", "landing")
    assert [r["id"] for r in rows] == [b, a] and rows[1]["flags"]
    ans = ProgressAgent()("asha", "Is my landing better than last week?")
    assert ans["source"] == "rules" and "improvement" in ans["answer"]
    assert ans["data"]["resolved_flags"]
    pain = ProgressAgent()("asha", "My knee hurts, is my landing better?")
    assert "physiotherapist" in pain["answer"]


def test_db_never_stores_video(valgus_report):
    sid = db.save_session("x", valgus_report)
    row = db.get_session(sid)
    assert "video" not in " ".join(row.keys()) and "lm" not in row["report"]


# ---------------------------------------------------------------------- app
def test_app_demo_analysis_end_to_end(no_llm):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.text_input(key="profile_user").set_value("tester").run()
    at.segmented_control(key="an_source").set_value("sample").run()
    at.selectbox(key="an_sample").set_value("squat_valgus_front").run()
    at.button(key="an_go").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "High risk" in text and "Knee caving in (left)" in text
    assert db.list_sessions("tester")
    at.switch_page("app_pages/history.py").run()
    assert not at.exception
