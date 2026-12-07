"""Perception, router, experts and coordinator (blueprint test matrix T1-T7)."""
import math

import numpy as np
import pytest

from agents import kinematics as K
from agents.base import load_config
from agents.capture_quality import CaptureQualityAgent
from agents.experts import EXPERT_CLASSES
from agents.pipeline import analyse_landmarks, analyse_sample
from agents.risk_coordinator import RiskCoordinatorAgent
from agents.router import route
from agents.synth import make_sample


def run(name, **kw):
    an = analyse_sample(make_sample(name), **kw)
    assert an.status == "ok"
    return an.report


def flag_ids(report):
    return {(f["id"], f["side"]) for f in report["flags"]}


# ----------------------------------------------------------------- kinematics
def test_angle3_right_angle():
    a, b, c = np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
    assert math.isclose(float(K.angle3(a, b, c)), 90.0, abs_tol=1e-6)


def test_fppa_sign_is_positive_for_medial_knee():
    # front view: subject's left leg on image right (x > midline 0.5)
    hip, ankle = np.array([[0.6, 0.5]]), np.array([[0.6, 0.9]])
    medial_knee, lateral_knee = np.array([[0.56, 0.7]]), np.array([[0.64, 0.7]])
    mid = np.array([0.5])
    assert K.fppa(hip, medial_knee, ankle, mid)[0] > 10
    assert K.fppa(hip, lateral_knee, ankle, mid)[0] < -10


def test_view_detection():
    for name, view in (("squat_good_front", "front"), ("squat_good_side", "side")):
        lm = np.array([f["lm"] for f in make_sample(name)["frames"]])
        assert K.detect_view(K.to_xy(lm, 1.0))[0] == view


# --------------------------------------------------------------------- router
def test_router_softmax_and_skips():
    cfg = load_config()["router"]
    vis = {"shoulder": 0.95, "hip": 0.95, "knee": 0.9, "ankle": 0.9, "heel": 0.8}
    w, skipped, _ = route("landing", "front", vis, cfg["experts"], cfg["beta"], cfg["q_min"])
    assert set(w) == {"knee_alignment", "trunk_hip", "symmetry"}
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-3)
    assert w["knee_alignment"] > w["trunk_hip"] > w["symmetry"]
    reasons = {s["expert"]: s for s in skipped}
    assert reasons["landing_mech"]["reason"] == "needs side view"
    assert "side view" in reasons["landing_mech"]["hint"]


def test_router_drops_low_visibility_expert():
    cfg = load_config()["router"]
    vis = {"shoulder": 0.9, "hip": 0.9, "knee": 0.2, "ankle": 0.2, "heel": 0.1}
    w, skipped, _ = route("squat", "front", vis, cfg["experts"], cfg["beta"], cfg["q_min"])
    assert "knee_alignment" not in w and "trunk_hip" in w
    assert any("not clearly visible" in s["reason"] for s in skipped)


# --------------------------------------------------------- test matrix T1-T6
def test_T1_good_squat_front_is_low():
    r = run("squat_good_front")
    assert r["risk_level"] == "LOW" and not r["flags"]


def test_T2_knee_valgus_flagged_on_correct_side():
    r = run("squat_valgus_front")
    assert ("dynamic_knee_valgus", "L") in flag_ids(r)
    assert ("dynamic_knee_valgus", "R") not in flag_ids(r)
    assert r["risk_level"] == "HIGH"
    assert r["worst"]["keyframe"] >= 0


def test_T3_stiff_landing_side():
    r = run("landing_stiff_side")
    ids = {f["id"] for f in r["flags"]}
    assert "stiff_landing" in ids and "limited_knee_bend" in ids
    stiff = next(f for f in r["flags"] if f["id"] == "stiff_landing")
    assert stiff["value_num"] < 30


def test_T4_soft_landing_side_is_low():
    assert run("landing_soft_side")["risk_level"] == "LOW"


def test_T5_overstride_and_cadence():
    r = run("run_overstride_side")
    ids = {f["id"] for f in r["flags"]}
    assert "overstride" in ids
    m = r["metrics"]["running_gait"]
    assert 140 < m["cadence_spm"] < 160
    lo, hi = m["target_spm"]
    assert lo == round(m["cadence_spm"] * 1.05) and hi == round(m["cadence_spm"] * 1.10)
    assert run("run_good_side")["risk_level"] == "LOW"


def test_T6_landing_front_skips_landing_mechanics():
    r = run("landing_valgus_front")
    assert "landing_mech" not in r["weights"]
    assert any(s["expert"] == "landing_mech" and "side view" in (s["hint"] or "") for s in r["skipped"])
    assert ("dynamic_knee_valgus", "L") in flag_ids(r)


def test_squat_side_faults():
    ids = {f["id"] for f in run("squat_faulty_side")["flags"]}
    assert {"excessive_forward_lean", "heel_lift", "insufficient_depth"} <= ids


def test_user_override_movement():
    an = analyse_sample(make_sample("squat_good_front"), movement="landing")
    assert an.movement["movement"] == "landing" and an.movement["auto_guess"] == "squat"


# ------------------------------------------------------------ capture quality
def _lm(name="squat_good_front"):
    return np.array([f["lm"] for f in make_sample(name)["frames"]])


def test_T7_feet_cut_off_rejected():
    lm = _lm()
    lm[:, 27:33, 1] = 1.04            # ankles and feet below the frame edge
    q = CaptureQualityAgent()(lm, np.ones(len(lm), bool), 30, 1.0)
    assert not q["pass"] and "feet" in " ".join(q["fixes"]).lower()


def test_T7_dark_clip_rejected():
    lm = _lm()
    q = CaptureQualityAgent()(lm, np.ones(len(lm), bool), 30, 1.0, brightness=np.full(len(lm), 20.0))
    assert not q["pass"] and any("dark" in f for f in q["fixes"])


def test_short_clip_rejected():
    lm = _lm()[:30]
    an = analyse_landmarks(lm, np.ones(len(lm), bool), 30, 1.0)
    assert an.status == "rejected"


# ---------------------------------------------------------------- coordinator
def test_consistency_rule_needs_two_of_three_reps():
    flag = {"id": "dynamic_knee_valgus", "side": "L", "severity": 0.8, "value": "FPPA 18", "value_num": 18,
            "t": 1.0, "keyframe": 30, "frame": 30}
    out = {"expert": "knee_alignment", "applicable": True, "quality": 0.9, "n_reps": 3, "summary": {},
           "flags": [dict(flag, rep=3)]}
    routing = {"weights": {"knee_alignment": 1.0}, "skipped": []}
    mv = {"movement": "squat", "events": [{}, {}, {}]}
    r = RiskCoordinatorAgent()({"knee_alignment": out}, routing, mv, "front")
    assert not r["flags"] and r["occasional"] and r["risk_level"] == "LOW"
    out["flags"].append(dict(flag, rep=2))
    r = RiskCoordinatorAgent()({"knee_alignment": out}, routing, mv, "front")
    assert r["flags"] and r["risk_level"] == "HIGH"


def test_hidden_knees_rejected_with_fix():
    d = make_sample("squat_good_front")
    for f in d["frames"]:
        for i in (25, 26):
            f["lm"][i][3] = 0.05      # knees hidden (e.g. behind a bag)
    an = analyse_sample(d)
    assert an.status == "rejected" and "legs" in " ".join(an.quality["fixes"])


@pytest.mark.parametrize("name", list(EXPERT_CLASSES))
def test_experts_never_raise(name):
    from agents.pose_kinematics import PoseKinematicsAgent
    seq = PoseKinematicsAgent.from_contract(make_sample("squat_good_front"))
    expert = EXPERT_CLASSES[name]()
    broken = {"movement": "landing", "events": [{"rep": 1, "i_bottom": 99999, "i_contact": 99999}]}
    out = expert(seq, broken)
    assert out["applicable"] is False and out["reason"]
    assert expert(seq, {"movement": "squat", "events": []})["applicable"] is False


def test_frame_image_marks_flagged_frame():
    from agents.annotate import frame_image
    an = analyse_sample(make_sample("squat_valgus_front"))
    f = next(f for f in an.report["flags"] if f["id"] == "dynamic_knee_valgus")
    img = frame_image(an, f["frame"])
    assert img.ndim == 3 and img.shape[2] == 3
    red = (img[:, :, 0] > 200) & (img[:, :, 1] < 90) & (img[:, :, 2] < 90)   # RGB red joints/banner
    assert red.sum() > 50
    calm = frame_image(an, 0)
    assert ((calm[:, :, 0] > 200) & (calm[:, :, 1] < 90) & (calm[:, :, 2] < 90)).sum() < red.sum()
