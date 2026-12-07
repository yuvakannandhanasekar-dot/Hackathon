"""Shared Streamlit helpers: cached resources, analysis runner, result rendering."""
from __future__ import annotations

import os
import tempfile
import threading
import time

import pandas as pd
import streamlit as st

from agents import llm
from agents.base import FLAG_LABELS, MOVEMENT_LABELS, load_config
from agents.coach_explainer import CoachExplainerAgent
from agents.exercise_planner import ExercisePlannerAgent
from agents.pipeline import analyse_sample, analyse_video
from agents.router import EXPERT_LABELS
from agents.synth import SAMPLES, make_sample
from storage import db

LEVEL_ICON = {"LOW": ":material/check_circle:", "MODERATE": ":material/warning:", "HIGH": ":material/error:"}
LEVEL_COLOR = {"LOW": "green", "MODERATE": "orange", "HIGH": "red"}


@st.cache_resource
def start_qwen_warmup() -> threading.Thread:
    """Load Qwen into memory once per server so the first explanation is fast."""
    t = threading.Thread(target=llm.warm_up, daemon=True)
    t.start()
    return t


@st.cache_data(ttl=30, show_spinner=False)
def qwen_model() -> str | None:
    return llm.available_model(refresh=True)


@st.cache_data(show_spinner=False)
def sample_clip(name: str) -> dict:
    return make_sample(name)


def sample_options() -> dict[str, str]:
    return {name: spec[3] for name, spec in SAMPLES.items()}


def profile() -> dict:
    return st.session_state.profile


# --------------------------------------------------------------------------- analysis
def run_analysis(source: str, *, upload=None, sample: str | None = None,
                 movement: str | None, view: str | None, duration_s: float | None = None) -> dict:
    """Run the full pipeline with progress steps; returns a result dict for session state.

    Uploaded video is written to a temp file, analysed, annotated, then deleted:
    only angles and flags survive (privacy by design).
    """
    from agents.annotate import keyframe, render_replay

    out: dict = {"source": source, "created": time.time(), "explanation": None, "plan": None, "saved_id": None}
    with st.status("Analysing your movement", expanded=True) as status:
        if source in ("upload", "camera"):
            suffix = os.path.splitext(upload.name)[1] or ".mp4"
            fd, path = tempfile.mkstemp(suffix=suffix, prefix="movesafe_")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(upload.getbuffer())
                st.write(":material/accessibility_new: Tracking 33 body landmarks per frame")
                bar = st.progress(0.0, text="Pose tracking")
                an, scan = analyse_video(path, movement=movement, view=view, duration_s=duration_s,
                                         progress=lambda p: bar.progress(p, text=f"Pose tracking {p:.0%}"))
                bar.empty()
                if an.status == "ok":
                    st.write(":material/movie: Drawing the annotated replay")
                    out["replay"], out["replay_mime"] = render_replay(an, path)
                    out["keyframes"] = {i: keyframe(an, f, path) for i, f in enumerate(an.report["flags"][:4])}
                out["clip_label"] = upload.name
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        else:
            st.write(":material/accessibility_new: Loading sample landmarks")
            an = analyse_sample(sample_clip(sample), movement=movement, view=view)
            if an.status == "ok":
                st.write(":material/movie: Drawing the annotated replay")
                out["replay"], out["replay_mime"] = render_replay(an)
                out["keyframes"] = {i: keyframe(an, f) for i, f in enumerate(an.report["flags"][:4])}
            out["clip_label"] = f"sample: {sample}"
        out["analysis"] = an
        if an.status != "ok":
            status.update(label="We need a better clip", state="error", expanded=False)
        else:
            r = an.report
            st.write(f":material/route: Router chose {len(r['weights'])} expert(s) for "
                     f"{MOVEMENT_LABELS[r['movement']].lower()} ({r['view']} view)")
            status.update(label=f"Analysis done in {an.timings.get('total', 0):.1f} s", state="complete",
                          expanded=False)
    return out


def coach(result: dict) -> None:
    """Fill in Qwen explanation and plan (with fallbacks), then save the session once."""
    an = result["analysis"]
    p = profile()
    if result["explanation"] is None:
        with st.spinner("Coach is writing your explanation", show_time=True):
            result["explanation"] = CoachExplainerAgent()(an.report, p["language"], p["pain"])
    if result["plan"] is None:
        with st.spinner("Planner is choosing exercises from the library", show_time=True):
            result["plan"] = ExercisePlannerAgent()(an.report, p["level"], set(p["equipment"]))
    if result["saved_id"] is None and p.get("save", True):
        result["saved_id"] = db.save_session(p["user"], an.report, result["plan"], result["explanation"],
                                             clip_label=result.get("clip_label", ""))


# --------------------------------------------------------------------------- rendering
def render_rejection(an) -> None:
    q = an.quality
    st.error("\n".join(f"- {f}" for f in q["fixes"]) or "The clip could not be analysed.",
             title="Please re-film the clip", icon=":material/videocam_off:")
    for w in q["warnings"]:
        st.warning(w, icon=":material/tips_and_updates:")
    st.caption(f"Duration {q['duration_s']} s · {q['fps']} fps · person seen in {q['person_detected']:.0%} of frames · "
               f"whole body in {q['full_body_share']:.0%}")


def render_risk_card(result: dict) -> None:
    an = result["analysis"]
    r = an.report
    lvl = r["risk_level"]
    with st.container(border=True):
        st.markdown(f"### :{LEVEL_COLOR[lvl]}[{LEVEL_ICON[lvl]} {lvl.title()} risk]")
        st.echarts_chart({
            "series": [{
                "type": "gauge", "startAngle": 200, "endAngle": -20, "min": 0, "max": 1, "radius": "95%",
                "center": ["50%", "62%"], "splitNumber": 4,
                "axisLine": {"lineStyle": {"width": 14, "color": [[0.35, "#2e9d5b"], [0.60, "#f2a33a"],
                                                                   [1, "#d64545"]]}},
                "pointer": {"width": 5, "length": "62%"}, "progress": {"show": False},
                "axisTick": {"show": False}, "splitLine": {"length": 10, "distance": -14},
                "axisLabel": {"show": False},
                "detail": {"valueAnimation": True, "formatter": "{value}", "offsetCenter": [0, "30%"],
                           "fontSize": 26},
                "title": {"offsetCenter": [0, "56%"]},
                "data": [{"value": round(float(r["score"]), 2), "name": "risk score"}],
            }],
        }, height=210, key=f"gauge_{id(result)}",
            alt=f"Risk gauge at {r['score']:.2f}: green below 0.35, amber to 0.60, red above")
        with st.container(horizontal=True):
            st.metric("Confidence", f"{r['confidence']:.0%}", help="Landmark visibility × how consistently "
                      "the pattern repeats across reps.", border=True)
            st.metric(MOVEMENT_LABELS[r["movement"]], f"{r['n_reps']} {'strides' if r['movement'] == 'run' else 'reps'}",
                      help=an.movement.get("reason", ""), border=True)
            if r.get("cadence_spm"):
                st.metric("Cadence", f"{r['cadence_spm']:.0f} spm", border=True)
        st.caption("Risk score: 0 = no risky pattern, 1 = strong patterns. Low < 0.35 ≤ Moderate < 0.60 ≤ High.")
        st.caption(f"{r['view'].title()} view · analysed in {an.timings.get('total', 0):.1f} s · "
                   "screening aid, not a diagnosis")
    for w in an.quality.get("warnings", []):
        st.warning(w, icon=":material/tips_and_updates:")


def render_router(result: dict) -> None:
    r = result["analysis"].report
    if r["weights"]:
        df = pd.DataFrame({"expert": [EXPERT_LABELS[k] for k in r["weights"]],
                           "weight": list(r["weights"].values()),
                           "severity": [r["expert_severity"].get(k, 0.0) for k in r["weights"]]})
        st.echarts_chart({
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "legend": {},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "category", "inverse": True},
            "series": [{"type": "bar", "name": "Gate weight", "encode": {"y": "expert", "x": "weight"}},
                       {"type": "bar", "name": "Worst severity", "encode": {"y": "expert", "x": "severity"}}],
        }, height=60 + 48 * len(df),
            alt="Gate weight and worst severity for each routed risk expert")
    for s in r["skipped"]:
        if s.get("hint"):
            st.info(f"**{s['label']}** — {s['reason']}. Tip: {s['hint']}.", icon=":material/visibility_off:")
    with st.expander("Experts not used for this clip"):
        for s in r["skipped"]:
            if not s.get("hint"):
                st.markdown(f"- {s['label']}: {s['reason']}")
        for s in r["not_applicable"]:
            st.markdown(f"- {s['label']}: {s['reason']}")


def render_flags(result: dict, key: str = "an") -> None:
    r = result["analysis"].report
    fps = result["analysis"].seq.fps
    if not r["flags"]:
        st.success("No consistent risky pattern found in this clip.", icon=":material/thumb_up:")
    for i, f in enumerate(r["flags"]):
        with st.container(border=True):
            st.markdown(f"**{f['label']}** · :{'red' if f['severity'] >= 0.6 else 'orange'}"
                        f"[severity {f['severity']:.2f}]")
            st.caption(f"{f['value']} · seen in reps {', '.join(map(str, f['reps']))} of {f['n_reps']} · "
                       f"worst at {f['t']:.2f} s · {EXPERT_LABELS[f['expert']]} expert")
            img = result.get("keyframes", {}).get(i)
            if img is not None:
                st.image(img, alt=f"Keyframe of {f['label'].lower()} at {f['t']:.2f} seconds, {f['value']}",
                         width="stretch")
            if st.button("Show me frame by frame", icon=":material/frame_inspect:", key=f"{key}_show_{i}"):
                from ui.explore import explore_dialog
                st.session_state[f"{key}_dlg_ex_t"] = round(int(f.get("frame", 0)) / fps, 4)
                explore_dialog(result, f"{key}_dlg", f["label"])
    if r["occasional"]:
        with st.expander("Occasional patterns (seen in fewer than 2 of 3 reps)"):
            for f in r["occasional"]:
                st.markdown(f"- {f['label']}: {f['value']} (rep {', '.join(map(str, f['reps']))})")


def render_replay(result: dict) -> None:
    if result.get("replay"):
        st.video(result["replay"], format=result.get("replay_mime", "video/webm"), loop=True,
                 alt="Annotated replay with skeleton, joint angles and red markers on flagged reps")
        st.caption("Red joints and banners mark the reps where a pattern was flagged. "
                   "Front view numbers are knee projection angles; side view shows knee and trunk angles.")


def render_explanation(result: dict) -> None:
    e = result.get("explanation")
    if not e:
        return
    if e.get("pain_note"):
        st.error(e["pain_note"], icon=":material/medical_services:")
    st.markdown(e["summary"])
    for it in e["items"]:
        with st.container(border=True):
            st.markdown(f"**{it['title']}**")
            st.markdown(it["text"])
            st.caption(it["evidence"])
    st.caption(f"{e['disclaimer']} · Source: {e['source']}")


def render_plan(result: dict, key: str = "an") -> None:
    from agents.exercise_planner import _card, _schedule, by_id

    plan = result.get("plan")
    if not plan:
        return
    flags = result["analysis"].report["flags"]
    level = profile()["level"]
    tag = result.get("saved_id") or id(result)
    exercises = plan["exercises"]

    def swap(idx: int) -> None:
        lib = by_id()
        cur = exercises[idx]
        in_plan = {e["id"] for e in exercises}
        want = set(lib[cur["id"]]["targets"]) & ({f["id"] for f in flags} or set(lib[cur["id"]]["targets"]))
        pool = [e for e in lib.values() if e["id"] not in in_plan and set(e["targets"]) & want]
        pool = [e for e in pool if level in e["levels"]] or pool
        if not pool:
            st.toast("No other library exercise targets this pattern.", icon=":material/info:")
            return
        seen = st.session_state.setdefault(f"{key}_swapped_{tag}", [])
        fresh = [e for e in pool if e["id"] not in seen] or pool
        new = fresh[0]
        seen.append(cur["id"])
        exercises[idx] = _card(new, flags)
        plan.update(_schedule(exercises))
        st.toast(f"Swapped in {new['name']}", icon=":material/swap_horiz:")

    done_keys = [f"{key}_done_{tag}_{ex['id']}" for ex in exercises]
    done = sum(bool(st.session_state.get(k)) for k in done_keys)
    st.progress(done / len(exercises), text=f"Today: {done} of {len(exercises)} exercises done")
    if done == len(exercises):
        st.success("All done for today. Re-test in two weeks to see your progress.", icon=":material/celebration:")
    for idx, (ex, dk) in enumerate(zip(exercises, done_keys)):
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{ex['name']}** · {ex['sets']} × {ex['reps']}")
                st.space("stretch")
                st.checkbox("Done", key=dk)
            st.markdown(f":material/campaign: *{ex['cue']}*")
            st.caption(ex["why"])
            if ex.get("targets_flags"):
                st.caption("Targets: " + ", ".join(ex["targets_flags"]))
            with st.container(horizontal=True):
                with st.popover("How to do it", icon=":material/menu_book:"):
                    for n, step in enumerate(ex["how"], 1):
                        st.markdown(f"{n}. {step}")
                    st.markdown(f"**Easier:** {ex['regression']}  \n**Harder:** {ex['progression']}")
                st.button("Swap exercise", icon=":material/swap_horiz:", key=f"{key}_swap_{tag}_{idx}",
                          on_click=swap, args=(idx,))
    with st.container(border=True):
        st.markdown("**Two-week plan**")
        st.markdown(f"**Week 1.** {plan['week1']}")
        st.markdown(f"**Week 2.** {plan['week2']}")
    note = f" · {plan['note']}" if plan.get("note") else ""
    st.caption(f"Exercises come only from the vetted MoveSafe library · Source: {plan['source']}{note}")


def render_cadence(result: dict) -> None:
    r = result["analysis"].report
    m = r.get("metrics", {}).get("running_gait", {})
    if not m.get("cadence_spm"):
        return
    lo, hi = m["target_spm"]
    with st.container(border=True):
        st.markdown(f"**Cadence coach** · you run at **{m['cadence_spm']:.0f} steps/min**. "
                    f"Try **{lo}–{hi} steps/min** (+5–10%) with a metronome app on easy runs.")
        st.caption("A 5–10% higher step rate shortens the stride and lowers knee loading (Heiderscheit et al., 2011).")


def flags_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"Date": r["created_at"].replace("T", " ")[:16],
                          "Movement": MOVEMENT_LABELS.get(r["movement"], r["movement"]),
                          "View": r["view"], "Risk": r["risk_level"], "Score": r["score"],
                          "Flags": ", ".join(FLAG_LABELS.get(f["flag_id"], f["flag_id"]) for f in r["flags"]) or "none",
                          "Session": r["id"]} for r in rows])


def config() -> dict:
    return load_config()


def render_result(result: dict, key: str) -> None:
    """Risk card, replay, tabs (findings, explanation, plan, experts) and report download."""
    from ui.report import build_report

    an = result["analysis"]
    if an.status != "ok":
        render_rejection(an)
        return
    from ui.explore import render_explore

    render_risk_card(result)
    render_replay(result)
    findings, explore, explain, plan, experts = st.tabs(
        ["Findings", "Explore", "Explanation", "Plan", "Experts"])
    with findings:
        render_flags(result, key)
        render_cadence(result)
    with explore:
        render_explore(result, key)
    coach(result)   # Qwen explanation + plan (fallbacks if Qwen is off), then save
    with explain:
        render_explanation(result)
    with plan:
        render_plan(result, key)
    with experts:
        render_router(result)
    p = profile()
    with st.container(horizontal=True):
        st.download_button("Printable report", build_report(p["user"], an.report, result["explanation"],
                                                            result["plan"]),
                           file_name="movesafe_report.html", mime="text/html", icon=":material/print:",
                           key=f"{key}_report")
        if result.get("saved_id"):
            st.caption(f":material/save: Saved as session #{result['saved_id']} for {p['user']}")


APK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "android", "dist", "MoveSafe.apk")


def in_android_app() -> bool:
    return "MoveSafeApp" in (st.context.headers.get("User-Agent") or "")


def render_app_download(key: str) -> None:
    """Offer the standalone Android app (built by android/build_apk.py) for download straight to the phone."""
    if in_android_app() or not os.path.exists(APK_PATH):
        return
    with st.container(border=True):
        st.markdown("**MoveSafe for Android** · a standalone app: pose tracking, risk scoring, the live coach "
                    "and the AI assistant all run on the phone, offline. No laptop or Wi-Fi needed after install.")
        with open(APK_PATH, "rb") as fh:
            st.download_button("Download the Android app (APK)", fh.read(), file_name="MoveSafe.apk",
                               mime="application/vnd.android.package-archive", icon=":material/android:",
                               key=f"{key}_apk")
        st.caption("Open this page on the phone, download, then allow installing from your browser when Android asks.")
