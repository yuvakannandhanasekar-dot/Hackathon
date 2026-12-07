import streamlit as st

from ui.common import (coach, render_cadence, render_explanation, render_flags, render_plan, render_rejection,
                       render_replay, render_risk_card, render_router, run_analysis, sample_options)
from ui.report import build_report

MOVES = {"auto": "Auto-detect", "squat": "Squat", "landing": "Jump-landing", "run": "Running"}
VIEWS = {"auto": "Auto-detect", "front": "Front", "side": "Side"}

st.caption("Prop the phone at hip height 2–3 m away, whole body in view, good light. Record 5–10 s with 3 reps.")

with st.container(border=True):
    source = st.segmented_control("Clip", ["upload", "sample"], default="upload", key="an_source",
                                  format_func={"upload": ":material/upload: Upload or record",
                                               "sample": ":material/science: Demo clip"}.get) or "upload"
    upload = sample = None
    if source == "upload":
        upload = st.file_uploader("Video from your phone", type=["mp4", "mov", "m4v", "webm", "avi", "mkv"],
                                  key="an_upload",
                                  help="On a phone, this opens the camera or gallery. Max 200 MB.")
    else:
        opts = sample_options()
        sample = st.selectbox("Demo clip (synthetic landmarks)", list(opts), format_func=opts.get, key="an_sample")
    with st.container(horizontal=True):
        movement = st.segmented_control("Movement", list(MOVES), default="auto", format_func=MOVES.get,
                                        key="an_movement") or "auto"
        view = st.segmented_control("Camera view", list(VIEWS), default="auto", format_func=VIEWS.get,
                                    key="an_view") or "auto"
    go = st.button("Analyse", type="primary", icon=":material/play_arrow:", width="stretch",
                   disabled=(source == "upload" and upload is None), key="an_go")

if go:
    st.session_state.pop("result", None)
    st.session_state.result = run_analysis(source, upload=upload, sample=sample,
                                           movement=None if movement == "auto" else movement,
                                           view=None if view == "auto" else view)

result = st.session_state.get("result")
if result:
    an = result["analysis"]
    if an.status != "ok":
        render_rejection(an)
    else:
        render_risk_card(result)
        render_replay(result)
        tab_names = ["Findings", "Explanation", "Plan", "Experts"]
        findings, explain, plan, experts = st.tabs(tab_names)
        with findings:
            render_flags(result)
            render_cadence(result)
        coach(result)   # Qwen explanation + plan (fallbacks if Qwen is off), then save
        with explain:
            render_explanation(result)
        with plan:
            render_plan(result)
        with experts:
            render_router(result)
        p = st.session_state.profile
        with st.container(horizontal=True):
            st.download_button("Printable report", build_report(p["user"], an.report, result["explanation"],
                                                                result["plan"]),
                               file_name="movesafe_report.html", mime="text/html", icon=":material/print:",
                               key="an_report")
            if result.get("saved_id"):
                st.caption(f":material/save: Saved as session #{result['saved_id']} for {p['user']}")
elif not go:
    st.info("Upload a clip, or pick a demo clip to see MoveSafe in action.", icon=":material/info:")
