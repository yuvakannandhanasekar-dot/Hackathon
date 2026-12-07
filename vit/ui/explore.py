"""Explore tab: scrub through the analysed movement frame by frame.

A time slider, step buttons and "jump to" chips move a skeleton view (drawn
from the stored landmarks, since video is never kept). An angle chart shows
the chosen joint angle over the whole clip with the screening threshold, the
flagged reps shaded and the current frame marked; clicking a point on the
chart jumps there. Everything runs inside a fragment, so scrubbing only
reruns this tab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from agents.annotate import _flag_windows, event_centre, frame_image
from agents.base import load_config

# metric -> (label, columns, threshold path in config or None, unit, better)
METRICS = {
    "fppa": ("Knee caving angle (FPPA)", ("fppa_L", "fppa_R"), ("knee_alignment", "fppa_deg"), "°",
             "Positive = knee inside the hip-ankle line. Above the line counts as caving in."),
    "trunk_lean": ("Trunk side lean", ("trunk_lean",), ("trunk_hip", "trunk_lean_deg"), "°",
                   "Sideways lean of the chest. Large values mean shifting weight to one side."),
    "knee_flex": ("Knee bend", ("knee_flex_L", "knee_flex_R"), ("squat_tech", "min_depth_knee_flex_deg"), "°",
                  "0 = straight leg. Squats should reach the line; landings should bend well past 45°."),
    "trunk_flex": ("Trunk forward lean", ("trunk_flex",), None, "°",
                   "0 = upright chest. Compare with the shin angle: the chest should roughly follow the shins."),
    "hip_flex": ("Hip bend", ("hip_flex_L", "hip_flex_R"), None, "°", "0 = standing tall."),
}
VIEW_METRICS = {"front": ["fppa", "trunk_lean", "knee_flex"], "side": ["knee_flex", "trunk_flex", "hip_flex"]}
SIDE_NAME = {"L": "left", "R": "right"}


def _jump_targets(an) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in an.report["flags"]:
        side = f" ({SIDE_NAME.get(f['side'], f['side'])})" if f["side"] in SIDE_NAME else ""
        out[f":material/warning: {f['label'].split(' (')[0]}{side}"] = int(f.get("frame", 0))
    word = "Step" if an.report["movement"] == "run" else "Rep"
    for ev in an.movement["events"][:12]:
        out[f"{word} {ev['rep']}"] = event_centre(ev)
    return out


def render_explore(result: dict, key: str, fragment: bool = True) -> None:
    an = result["analysis"]
    seq = an.seq
    fps, T = seq.fps, seq.T
    k_t, k_metric, k_jump, k_chart = f"{key}_ex_t", f"{key}_ex_metric", f"{key}_ex_jump", f"{key}_ex_chart"
    st.session_state.setdefault(k_t, 0.0)
    dur = round((T - 1) / fps, 2)
    step = round(1.0 / fps, 4)

    def set_frame(i: int) -> None:
        st.session_state[k_t] = round(float(np.clip(i, 0, T - 1)) / fps, 4)

    def nudge(n: int) -> None:
        set_frame(int(round(st.session_state[k_t] * fps)) + n)

    targets = _jump_targets(an)

    def on_jump() -> None:
        label = st.session_state.get(k_jump)
        if label in targets:
            set_frame(targets[label])

    def on_chart() -> None:
        sel = st.session_state[k_chart].selection.selected
        idx = [i for g in sel for i in g.get("data_indices", [])]
        if idx:
            set_frame(idx[0])

    st.session_state[k_t] = min(st.session_state[k_t], dur)

    def body() -> None:
        st.caption("Scrub through your movement. The skeleton is redrawn from the saved landmarks, so no video "
                   "is kept. Click a point on the chart to jump to it.")
        if targets:
            st.pills("Jump to", list(targets), key=k_jump, on_change=on_jump, selection_mode="single")
        st.slider("Time", 0.0, float(dur), step=float(step), format="%.2f s", key=k_t)
        with st.container(horizontal=True):
            st.button("Back 5 frames", icon=":material/fast_rewind:", on_click=nudge, args=(-5,), key=f"{key}_ex_b5")
            st.button("Previous frame", icon=":material/chevron_left:", on_click=nudge, args=(-1,), key=f"{key}_ex_b1")
            st.button("Next frame", icon=":material/chevron_right:", on_click=nudge, args=(1,), key=f"{key}_ex_f1")
            st.button("Forward 5 frames", icon=":material/fast_forward:", on_click=nudge, args=(5,), key=f"{key}_ex_f5")
        i = int(round(st.session_state[k_t] * fps))

        options = [m for m in VIEW_METRICS.get(seq.view, VIEW_METRICS["front"])
                   if all(c in seq.angles for c in METRICS[m][1])]
        left, right = st.columns([2, 3], vertical_alignment="top")
        with left:
            st.image(frame_image(an, i), width="stretch",
                     alt=f"Skeleton at {i / fps:.2f} seconds with joint angles and any flagged joints in red")
        with right:
            metric = st.segmented_control("Angle", options, default=options[0], format_func=lambda m: METRICS[m][0],
                                          key=k_metric) or options[0]
            label, cols, thr_path, unit, hint = METRICS[metric]
            thr = None
            if thr_path:
                thr = float(load_config()["thresholds"][thr_path[0]][thr_path[1]])
            with st.container(horizontal=True):
                for c in cols:
                    side = SIDE_NAME.get(c[-1], "") if c[-2:] in ("_L", "_R") else ""
                    v = float(seq.angles[c][i])
                    st.metric(f"{label.split(' (')[0]} {side}".strip(), f"{v:.0f}{unit}",
                              delta=None if thr is None else f"{v - thr:+.0f}{unit} vs line",
                              delta_color="off", border=True)
            df = pd.DataFrame({"t": np.round(np.arange(T) / fps, 3)})
            for c in cols:
                side = SIDE_NAME.get(c[-1], "") if c[-2:] in ("_L", "_R") else ""
                df[side.capitalize() or label] = np.round(seq.angles[c], 1)
            areas = []
            for a, b, f in _flag_windows(an):
                areas.append([{"name": f["label"].split(" (")[0], "xAxis": round(a / fps, 3)},
                              {"xAxis": round(min(b, T - 1) / fps, 3)}])
            series = []
            for n, name in enumerate(df.columns[1:]):
                s = {"type": "line", "name": name, "showSymbol": False, "symbolSize": 8,
                     "selectedMode": "single", "encode": {"x": "t", "y": name}}
                if n == 0:
                    marks = [{"xAxis": round(i / fps, 3), "name": "now", "lineStyle": {"type": "solid"},
                              "label": {"formatter": "now"}}]
                    if thr is not None:
                        marks.append({"yAxis": thr, "name": "screening line", "label": {"formatter": f"{thr:.0f}{unit}"}})
                    s["markLine"] = {"symbol": "none", "data": marks}
                    if areas:
                        s["markArea"] = {"itemStyle": {"color": "rgba(220, 60, 60, 0.12)"}, "data": areas,
                                         "label": {"show": False}}
                series.append(s)
            st.echarts_chart({
                "legend": {}, "tooltip": {"trigger": "axis", "valueFormatter": f"%.0f{unit}"},
                "dataset": {"source": df},
                "grid": {"left": 40, "right": 16, "top": 36, "bottom": 30},
                "xAxis": {"type": "value", "name": "s", "min": 0, "max": float(df["t"].iloc[-1])},
                "yAxis": {"type": "value", "scale": True},
                "series": series,
            }, height=300, key=k_chart, on_select=on_chart,
                alt=f"{label} over time with the screening line, flagged reps shaded and the current frame marked")
            st.caption(hint)

    (st.fragment(body) if fragment else body)()


@st.dialog("Frame by frame", width="large")
def explore_dialog(result: dict, key: str, title: str) -> None:
    st.markdown(f"**{title}** · starting at the worst frame")
    render_explore(result, key, fragment=False)   # a dialog already reruns on its own
