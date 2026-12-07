import pandas as pd
import streamlit as st

from agents.base import MOVEMENT_LABELS
from agents.progress_agent import METRIC_LABELS, ProgressAgent, compare, describe, flatten_metrics
from storage import db
from ui.common import flags_table

p = st.session_state.profile
user = p["user"]
rows = db.list_sessions(user, limit=200)

if not rows:
    st.info(f"No saved sessions for **{user}** yet. Analyse a clip first, then come back here.",
            icon=":material/history:")
    st.stop()

moves = sorted({r["movement"] for r in rows})
mv = st.segmented_control("Movement", moves, default=moves[0], format_func=MOVEMENT_LABELS.get,
                          key="hist_movement") or moves[0]
sel = [r for r in rows if r["movement"] == mv]
st.caption(f"{len(sel)} {MOVEMENT_LABELS[mv].lower()} session(s) for {user}")

trend = pd.DataFrame([{"date": r["created_at"].replace("T", " ")[:16], "score": r["score"],
                       **{METRIC_LABELS[k][0]: v for k, v in flatten_metrics(r.get("metrics", {})).items()}}
                      for r in reversed(sel)])
with st.container(border=True):
    st.markdown("**Risk score over time** (lower is better)")
    st.echarts_chart({
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": trend[["date", "score"]]},
        "xAxis": {"type": "category"},
        "yAxis": {"min": 0, "max": 1},
        "series": [{"type": "line", "name": "Risk score", "encode": {"x": "date", "y": "score"},
                    "markArea": {"silent": True, "data": [[{"yAxis": 0.6}, {"yAxis": 1}]]}}],
    }, height=260, alt=f"Risk score across {len(sel)} {MOVEMENT_LABELS[mv].lower()} sessions; shaded band is high risk",
        key="hist_score_chart")
    metric_cols = [c for c in trend.columns if c not in ("date", "score")]
    if metric_cols:
        metric = st.selectbox("Measurement", metric_cols, key="hist_metric")
        st.echarts_chart({
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": trend[["date", metric]]},
            "xAxis": {"type": "category"}, "yAxis": {},
            "series": [{"type": "line", "name": metric, "encode": {"x": "date", "y": metric}}],
        }, height=240, alt=f"{metric.capitalize()} across sessions", key="hist_metric_chart")

if len(sel) >= 2:
    with st.container(border=True):
        st.markdown("**Before / after** (latest two sessions)")
        st.markdown(describe(compare(db.get_session(sel[1]["id"]), db.get_session(sel[0]["id"]))))

st.dataframe(flags_table(sel), hide_index=True, alt=f"Saved {MOVEMENT_LABELS[mv].lower()} sessions with risk and flags")

st.subheader("Ask about your progress", anchor=False)
if "qa" not in st.session_state:
    st.session_state.qa = []
for m in st.session_state.qa:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("source"):
            st.caption(f"Source: {m['source']}")
q = st.chat_input("Ask, e.g. Is my landing better than last week?", submit_mode="disable", key="hist_q")
if q:
    st.session_state.qa.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Checking your history", show_time=True):
            ans = ProgressAgent()(user, q, p["language"])
        st.markdown(ans["answer"])
        st.caption(f"Source: {ans['source']}")
    st.session_state.qa.append({"role": "assistant", "content": ans["answer"], "source": ans["source"]})
