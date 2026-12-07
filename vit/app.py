"""MoveSafe - phone-camera movement screening (Streamlit entrypoint).

Run:  start.bat   (HTTPS on port 8777, so phones can use their camera)
Then open the printed https://LAPTOP-IP:8777 address on a phone on the same Wi-Fi.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from ui.common import start_qwen_warmup  # noqa: E402

LANGS = ["English", "Tamil", "Hindi"]
EQUIPMENT = {"band": "Resistance band", "step": "Step", "box": "Box", "weight": "Weights or a bag",
             "metronome": "Metronome app"}

if "profile" not in st.session_state:
    st.session_state.profile = {"user": "athlete", "language": "English", "level": "beginner",
                                "equipment": ["band", "step", "metronome"], "pain": False, "save": True}

start_qwen_warmup()

with st.sidebar:
    st.subheader("Athlete")
    p = st.session_state.profile
    p["user"] = st.text_input("Name", value=p["user"], key="profile_user",
                              help="Used only to group your sessions on this laptop.").strip() or "athlete"
    p["language"] = st.segmented_control("Explanation language", LANGS, default=p["language"],
                                         key="profile_lang") or "English"
    p["level"] = st.segmented_control("Level", ["beginner", "intermediate"], default=p["level"],
                                      format_func=str.capitalize, key="profile_level") or "beginner"
    p["equipment"] = st.pills("Equipment you have", list(EQUIPMENT), default=p["equipment"],
                              format_func=EQUIPMENT.get, selection_mode="multi", key="profile_equipment")
    p["pain"] = st.toggle("I feel pain when I move", value=p["pain"], key="profile_pain")
    p["save"] = st.toggle("Save results to history", value=p["save"], key="profile_save",
                          help="Only angles, flags and plans are saved. Video is never stored.")
    st.caption("Screening and coaching aid, not a diagnosis. Video stays on this laptop.")

page = st.navigation(
    [
        st.Page("app_pages/analyse.py", title="Analyse", icon=":material/videocam:", default=True,
                help="Upload or record a 5-10 s squat, jump-landing or running clip and get a risk card, "
                     "annotated replay, explanation and exercise plan."),
        st.Page("app_pages/live.py", title="Live coach", icon=":material/sports_gymnastics:",
                help="Real-time skeleton, rep counter and cues during squats from this phone's camera, "
                     "or record a clip on the phone and analyse it."),
        st.Page("app_pages/history.py", title="Progress", icon=":material/monitoring:",
                help="Your saved sessions, before/after comparison and questions about your progress."),
        st.Page("app_pages/about.py", title="How it works", icon=":material/info:",
                help="Architecture, the mixture of biomechanical experts, privacy and model status."),
    ],
    position="top",
)
st.title(f"MoveSafe · {page.title}", anchor=False)
page.run()
