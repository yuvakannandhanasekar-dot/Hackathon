import cv2
import streamlit as st

st.caption("Use a free IP-camera app on the phone (IP Webcam, DroidCam) and paste its video URL, "
           "or use 0 for the laptop webcam. Squat facing the camera for knee cues, side-on for depth and posture.")

with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        src = st.text_input("Camera source", value="0", key="live_src",
                            help="0 = laptop webcam, or e.g. http://192.168.1.5:8080/video")
        view = st.segmented_control("View", ["auto", "front", "side"], default="auto", key="live_view",
                                    format_func=str.capitalize) or "auto"
    on = st.toggle("Start live coach", key="live_on")
    speak = st.toggle("Speak cues (needs pyttsx3)", key="live_speak")


def stop_camera() -> None:
    for k in ("live_cap", "live_coach"):
        obj = st.session_state.pop(k, None)
        if obj is not None:
            (obj.release if k == "live_cap" else obj.close)()
    st.session_state.pop("live_cfg", None)


@st.fragment(run_every=0.12)
def live_frame() -> None:
    from live.live_coach import LiveSquatCoach, open_source

    cfg = (src, view, speak)
    if st.session_state.get("live_cfg") != cfg:
        stop_camera()
        try:
            st.session_state.live_cap = open_source(src)
        except RuntimeError as exc:
            st.error(str(exc), icon=":material/videocam_off:")
            return
        st.session_state.live_coach = LiveSquatCoach(view=None if view == "auto" else view, speak=speak)
        st.session_state.live_cfg = cfg
    cap, coach = st.session_state.live_cap, st.session_state.live_coach
    ok, frame = cap.read()
    if not ok:
        st.warning("No frame from the camera. Check the URL and that the phone is on the same Wi-Fi.",
                   icon=":material/wifi_off:")
        return
    out, state = coach.process(frame)
    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), width="stretch",
             alt=f"Live camera with skeleton; {state['reps']} reps; cue: {state['cue'] or 'none'}")
    st.metric("Reps", state["reps"])


if on:
    live_frame()
else:
    stop_camera()
    st.info("Turn on the live coach to start the camera. Nothing is recorded or saved.",
            icon=":material/videocam:")
