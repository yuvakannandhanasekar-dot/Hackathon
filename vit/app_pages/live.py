import base64
from types import SimpleNamespace
from urllib.parse import urlparse

import cv2
import numpy as np
import streamlit as st

from ui.common import in_android_app, render_app_download, render_result, run_analysis
from ui.phone_camera import phone_camera

MOVES = {"auto": "Auto-detect", "squat": "Squat", "landing": "Jump-landing", "run": "Running"}
VIEWS = {"auto": "Auto-detect", "front": "Front", "side": "Side"}
CLIP_EXT = {"video/mp4": ".mp4", "video/quicktime": ".mov"}

source = st.segmented_control(
    "Camera", ["device", "server"], default="device", key="live_source",
    format_func={"device": ":material/smartphone: This phone's camera",
                 "server": ":material/videocam: IP camera or laptop webcam"}.get) or "device"


def camera_allowed_here() -> bool:
    url = urlparse(st.context.url or "")
    return url.scheme == "https" or url.hostname in ("localhost", "127.0.0.1", "::1", None)


# ----------------------------------------------------------------- phone camera (in the browser)
def on_frame() -> None:
    """Live coach: one JPEG frame from the phone -> landmarks, cue and reps back to the phone."""
    from live.live_coach import LiveSquatCoach

    payload = st.session_state["phone_coach"].frame
    if not payload:
        return
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(payload["img"]), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return
    view = st.session_state.get("pc_view") or "auto"
    coach = st.session_state.get("pc_coach_obj")
    if coach is None or st.session_state.get("pc_coach_view") != view:
        if coach is not None:
            coach.close()
        coach = LiveSquatCoach(view=None if view == "auto" else view)
        st.session_state.pc_coach_obj, st.session_state.pc_coach_view = coach, view
    _, state = coach.process(frame)
    st.session_state.pc_result = {"seq": payload["seq"], "lm": state.get("lm"), "hot": state.get("hot", []),
                                  "cue": state["cue"], "reps": state["reps"], "view": state["view"],
                                  "person": state["person"], "drop": state.get("drop", 0.0),
                                  "phase": state.get("phase", "up")}


def on_clip() -> None:
    clip = st.session_state["phone_rec"].clip
    if clip:
        st.session_state.pc_pending_clip = clip


def reset_coach() -> None:
    coach = st.session_state.pop("pc_coach_obj", None)
    if coach is not None:
        coach.close()
    st.session_state.pop("pc_result", None)


@st.fragment
def live_coach_panel(speak: bool) -> None:
    phone_camera(mode="coach", key="phone_coach", result=st.session_state.get("pc_result"), speak=speak,
                 on_frame=on_frame)
    r = st.session_state.get("pc_result")
    if r:
        st.caption(f"{r['reps']} reps · {r['view'] or '-'} view · skeleton and cues come from the laptop")


if source == "device":
    if not camera_allowed_here() and not in_android_app():
        host = urlparse(st.context.url or "").hostname or "LAPTOP-IP"
        st.warning(f"Phones only allow the camera on a secure page. Start MoveSafe with `start.bat` "
                   f"(it turns on HTTPS), then open **https://{host}:8777** and accept the certificate "
                   "warning once.", icon=":material/lock:")
    with st.container(border=True):
        mode = st.segmented_control(
            "Mode", ["coach", "record"], default="coach", key="pc_mode",
            format_func={"coach": ":material/sports_gymnastics: Live squat coach",
                         "record": ":material/fiber_manual_record: Record and analyse"}.get) or "coach"
        movement = "auto"
        with st.container(horizontal=True, vertical_alignment="bottom"):
            if mode == "record":
                movement = st.segmented_control("Movement", list(MOVES), default="auto", format_func=MOVES.get,
                                                key="pc_movement") or "auto"
            view = st.segmented_control("Camera view", list(VIEWS), default="auto", format_func=VIEWS.get,
                                        key="pc_view") or "auto"
        seconds, countdown = 8, 5
        with st.container(horizontal=True, vertical_alignment="center"):
            if mode == "record":
                seconds = st.slider("Clip length (s)", 4, 15, 8, key="pc_seconds")
                countdown = st.slider("Countdown (s)", 0, 10, 5, key="pc_countdown",
                                      help="Time to prop the phone up and step back.")
            speak = st.toggle("Speak cues", value=True, key="pc_speak", help="Uses the phone's own voice.")

    if mode == "coach":
        st.caption("Face the phone for knee cues, or stand side-on for depth and chest cues. "
                   "Frames are processed on the laptop and never saved.")
        live_coach_panel(speak)
        st.button("Reset rep count", icon=":material/restart_alt:", on_click=reset_coach, key="pc_reset")
        render_app_download("live")
    else:
        st.caption("Prop the phone at hip height 2–3 m away with your whole body in view. Do 3 or more reps. "
                   "The clip is analysed on the laptop, then deleted.")
        phone_camera(mode="record", key="phone_rec", seconds=seconds, countdown=countdown, speak=speak,
                     on_clip=on_clip)
        clip = st.session_state.pop("pc_pending_clip", None)
        if clip:
            data = base64.b64decode(clip["b64"])
            mime = (clip.get("mime") or "video/webm").split(";")[0]
            upload = SimpleNamespace(name=f"phone-camera{CLIP_EXT.get(mime, '.webm')}", getbuffer=lambda: data)
            st.session_state.pop("result", None)
            st.session_state.result = run_analysis(
                "camera", upload=upload, duration_s=float(clip.get("duration") or 0) or None,
                movement=None if movement == "auto" else movement, view=None if view == "auto" else view)
            st.session_state.result["from_phone"] = True
        result = st.session_state.get("result")
        if result and result.get("from_phone"):
            render_result(result, key="pc")

# ----------------------------------------------------------------- IP camera / webcam on the laptop
else:
    st.caption("Use a free IP-camera app on the phone (IP Webcam, DroidCam) and paste its video URL, "
               "or use 0 for the laptop webcam. Squat facing the camera for knee cues, side-on for depth "
               "and posture.")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            src = st.text_input("Camera source", value="0", key="live_src",
                                help="0 = laptop webcam, or e.g. http://192.168.1.5:8080/video")
            sview = st.segmented_control("View", ["auto", "front", "side"], default="auto", key="live_view",
                                         format_func=str.capitalize) or "auto"
        on = st.toggle("Start live coach", key="live_on")
        lspeak = st.toggle("Speak cues on the laptop (needs pyttsx3)", key="live_speak")

    def stop_camera() -> None:
        for k in ("live_cap", "live_coach"):
            obj = st.session_state.pop(k, None)
            if obj is not None:
                (obj.release if k == "live_cap" else obj.close)()
        st.session_state.pop("live_cfg", None)

    @st.fragment(run_every=0.12)
    def live_frame() -> None:
        from live.live_coach import LiveSquatCoach, open_source

        cfg = (src, sview, lspeak)
        if st.session_state.get("live_cfg") != cfg:
            stop_camera()
            try:
                st.session_state.live_cap = open_source(src)
            except RuntimeError as exc:
                st.error(str(exc), icon=":material/videocam_off:")
                return
            st.session_state.live_coach = LiveSquatCoach(view=None if sview == "auto" else sview, speak=lspeak)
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
