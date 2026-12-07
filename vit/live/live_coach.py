"""Live Coach: real-time squat cues from a phone IP camera or webcam.

Usage (standalone window):
    python -m live.live_coach --source 0                         # laptop webcam
    python -m live.live_coach --source http://PHONE-IP:8080/video  # IP Webcam app
Press q to quit.

The same ``LiveSquatCoach`` class drives the Live Coach page in the app.
Uses the MediaPipe lite model for speed, counts reps from hip travel and
gives one short cue at a time ("Push your left knee out"), throttled so the
athlete is not flooded. Cues can be spoken offline with pyttsx3 if installed.
"""
from __future__ import annotations

import argparse
import collections
import queue
import threading
import time

import cv2
import numpy as np

from agents import kinematics as K
from agents.annotate import RED, WHITE, GREEN, draw_pose
from agents.base import load_config
from agents.pose_kinematics import create_landmarker, landmarks_from_result


class Speaker:
    """Offline text-to-speech in a background thread (no-op if pyttsx3 is missing)."""

    def __init__(self, enabled: bool = True):
        self.q: queue.Queue[str] = queue.Queue(maxsize=2)
        self.ok = False
        if not enabled:
            return
        try:
            import pyttsx3  # noqa: F401
            self.ok = True
            threading.Thread(target=self._loop, daemon=True).start()
        except Exception:
            self.ok = False

    def _loop(self):
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        while True:
            text = self.q.get()
            engine.say(text)
            engine.runAndWait()

    def say(self, text: str):
        if self.ok and not self.q.full():
            self.q.put_nowait(text)


class LiveSquatCoach:
    def __init__(self, cfg: dict | None = None, view: str | None = None, speak: bool = False):
        self.cfg = cfg or load_config()
        self.th = self.cfg["thresholds"]
        self.landmarker = create_landmarker(self.cfg["pose"]["live_model"], live=True, cfg=self.cfg)
        self.forced_view = view
        self.hist = collections.deque(maxlen=90)
        self.ema = None
        self.reps = 0
        self.phase = "up"
        self.rep_depth = 0.0
        self.rep_knee = 0.0
        self.cue, self.cue_t, self.last_cue_text = "", 0.0, ""
        self.rep_feedback: list[str] = []
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.speaker = Speaker(speak)

    def close(self):
        self.landmarker.close()

    def _say(self, text: str, now: float, gap: float = 2.0):
        if text and (now - self.cue_t > gap or text != self.cue):
            if text != self.cue or now - self.cue_t > gap:
                self.speaker.say(text)
            self.cue, self.cue_t = text, now

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        import mediapipe as mp

        now = time.monotonic()
        ts = int((now - self.t0) * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        h0, w0 = frame.shape[:2]
        if w0 > 640:
            frame = cv2.resize(frame, (640, int(h0 * 640 / w0)))
        h, w = frame.shape[:2]
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        lm = landmarks_from_result(res)
        state = {"reps": self.reps, "cue": "", "view": None, "phase": self.phase, "person": lm is not None}
        if lm is None:
            self._say("Step into the frame", now, 4)
            self._hud(frame, "Step into the frame so your whole body is visible", RED)
            return frame, state

        self.ema = lm if self.ema is None else 0.5 * self.ema + 0.5 * lm
        self.hist.append(self.ema.copy())
        arr = np.array(self.hist)
        xy = K.to_xy(arr, w / h)
        view = self.forced_view or K.detect_view(xy, self.cfg["capture_quality"]["side_view_ratio"])[0]
        ang = {k: float(v[-1]) for k, v in K.compute_angles(xy).items()}
        H = K.body_height(xy)
        hip_y = (xy[:, K.L_HIP, 1] + xy[:, K.R_HIP, 1]) / 2
        drop = float((hip_y[-1] - np.percentile(hip_y, 5)) / H)   # 0 standing, ~0.2+ deep squat

        hot: set[int] = set()
        cue = ""
        near = "L" if self.ema[25, 3] >= self.ema[26, 3] else "R"
        if self.phase == "up" and drop > 0.10:
            self.phase, self.rep_depth, self.rep_knee = "down", drop, ang[f"knee_flex_{near}"]
        elif self.phase == "down":
            self.rep_depth = max(self.rep_depth, drop)
            self.rep_knee = max(self.rep_knee, ang[f"knee_flex_{near}"])
            if drop < 0.04:
                self.phase = "up"
                self.reps += 1
                if view == "side" and self.rep_knee < self.th["squat_tech"]["min_depth_knee_flex_deg"]:
                    cue = "Go a little lower next rep"
                else:
                    cue = f"Good rep! {self.reps}"
        if self.phase == "down":
            if view == "front":
                for s, joints in (("L", (23, 25, 27)), ("R", (24, 26, 28))):
                    if ang[f"fppa_{s}"] > self.th["knee_alignment"]["fppa_deg"]:
                        hot |= set(joints)
                        cue = f"Push your {'left' if s == 'L' else 'right'} knee out"
                lean = ang["trunk_lean"] - float(np.median(K.compute_angles(xy)["trunk_lean"]))
                if not cue and abs(lean) > self.th["trunk_hip"]["trunk_lean_deg"]:
                    hot |= {11, 12}
                    cue = "Keep your chest level"
            else:
                if ang["trunk_flex"] - ang[f"shin_{near}"] > self.th["squat_tech"]["trunk_shin_diff_deg"]:
                    hot |= {11, 12, 23, 24}
                    cue = "Chest up"
            if not cue and view == "side" and                     max(ang["heel_rise_L"], ang["heel_rise_R"]) > self.th["squat_tech"]["heel_rise_frac"] * 1.5:
                hot |= {29, 30}
                cue = "Keep your heels down"
        if cue:
            self._say(cue, now)
        draw_pose(frame, self.ema, hot)
        show = self.cue if now - self.cue_t < 2.5 else ""
        col = GREEN if show.startswith("Good") else RED if show else WHITE
        self._hud(frame, show or ("Squat when ready" if self.reps == 0 else ""), col)
        cv2.putText(frame, f"Reps: {self.reps}", (w - 170, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, WHITE, 3, cv2.LINE_AA)
        cv2.putText(frame, f"{view} view", (w - 170, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        state.update(reps=self.reps, cue=show, view=view, phase=self.phase, drop=round(drop, 3),
                     lm=np.round(self.ema[:, [0, 1, 3]], 4).tolist(), hot=sorted(hot))
        return frame, state

    @staticmethod
    def _hud(frame, text, col):
        if not text:
            return
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 56), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, text, (14, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)


def open_source(source: str):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source {source!r}")
    return cap


def main():
    ap = argparse.ArgumentParser(description="MoveSafe Live Coach (squats)")
    ap.add_argument("--source", default="0", help="webcam index or IP camera URL, e.g. http://192.168.1.5:8080/video")
    ap.add_argument("--view", choices=["front", "side"], default=None)
    ap.add_argument("--speak", action="store_true", help="speak cues (needs pyttsx3)")
    args = ap.parse_args()
    cap = open_source(args.source)
    coach = LiveSquatCoach(view=args.view, speak=args.speak)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out, _ = coach.process(frame)
            cv2.imshow("MoveSafe Live Coach (q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        coach.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
