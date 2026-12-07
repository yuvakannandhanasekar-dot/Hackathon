"""Agent 1 - Capture Quality.

Gatekeeper before analysis: makes sure the clip can be analysed and, if not,
tells the user exactly how to re-film. Uses frame statistics gathered during
the single video pass (brightness, Laplacian sharpness, camera shift via phase
correlation) and landmark visibility. Also detects the camera view (front vs
side) from the shoulder/hip width relative to torso height.
"""
from __future__ import annotations

import numpy as np

from . import kinematics as K
from .base import BaseAgent

# Landmarks that must be in frame for a full-body screen.
BODY = {"head": [0], "shoulders": [11, 12], "hips": [23, 24], "knees": [25, 26],
        "ankles": [27, 28], "feet": [29, 30, 31, 32]}

FIXES = {
    "feet": "Step back or tilt the phone down so your feet are fully visible.",
    "ankles": "Step back or tilt the phone down so your feet are fully visible.",
    "head": "Step back or tilt the phone up so your head is in the frame.",
    "shoulders": "Step back so your upper body is in the frame.",
    "knees": "Make sure nothing blocks your legs (no bags or chairs in front).",
    "hips": "Make sure your hips are visible; avoid very loose clothing if possible.",
}


def _part_ok(lm: np.ndarray, margin: float = 0.005) -> np.ndarray:
    """Per frame: every landmark of the part inside the image and at least one clearly seen.

    MediaPipe extrapolates landmarks that fall outside the image, so coordinates
    outside [0, 1] are the reliable sign of a body part being cut off. Foot
    landmarks often have modest visibility scores even when in view, so one
    visible landmark per part is enough.
    """
    x, y, v = lm[..., 0], lm[..., 1], lm[..., 3]
    inside = ((x > margin) & (x < 1 - margin) & (y > margin) & (y < 1 - margin)).all(axis=1)
    return inside & (v.max(axis=1) > 0.5)


class CaptureQualityAgent(BaseAgent):
    name = "capture_quality"

    def run(self, lm: np.ndarray, present: np.ndarray, fps: float, aspect: float,
            brightness: np.ndarray | None = None, sharpness: np.ndarray | None = None,
            shake: np.ndarray | None = None) -> dict:
        c = self.config["capture_quality"]
        checks, fixes, warnings = {}, [], []
        n = len(present)
        duration = n / max(fps, 1e-6)

        checks["duration"] = c["min_duration_s"] <= duration <= c["max_duration_s"]
        if duration < c["min_duration_s"]:
            fixes.append(f"The clip is only {duration:.1f} s. Record 5-10 seconds with at least 2-3 reps.")
        elif duration > c["max_duration_s"]:
            fixes.append(f"The clip is {duration:.0f} s long. Trim it to 5-10 seconds (max {c['max_duration_s']:.0f} s).")

        checks["fps"] = fps >= c["min_fps"]
        if not checks["fps"]:
            warnings.append(f"Frame rate is {fps:.0f} fps. Use the normal video mode (30 fps or more) for fast moves.")

        detected = float(present.mean()) if n else 0.0
        checks["person"] = detected >= 0.6
        if not checks["person"]:
            fixes.append("We could not see a person in most of the clip. Stand 2-3 m from the phone, "
                         "facing it or side-on, with your whole body in view.")

        visible_share = 0.0
        if present.any():
            pl = lm[present]
            part_ok = {p: _part_ok(pl[:, idx]) for p, idx in BODY.items()}
            full = np.all(np.stack(list(part_ok.values()), axis=1), axis=1)
            visible_share = float(full.mean())
            checks["full_body"] = visible_share >= c["min_body_visible"]
            if not checks["full_body"]:
                worst = min(part_ok, key=lambda p: part_ok[p].mean())
                fixes.append(FIXES[worst])
            xy = K.to_xy(pl, aspect)
            body_frac = K.body_height(xy) / 1.0  # y is normalised to frame height
            if body_frac < 0.35:
                warnings.append("You look small in the frame. Move closer so your body fills about "
                                "two-thirds of the frame height.")
        else:
            checks["full_body"] = False

        if brightness is not None and len(brightness):
            b = float(np.median(brightness))
            checks["light"] = b >= c["min_brightness"]
            if not checks["light"]:
                fixes.append("The video is too dark. Turn on a light or face a window.")
        if sharpness is not None and len(sharpness):
            s = float(np.median(sharpness))
            checks["sharp"] = s >= c["min_sharpness"]
            if not checks["sharp"]:
                warnings.append("The video looks blurry. Wipe the lens and keep the phone still.")
        if shake is not None and len(shake) > 1:
            sh = float(np.median(shake[1:]))
            checks["steady"] = sh <= c["max_shake_px"]
            if not checks["steady"]:
                warnings.append("The camera is moving. Prop the phone on something steady "
                                "(a tripod or a water bottle) at hip height.")

        view, ratio = "front", 0.0
        if present.sum() >= 5:
            view, ratio = K.detect_view(K.to_xy(lm[present], aspect), c["side_view_ratio"])

        critical = ("duration", "person", "full_body", "light")
        passed = all(checks.get(k, True) for k in critical)
        return {"pass": passed, "checks": checks, "fixes": fixes, "warnings": warnings,
                "view": view, "view_ratio": round(ratio, 3), "duration_s": round(duration, 2),
                "fps": round(fps, 1), "person_detected": round(detected, 3),
                "full_body_share": round(visible_share, 3)}

    def mock_output(self, *a, **k) -> dict:
        return {"pass": True, "checks": {}, "fixes": [], "warnings": [], "view": "front",
                "view_ratio": 0.8, "duration_s": 8.0, "fps": 30.0, "person_detected": 1.0,
                "full_body_share": 0.96}
