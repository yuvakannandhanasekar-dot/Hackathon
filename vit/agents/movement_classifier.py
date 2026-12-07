"""Agent 3 - Movement Classifier.

Recognises the movement (squat / landing / run) from the hip-centre and ankle
trajectories and splits it into analysable units (contract 2):

* squat   - reps with start, bottom, end
* landing - initial contact (per foot), max knee flexion, end
* run     - foot contacts (strides) and cadence

Rules (no training): alternating ankle lift = run; a flight phase with both
ankles off the ground followed by contact = landing; large vertical hip travel
with feet planted = squat. A user's movement choice overrides the guess.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from . import kinematics as K
from .base import BaseAgent
from .pose_kinematics import PoseSequence


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) for each run of True values."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def signals(seq: PoseSequence) -> dict[str, np.ndarray]:
    """Height-normalised trajectories used for classification and events."""
    xy, H = seq.xy, seq.H
    hip_y = (xy[:, K.L_HIP, 1] + xy[:, K.R_HIP, 1]) / 2 / H
    hip_x = (xy[:, K.L_HIP, 0] + xy[:, K.R_HIP, 0]) / 2 / H
    lifts = {}
    for s, ank, heel, toe in (("L", K.L_ANK, K.L_HEEL, K.L_FOOT), ("R", K.R_ANK, K.R_HEEL, K.R_FOOT)):
        # lowest point of the foot: a foot with heel up but toes down is still on the ground
        y = np.maximum(np.maximum(xy[:, ank, 1] - 0.0, xy[:, heel, 1]), xy[:, toe, 1])
        ground = np.percentile(y, 95)
        lifts[s] = (ground - y) / H
    return {"hip_y": hip_y, "hip_x": hip_x, "lift_L": lifts["L"], "lift_R": lifts["R"]}


class MovementClassifierAgent(BaseAgent):
    name = "movement_classifier"

    def run(self, seq: PoseSequence, override: str | None = None) -> dict:
        cc = self.config["classifier"]
        sig = signals(seq)
        guess, conf, why = self.classify(sig, seq.fps, cc)
        movement = override if override in ("squat", "landing", "run") else guess
        if override and override != guess:
            conf = 0.6
            why = f"user selected {override} (auto-detect suggested {guess})"
        events = {"squat": self.squat_events, "landing": self.landing_events,
                  "run": self.run_events}[movement](seq, sig, cc)
        out = {"movement": movement, "confidence": round(float(conf), 2),
               "auto_guess": guess, "reason": why, "events": events}
        if movement == "run":
            out["cadence_spm"] = self.cadence(events)
        return out

    def mock_output(self, seq=None, override=None) -> dict:
        return {"movement": "landing", "confidence": 0.93, "auto_guess": "landing", "reason": "mock",
                "events": [{"rep": 1, "initial_contact": 1.23, "max_knee_flex": 1.41, "end": 1.80,
                            "i_contact": 37, "i_max": 42, "i_end": 54,
                            "contact_L": 1.23, "contact_R": 1.23}]}

    # ------------------------------------------------------------ classify
    @staticmethod
    def classify(sig: dict, fps: float, cc: dict) -> tuple[str, float, str]:
        lL, lR, hip_y = sig["lift_L"], sig["lift_R"], sig["hip_y"]
        amp_L, amp_R = np.percentile(lL, 95), np.percentile(lR, 95)
        corr = float(np.corrcoef(lL, lR)[0, 1]) if lL.std() > 1e-6 and lR.std() > 1e-6 else 0.0
        both_off = np.minimum(lL, lR) > cc["flight_min_height"]
        flights = [r for r in _runs(both_off) if r[1] - r[0] >= max(2, int(0.08 * fps))]
        hip_range = float(np.percentile(hip_y, 98) - np.percentile(hip_y, 2))

        if min(amp_L, amp_R) > cc["run_min_ankle_amp"] and corr < cc["run_max_ankle_corr"]:
            return "run", min(0.97, 0.6 + 0.4 * abs(corr)), \
                f"feet lift alternately (left/right correlation {corr:.2f})"
        if flights and corr > 0.3:
            return "landing", min(0.95, 0.7 + 0.08 * len(flights)), \
                f"{len(flights)} flight phase(s) with both feet off the ground"
        if hip_range > cc["squat_min_depth"]:
            return "squat", min(0.95, 0.6 + hip_range), \
                f"hips travel {hip_range:.0%} of body height with feet planted"
        if flights:
            return "landing", 0.55, "flight phase found"
        return "squat", 0.4, "little movement detected; assuming squat"

    # -------------------------------------------------------------- events
    @staticmethod
    def squat_events(seq: PoseSequence, sig: dict, cc: dict) -> list[dict]:
        hip_y = sig["hip_y"]
        prom = max(0.02, 0.5 * (np.percentile(hip_y, 98) - np.percentile(hip_y, 2)))
        bottoms, _ = find_peaks(hip_y, prominence=prom, distance=max(1, int(0.8 * seq.fps)))
        events = []
        for k, b in enumerate(bottoms):
            lo = bottoms[k - 1] if k > 0 else 0
            hi = bottoms[k + 1] if k + 1 < len(bottoms) else seq.T - 1
            start = lo + int(np.argmin(hip_y[lo:b + 1]))
            end = b + int(np.argmin(hip_y[b:hi + 1]))
            events.append({"rep": k + 1, "start": seq.time_of(start), "bottom": seq.time_of(b),
                           "end": seq.time_of(end), "i_start": int(start), "i_bottom": int(b),
                           "i_end": int(end)})
        return events

    @staticmethod
    def landing_events(seq: PoseSequence, sig: dict, cc: dict) -> list[dict]:
        thr = cc["flight_min_height"]
        lL, lR, hip_y = sig["lift_L"], sig["lift_R"], sig["hip_y"]
        down_thr = thr * 0.5
        both_off = np.minimum(lL, lR) > thr
        flights = [r for r in _runs(both_off) if r[1] - r[0] >= max(2, int(0.08 * seq.fps))]
        events = []
        win = max(3, int(0.45 * seq.fps))
        for k, (_, f_end) in enumerate(flights):
            if f_end >= seq.T - 3:
                continue
            # per-foot initial contact: first frame at/after flight end with the foot down
            ic = {}
            for s, lift in (("L", lL), ("R", lR)):
                j = f_end
                while j < seq.T - 1 and lift[j] > down_thr:
                    j += 1
                ic[s] = j
            i_contact = min(ic.values())
            nxt = flights[k + 1][0] if k + 1 < len(flights) else seq.T
            hi = min(seq.T, i_contact + win, nxt)
            i_max = i_contact + int(np.argmax(hip_y[i_contact:hi]))
            i_end = min(seq.T - 1, hi - 1)
            events.append({"rep": len(events) + 1, "initial_contact": seq.time_of(i_contact),
                           "max_knee_flex": seq.time_of(i_max), "end": seq.time_of(i_end),
                           "contact_L": seq.time_of(ic["L"]), "contact_R": seq.time_of(ic["R"]),
                           "i_contact": int(i_contact), "i_max": int(i_max), "i_end": int(i_end)})
        return events

    @staticmethod
    def run_events(seq: PoseSequence, sig: dict, cc: dict) -> list[dict]:
        events = []
        for s in ("L", "R"):
            lift = sig[f"lift_{s}"]
            amp = np.percentile(lift, 95)
            down = lift < max(0.012, 0.12 * amp)
            for a, _ in _runs(down):
                if a == 0:
                    continue
                events.append({"foot": s, "contact": seq.time_of(a), "i_contact": int(a)})
        events.sort(key=lambda e: e["i_contact"])
        for k, e in enumerate(events):
            e["rep"] = k + 1
        return events

    @staticmethod
    def cadence(events: list[dict]) -> float | None:
        if len(events) < 3:
            return None
        t = [e["contact"] for e in events]
        return round(60.0 * (len(t) - 1) / max(t[-1] - t[0], 1e-6), 1)
