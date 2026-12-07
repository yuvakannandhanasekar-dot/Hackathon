"""Common interface for the six risk experts (agents 5-10).

Each expert receives the pose sequence and the movement events, and returns
contract 3::

    {"expert": "knee_alignment", "applicable": true, "quality": 0.92,
     "flags": [{"id": "dynamic_knee_valgus", "side": "L", "rep": 1, "severity": 0.72,
                "value": "FPPA 16 deg", "t": 1.38, "keyframe": 41}],
     "measures": [{"rep": 1, "fppa_L": 16.0, ...}], "n_reps": 3, "summary": {...}}

It never raises on missing landmarks or odd clips: it sets applicable=false
and gives the reason instead.
"""
from __future__ import annotations

import numpy as np

from ..base import BaseAgent, PARTS, make_flag, severity
from ..pose_kinematics import PoseSequence


class Expert(BaseAgent):
    name = "expert"
    parts: tuple[str, ...] = ()

    def run(self, seq: PoseSequence, movement: dict) -> dict:
        q = float(np.mean([seq.visibility.get(p, 0.0) for p in self.parts])) if self.parts else 1.0
        out = {"expert": self.name, "applicable": True, "quality": round(q, 3), "flags": [],
               "measures": [], "n_reps": len(movement.get("events", [])), "summary": {}}
        if not movement.get("events"):
            out.update(applicable=False, reason="no reps, landings or strides were found")
            return out
        try:
            self.th = self.config["thresholds"][self.name]
            self.evaluate(seq, movement, out)
        except Exception as exc:  # never break the pipeline
            out.update(applicable=False, reason=f"could not measure: {exc}", flags=[])
        return out

    def evaluate(self, seq: PoseSequence, movement: dict, out: dict) -> None:  # pragma: no cover
        raise NotImplementedError

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def window(seq: PoseSequence, center: int, half_s: float = 0.15) -> slice:
        w = max(1, int(round(half_s * seq.fps)))
        return slice(max(0, center - w), min(seq.T, center + w + 1))

    @staticmethod
    def peak(arr: np.ndarray, sl: slice, mode: str = "max") -> tuple[float, int]:
        seg = arr[sl]
        j = int(np.argmax(seg) if mode == "max" else np.argmin(seg))
        return float(seg[j]), sl.start + j

    @staticmethod
    def near_side(seq: PoseSequence) -> str:
        """Leg closest to the camera in a side view (higher knee visibility)."""
        return "L" if seq.lm[:, PARTS["knee"][0], 3].mean() >= seq.lm[:, PARTS["knee"][1], 3].mean() else "R"

    def flag(self, out: dict, seq: PoseSequence, flag_id: str, *, value: float, threshold: float,
             span: float, lower_is_worse: bool = False, side: str = "-", rep: int = 1, frame: int = 0,
             text: str, cap: float = 1.0, global_flag: bool = False) -> bool:
        sev = severity(value, threshold, span, lower_is_worse=lower_is_worse) * cap
        if sev <= 0:
            return False
        f = make_flag(flag_id, side=side, rep=rep, severity=sev, value=text,
                      t=seq.time_of(frame), keyframe=seq.keyframe_of(frame), value_num=value)
        f["frame"] = int(frame)
        if global_flag:
            f["global"] = True
        out["flags"].append(f)
        return True


def rep_anchor(movement: dict, ev: dict) -> tuple[int, slice | None]:
    """Reference frame and search window for one event of any movement."""
    m = movement["movement"]
    if m == "squat":
        return ev["i_bottom"], None
    if m == "landing":
        return ev["i_max"], slice(ev["i_contact"], ev["i_end"] + 1)
    return ev["i_contact"], None
