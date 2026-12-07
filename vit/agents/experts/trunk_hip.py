"""Expert 7 - Trunk & hip control (squat, landing, run; front view).

Lateral trunk lean (LESS counts trunk flexed to one side at contact as an
error), pelvic drop and hip shift during squats. Values are measured relative
to the clip's own baseline so a slightly tilted camera does not raise flags.
"""
from __future__ import annotations

import numpy as np

from .base import Expert, rep_anchor


class TrunkHipExpert(Expert):
    name = "trunk_hip"
    parts = ("shoulder", "hip")

    def evaluate(self, seq, movement, out):
        th = self.th
        lean = seq.a("trunk_lean") - np.median(seq.a("trunk_lean"))
        tilt = seq.a("pelvic_tilt") - np.median(seq.a("pelvic_tilt"))
        shift = seq.a("hip_shift")
        mv = movement["movement"]
        for ev in movement["events"]:
            anchor, sl = rep_anchor(movement, ev)
            half = 0.12 if mv == "run" else 0.25
            sl = sl or self.window(seq, anchor, half)
            abs_lean = np.abs(lean)
            v_lean, i_lean = self.peak(abs_lean, sl)
            v_tilt, i_tilt = self.peak(np.abs(tilt), sl)
            row = {"rep": ev["rep"], "trunk_lean": round(v_lean, 1), "pelvic_drop": round(v_tilt, 1)}
            side_lean = "L" if lean[i_lean] > 0 else "R"
            self.flag(out, seq, "lateral_trunk_lean", value=v_lean, threshold=th["trunk_lean_deg"], span=10,
                      side=side_lean, rep=ev["rep"], frame=i_lean,
                      text=f"trunk leans {v_lean:.0f}° to the {'left' if side_lean == 'L' else 'right'}")
            side_drop = "L" if tilt[i_tilt] > 0 else "R"
            self.flag(out, seq, "pelvic_drop", value=v_tilt, threshold=th["pelvic_drop_deg"], span=5,
                      side=side_drop, rep=ev["rep"], frame=i_tilt, cap=0.8,
                      text=f"{'left' if side_drop == 'L' else 'right'} hip drops {v_tilt:.0f}°")
            if mv == "squat":
                base = shift[ev["i_start"]]
                d = shift[sl] - base
                j = int(np.argmax(np.abs(d)))
                v = float(abs(d[j]))
                row["hip_shift"] = round(v, 3)
                side = "L" if d[j] > 0 else "R"
                self.flag(out, seq, "hip_shift", value=v, threshold=th["hip_shift_frac"], span=0.15,
                          side=side, rep=ev["rep"], frame=sl.start + j, cap=0.8,
                          text=f"hips shift {v:.0%} of hip width to the {'left' if side == 'L' else 'right'}")
            out["measures"].append(row)
        ms = out["measures"]
        out["summary"] = {"trunk_lean_max": max(r["trunk_lean"] for r in ms),
                          "pelvic_drop_max": max(r["pelvic_drop"] for r in ms)}
