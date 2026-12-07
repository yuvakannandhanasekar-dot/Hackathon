"""Expert 10 - Left-right symmetry (squat, landing; front view).

Asymmetric loading: one knee caves more than the other (left-right FPPA
difference > 8 deg) and, on landings, feet touching down at different times
(> 50 ms apart).
"""
from __future__ import annotations

from .base import Expert, rep_anchor


class SymmetryExpert(Expert):
    name = "symmetry"
    parts = ("hip", "knee", "ankle")

    def evaluate(self, seq, movement, out):
        th = self.th
        for ev in movement["events"]:
            anchor, sl = rep_anchor(movement, ev)
            sl = sl or self.window(seq, anchor, 0.3)
            fl, il = self.peak(seq.a("fppa_L"), sl)
            fr, ir = self.peak(seq.a("fppa_R"), sl)
            diff = abs(fl - fr)
            worse, i = ("L", il) if fl > fr else ("R", ir)
            row = {"rep": ev["rep"], "fppa_diff": round(diff, 1)}
            self.flag(out, seq, "asymmetric_knee_valgus", value=diff, threshold=th["fppa_diff_deg"], span=10,
                      side=worse, rep=ev["rep"], frame=i,
                      text=f"{'left' if worse == 'L' else 'right'} knee angle {diff:.0f}° more than the other")
            if movement["movement"] == "landing":
                dt = abs(ev["contact_L"] - ev["contact_R"]) * 1000
                row["contact_diff_ms"] = round(dt)
                later = "L" if ev["contact_L"] > ev["contact_R"] else "R"
                self.flag(out, seq, "uneven_landing_timing", value=dt, threshold=th["contact_diff_ms"], span=60,
                          side=later, rep=ev["rep"], frame=ev["i_contact"], cap=0.7,
                          text=f"{'left' if later == 'L' else 'right'} foot lands {dt:.0f} ms later")
            out["measures"].append(row)
        ms = out["measures"]
        out["summary"] = {"fppa_diff_max": max(r["fppa_diff"] for r in ms)}
