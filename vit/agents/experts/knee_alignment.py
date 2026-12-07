"""Expert 5 - Knee alignment (squat, landing; front view).

Dynamic knee valgus: the knee moves toward the midline relative to the
hip-ankle line. Measured as the frontal plane projection angle (FPPA) and the
knee:ankle separation ratio around max knee flexion (Mizner et al.); valgus on
landing predicted ACL injury in a 3-year study (Numata et al. 2018).
Flag: FPPA > 10 deg or knee:ankle ratio < 0.8.
"""
from __future__ import annotations

from .base import Expert, rep_anchor


class KneeAlignmentExpert(Expert):
    name = "knee_alignment"
    parts = ("hip", "knee", "ankle")

    def evaluate(self, seq, movement, out):
        th = self.th
        for ev in movement["events"]:
            anchor, sl = rep_anchor(movement, ev)
            sl = sl or self.window(seq, anchor, 0.3)
            row = {"rep": ev["rep"]}
            flagged = False
            for s in ("L", "R"):
                val, i = self.peak(seq.a(f"fppa_{s}"), sl)
                row[f"fppa_{s}"] = round(val, 1)
                flagged |= self.flag(out, seq, "dynamic_knee_valgus", value=val, threshold=th["fppa_deg"],
                                     span=th["fppa_span"], side=s, rep=ev["rep"], frame=i,
                                     text=f"FPPA {val:.0f}° ({'left' if s == 'L' else 'right'} knee)")
            ratio, i = self.peak(seq.a("knee_ankle_ratio"), sl, "min")
            row["knee_ankle_ratio"] = round(ratio, 2)
            if not flagged:
                worse = "L" if row["fppa_L"] >= row["fppa_R"] else "R"
                self.flag(out, seq, "dynamic_knee_valgus", value=ratio, threshold=th["knee_ankle_ratio"],
                          span=0.3, lower_is_worse=True, side=worse, rep=ev["rep"], frame=i,
                          text=f"knee:ankle ratio {ratio:.2f}")
            out["measures"].append(row)
        ms = out["measures"]
        out["summary"] = {"fppa_L_max": max(r["fppa_L"] for r in ms), "fppa_R_max": max(r["fppa_R"] for r in ms),
                          "knee_ankle_ratio_min": min(r["knee_ankle_ratio"] for r in ms)}
