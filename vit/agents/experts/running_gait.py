"""Expert 9 - Running gait (run; side view).

Overstriding (foot lands far ahead of the hips), low cadence and large
vertical bounce. A 5-10% cadence increase lowers impact forces, loading rates
and stride length (Heiderscheit et al. 2011), so the expert also outputs a
cadence target for the cadence coach.
"""
from __future__ import annotations

import numpy as np

from .. import kinematics as K
from .base import Expert


class RunningGaitExpert(Expert):
    name = "running_gait"
    parts = ("hip", "knee", "ankle", "heel")

    def evaluate(self, seq, movement, out):
        th = self.th
        xy = seq.xy
        hip_x = (xy[:, K.L_HIP, 0] + xy[:, K.R_HIP, 0]) / 2
        for ev in movement["events"]:
            i, s = ev["i_contact"], ev["foot"]
            ank = K.L_ANK if s == "L" else K.R_ANK
            ahead = float((xy[i, ank, 0] - hip_x[i]) * seq.facing / seq.leg)
            out["measures"].append({"rep": ev["rep"], "foot": s, "ankle_ahead": round(ahead, 3)})
            self.flag(out, seq, "overstride", value=ahead, threshold=th["overstride_frac"], span=0.15,
                      side=s, rep=ev["rep"], frame=i,
                      text=f"foot lands {ahead:.0%} of leg length ahead of hips")

        out["n_reps_by_side"] = {s: sum(1 for e in movement["events"] if e["foot"] == s) for s in ("L", "R")}
        cad = movement.get("cadence_spm")
        hip_y = (xy[:, K.L_HIP, 1] + xy[:, K.R_HIP, 1]) / 2 / seq.H
        contacts = [e["i_contact"] for e in movement["events"]]
        bounces = [float(np.ptp(hip_y[a:b + 1])) for a, b in zip(contacts[:-1], contacts[1:]) if b > a]
        bounce = float(np.median(bounces)) if bounces else 0.0
        mid = contacts[len(contacts) // 2] if contacts else 0
        if cad:
            self.flag(out, seq, "low_cadence", value=cad, threshold=th["low_cadence_spm"], span=20,
                      lower_is_worse=True, frame=mid, cap=0.6, global_flag=True,
                      text=f"{cad:.0f} steps/min (many runners do well at 165-180)")
        self.flag(out, seq, "vertical_bounce", value=bounce, threshold=th["vertical_osc_frac"], span=0.05,
                  frame=mid, cap=0.7, global_flag=True,
                  text=f"hips bounce {bounce * 100:.1f}% of body height each step")
        ms = out["measures"]
        out["summary"] = {"overstride_median": round(float(np.median([r["ankle_ahead"] for r in ms])), 3),
                          "bounce": round(bounce, 3)}
        if cad:
            out["summary"].update(cadence_spm=cad, target_spm=[round(cad * 1.05), round(cad * 1.10)])
