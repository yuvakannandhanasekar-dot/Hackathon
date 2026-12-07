"""Expert 6 - Landing mechanics (landing; side view).

Stiff landing per the Landing Error Scoring System (LESS): knee flexion below
30 deg at initial contact is an error; little knee bend after contact
(displacement < 45 deg) and an upright trunk at max knee flexion also mark a
stiff, high-load landing.
"""
from __future__ import annotations

from .base import Expert


class LandingMechanicsExpert(Expert):
    name = "landing_mech"
    parts = ("shoulder", "hip", "knee", "ankle")

    def evaluate(self, seq, movement, out):
        th = self.th
        s = self.near_side(seq)
        kf, trunk = seq.a(f"knee_flex_{s}"), seq.a("trunk_flex")
        for ev in movement["events"]:
            ic = ev["i_contact"]
            sl = slice(ic, ev["i_end"] + 1)
            kf_ic = float(kf[ic])
            kf_max, i_max = self.peak(kf, sl)
            disp = kf_max - kf_ic
            tr = float(trunk[i_max])
            out["measures"].append({"rep": ev["rep"], "knee_flex_ic": round(kf_ic, 1),
                                    "knee_flex_max": round(kf_max, 1), "knee_disp": round(disp, 1),
                                    "trunk_flex_at_max": round(tr, 1)})
            self.flag(out, seq, "stiff_landing", value=kf_ic, threshold=th["knee_flex_ic_deg"], span=20,
                      lower_is_worse=True, rep=ev["rep"], frame=ic,
                      text=f"knee bend at contact {kf_ic:.0f}° (aim > {th['knee_flex_ic_deg']:.0f}°)")
            self.flag(out, seq, "limited_knee_bend", value=disp, threshold=th["knee_disp_deg"], span=25,
                      lower_is_worse=True, rep=ev["rep"], frame=i_max,
                      text=f"knee bends only {disp:.0f}° after contact (aim > {th['knee_disp_deg']:.0f}°)")
            self.flag(out, seq, "upright_trunk_landing", value=tr, threshold=th["trunk_flex_deg"], span=10,
                      lower_is_worse=True, rep=ev["rep"], frame=i_max, cap=0.7,
                      text=f"trunk bend {tr:.0f}° at deepest point (aim > {th['trunk_flex_deg']:.0f}°)")
        ms = out["measures"]
        out["summary"] = {"knee_flex_ic_min": min(r["knee_flex_ic"] for r in ms),
                          "knee_disp_min": min(r["knee_disp"] for r in ms)}
