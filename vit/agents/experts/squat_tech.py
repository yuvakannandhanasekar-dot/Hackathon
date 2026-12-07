"""Expert 8 - Squat technique (squat; side or front view).

In a side view: heel lift, chest falling forward relative to the shin
(trunk-shin angle difference) and insufficient depth. From the front only the
heel rise is recorded (not flagged), because heel height there is mostly
depth projection. Knee valgus at
the bottom is left to the knee-alignment expert so it is not double counted.
"""
from __future__ import annotations

from .base import Expert


class SquatTechniqueExpert(Expert):
    name = "squat_tech"
    parts = ("shoulder", "hip", "knee", "ankle", "heel")

    def evaluate(self, seq, movement, out):
        th = self.th
        side_view = seq.view == "side"
        near = self.near_side(seq)
        for ev in movement["events"]:
            rep_sl = slice(ev["i_start"], ev["i_end"] + 1)
            b = ev["i_bottom"]
            bsl = self.window(seq, b, 0.2)
            row = {"rep": ev["rep"]}
            heel = {s: self.peak(seq.a(f"heel_rise_{s}"), rep_sl) for s in ("L", "R")}
            row["heel_rise"] = round(max(v for v, _ in heel.values()), 3)
            # Heel height is only reliable side-on; from the front it is mostly depth projection.
            lifted = [s for s, (v, _) in heel.items() if v > th["heel_rise_frac"]] if side_view else []
            if lifted:
                s = lifted[0] if len(lifted) == 1 else "both"
                v, i = max(heel.values())
                self.flag(out, seq, "heel_lift", value=v, threshold=th["heel_rise_frac"], span=0.03,
                          side=s, rep=ev["rep"], frame=i,
                          text=f"heels rise {v * 100:.1f}% of body height")
            if side_view:
                diff = seq.a("trunk_flex") - seq.a(f"shin_{near}")
                v, i = self.peak(diff, bsl)
                row["trunk_shin_diff"] = round(v, 1)
                self.flag(out, seq, "excessive_forward_lean", value=v, threshold=th["trunk_shin_diff_deg"],
                          span=20, rep=ev["rep"], frame=i,
                          text=f"chest {v:.0f}° further forward than shins")
                depth, i = self.peak(seq.a(f"knee_flex_{near}"), bsl)
                row["depth_knee_flex"] = round(depth, 1)
                self.flag(out, seq, "insufficient_depth", value=depth, threshold=th["min_depth_knee_flex_deg"],
                          span=30, lower_is_worse=True, rep=ev["rep"], frame=i, cap=0.6,
                          text=f"knee bend {depth:.0f}° at the bottom (aim > {th['min_depth_knee_flex_deg']:.0f}°)")
            out["measures"].append(row)
        ms = out["measures"]
        out["summary"] = {"heel_rise_max": max(r["heel_rise"] for r in ms)}
        if side_view:
            out["summary"]["depth_min"] = min(r["depth_knee_flex"] for r in ms)
