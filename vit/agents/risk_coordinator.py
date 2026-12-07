"""Agent 11 - Risk Scoring Coordinator.

Turns expert flags and router weights into one clear, honest result
(contract 4).

* Consistency: a flag (same pattern, same side) must appear in at least 2 of 3
  reps to count; one-off flags are reported as "occasional" notes only.
  Clip-level flags (cadence, bounce) are exempt.
* Score: a weighted noisy-OR of each expert's worst consistent severity,
  ``1 - prod(1 - w_i * s_i)`` with gate weights scaled so the top expert has
  w = 1. One strong finding from the most relevant expert is enough for HIGH,
  and further findings push the score up without exceeding 1. (A plain
  weighted sum would dilute a clear knee-valgus finding just because other
  experts were also routed.)
* Confidence: gate-weighted landmark quality x rep consistency (x0.85 for a
  single rep).
* Levels: LOW < 0.35 <= MODERATE < 0.60 <= HIGH.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median

from .base import BaseAgent, flag_label
from .router import EXPERT_LABELS


class RiskCoordinatorAgent(BaseAgent):
    name = "risk_coordinator"

    def run(self, expert_outputs: dict[str, dict], routing: dict, movement: dict, view: str) -> dict:
        cc = self.config["coordinator"]
        weights = routing["weights"]
        wmax = max(weights.values()) if weights else 1.0
        flags, occasional, consistencies = [], [], []
        expert_sev, quality = {}, {}

        for name, out in expert_outputs.items():
            if not out.get("applicable") or name not in weights:
                continue
            quality[name] = out["quality"]
            n_reps = max(1, out.get("n_reps", 1))
            groups = defaultdict(list)
            for f in out["flags"]:
                groups[(f["id"], f["side"])].append(f)
            best = 0.0
            by_side = out.get("n_reps_by_side", {})
            for (fid, side), occ in groups.items():
                reps = sorted({f["rep"] for f in occ})
                n_side = max(1, by_side.get(side, n_reps))
                frac = 1.0 if occ[0].get("global") else min(1.0, len(reps) / n_side)
                worst = max(occ, key=lambda f: f["severity"])
                item = {"id": fid, "side": side, "expert": name, "label": flag_label(fid, side),
                        "severity": round(median(f["severity"] for f in occ), 3),
                        "reps": reps, "n_reps": n_side, "consistency": round(frac, 2),
                        "value": worst["value"], "value_num": worst.get("value_num"),
                        "t": worst["t"], "keyframe": worst["keyframe"], "frame": worst.get("frame", 0),
                        "weight": weights[name]}
                if frac >= cc["consistency"] or n_side <= 1 or occ[0].get("global"):
                    flags.append(item)
                    consistencies.append(frac)
                    best = max(best, item["severity"])
                else:
                    occasional.append(item)
            expert_sev[name] = best

        score = 1.0
        for name, s in expert_sev.items():
            score *= 1.0 - (weights[name] / wmax) * s
        score = 1.0 - score if expert_sev else 0.0

        if quality:
            q = sum(weights[n] * quality[n] for n in quality) / sum(weights[n] for n in quality)
        else:
            q = 0.0
        consistency = sum(consistencies) / len(consistencies) if consistencies else 1.0
        n_units = len(movement.get("events", []))
        confidence = q * consistency * (0.85 if n_units < 2 else 1.0)

        level = "LOW" if score < cc["low_max"] else "MODERATE" if score < cc["moderate_max"] else "HIGH"
        flags.sort(key=lambda f: -(f["weight"] / wmax) * f["severity"])
        worst = flags[0] if flags else None

        skipped = [{"expert": s["expert"], "label": EXPERT_LABELS.get(s["expert"], s["expert"]),
                    "reason": s["reason"], "hint": s.get("hint")} for s in routing["skipped"]]
        not_applicable = [{"expert": n, "label": EXPERT_LABELS.get(n, n), "reason": o.get("reason", "")}
                          for n, o in expert_outputs.items() if not o.get("applicable")]
        next_steps = [s["hint"] for s in skipped if s.get("hint")]
        summary = {n: o.get("summary", {}) for n, o in expert_outputs.items() if o.get("applicable")}

        return {
            "risk_level": level, "score": round(score, 3), "confidence": round(confidence, 3),
            "movement": movement["movement"], "movement_confidence": movement.get("confidence"),
            "view": view, "n_reps": n_units, "flags": flags, "occasional": occasional,
            "weights": weights, "expert_severity": {k: round(v, 3) for k, v in expert_sev.items()},
            "skipped": skipped, "not_applicable": not_applicable, "next_steps": next_steps,
            "worst": None if not worst else {"label": worst["label"], "t": worst["t"],
                                             "keyframe": worst["keyframe"], "frame": worst["frame"],
                                             "rep": worst["reps"][-1] if worst["reps"] else 1},
            "metrics": summary, "cadence_spm": movement.get("cadence_spm"),
        }

    def mock_output(self, *a, **k) -> dict:
        return {"risk_level": "HIGH", "score": 0.68, "confidence": 0.86, "movement": "landing",
                "movement_confidence": 0.93, "view": "front", "n_reps": 3,
                "flags": [{"id": "dynamic_knee_valgus", "side": "L", "expert": "knee_alignment",
                           "label": flag_label("dynamic_knee_valgus", "L"), "severity": 0.72,
                           "reps": [2, 3], "n_reps": 3, "consistency": 0.67, "value": "FPPA 16°",
                           "value_num": 16.0, "t": 1.38, "keyframe": 41, "frame": 41, "weight": 0.44}],
                "occasional": [], "weights": {"knee_alignment": 0.44, "trunk_hip": 0.29, "symmetry": 0.27},
                "expert_severity": {"knee_alignment": 0.72, "trunk_hip": 0.0, "symmetry": 0.0},
                "skipped": [{"expert": "landing_mech", "label": "Landing mechanics",
                             "reason": "needs side view", "hint": "record a side view to check how softly you land"}],
                "not_applicable": [], "next_steps": ["record a side view to check how softly you land"],
                "worst": {"label": "Knee caving in (left)", "t": 1.38, "keyframe": 41, "frame": 41, "rep": 3},
                "metrics": {"knee_alignment": {"fppa_L_max": 16.0}}, "cadence_spm": None}
