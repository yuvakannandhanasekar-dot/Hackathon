"""Agent 4 - MoE-style gating router (blueprint section 3.3).

Like the gating network of a Mixture-of-Experts model, it decides which risk
experts handle a clip and how much each one counts:

1. Eligibility (sparse routing): keep experts whose movements include the
   detected movement and whose views include the detected view.
2. Quality: mean visibility of the landmarks the expert needs; drop experts
   below Q_MIN.
3. Weights: softmax(log(prior) + beta * quality).

Skipped experts are reported with a reason and a hint that tells the user how
to unlock them (e.g. "record a side view to check landing softness").
"""
from __future__ import annotations

import math

from .base import BaseAgent, MOVEMENT_LABELS

EXPERT_LABELS = {
    "knee_alignment": "Knee alignment",
    "landing_mech": "Landing mechanics",
    "trunk_hip": "Trunk & hip control",
    "squat_tech": "Squat technique",
    "running_gait": "Running gait",
    "symmetry": "Left-right symmetry",
}

UNLOCK_HINTS = {
    "knee_alignment": "record a front view to check whether your knees cave in",
    "landing_mech": "record a side view to check how softly you land",
    "trunk_hip": "record a front view to check trunk and hip control",
    "squat_tech": "record a squat to check squat technique",
    "running_gait": "record a side view while running to check your stride",
    "symmetry": "record a front view to compare your left and right sides",
}


def route(movement: str, view: str, visibility: dict[str, float], experts: dict,
          beta: float = 3.0, q_min: float = 0.5) -> tuple[dict[str, float], list[dict], dict[str, float]]:
    """Pure gating function: returns (weights, skipped, quality)."""
    logits, skipped, quality = {}, [], {}
    for name, spec in experts.items():
        moves, views, parts, prior = spec["movements"], spec["views"], spec["parts"], spec["prior"]
        if movement not in moves:
            skipped.append({"expert": name, "reason": f"not used for {MOVEMENT_LABELS.get(movement, movement).lower()}",
                            "hint": None})
            continue
        if view not in views:
            need = " or ".join(views)
            skipped.append({"expert": name, "reason": f"needs {need} view", "hint": UNLOCK_HINTS[name]})
            continue
        q = sum(visibility.get(p, 0.0) for p in parts) / len(parts)
        quality[name] = round(q, 3)
        if q < q_min:
            worst = min(parts, key=lambda p: visibility.get(p, 0.0))
            skipped.append({"expert": name, "reason": f"{worst}s not clearly visible ({q:.2f})",
                            "hint": f"make sure your {worst}s are in frame and well lit"})
            continue
        logits[name] = math.log(prior) + beta * q
    if not logits:
        return {}, skipped, quality
    m = max(logits.values())
    z = sum(math.exp(v - m) for v in logits.values())
    weights = {n: round(math.exp(v - m) / z, 4) for n, v in logits.items()}
    return weights, skipped, quality


class RouterAgent(BaseAgent):
    name = "router"

    def run(self, movement: str, view: str, visibility: dict[str, float]) -> dict:
        rc = self.config["router"]
        weights, skipped, quality = route(movement, view, visibility, rc["experts"],
                                          rc["beta"], rc["q_min"])
        return {"weights": weights, "skipped": skipped, "quality": quality,
                "movement": movement, "view": view}

    def mock_output(self, *a, **k) -> dict:
        return {"weights": {"knee_alignment": 0.44, "trunk_hip": 0.29, "symmetry": 0.27},
                "skipped": [{"expert": "landing_mech", "reason": "needs side view",
                             "hint": UNLOCK_HINTS["landing_mech"]}],
                "quality": {"knee_alignment": 0.92, "trunk_hip": 0.9, "symmetry": 0.92},
                "movement": "landing", "view": "front"}
