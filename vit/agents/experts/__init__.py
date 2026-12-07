"""The six biomechanical risk experts behind the gating router."""
from .knee_alignment import KneeAlignmentExpert
from .landing_mech import LandingMechanicsExpert
from .running_gait import RunningGaitExpert
from .squat_tech import SquatTechniqueExpert
from .symmetry import SymmetryExpert
from .trunk_hip import TrunkHipExpert

EXPERT_CLASSES = {
    "knee_alignment": KneeAlignmentExpert,
    "landing_mech": LandingMechanicsExpert,
    "trunk_hip": TrunkHipExpert,
    "squat_tech": SquatTechniqueExpert,
    "running_gait": RunningGaitExpert,
    "symmetry": SymmetryExpert,
}

__all__ = ["EXPERT_CLASSES"]
