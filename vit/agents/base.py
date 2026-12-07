"""Shared data contracts, landmark indices, config loading and the BaseAgent.

The four data contracts follow blueprint section 4.5:

1. PoseSequence   - Pose & Kinematics agent -> everyone
2. MovementEvents - Movement Classifier -> router, experts
3. ExpertOutput   - each risk expert -> coordinator
4. RiskReport     - coordinator -> Qwen agents, UI, SQLite

They are plain dicts (JSON-serialisable) so every module and sample file can
exchange them without imports; the helpers here only build and read them.
"""
from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"

log = logging.getLogger("movesafe")

# MediaPipe Pose landmark indices (subject's own left/right).
LM = {
    "nose": 0,
    "left_eye": 2, "right_eye": 5, "left_ear": 7, "right_ear": 8,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot": 31, "right_foot": 32,
}
N_LANDMARKS = 33

# Body parts the router asks about -> landmark indices.
PARTS = {
    "shoulder": [11, 12],
    "hip": [23, 24],
    "knee": [25, 26],
    "ankle": [27, 28],
    "heel": [29, 30],
}

# Skeleton edges for drawing.
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

MOVEMENTS = ("squat", "landing", "run")
VIEWS = ("front", "side")

MOVEMENT_LABELS = {"squat": "Squat", "landing": "Jump-landing", "run": "Running"}

# Human-readable names for every flag an expert can raise.
FLAG_LABELS = {
    "dynamic_knee_valgus": "Knee caving in",
    "stiff_landing": "Stiff landing (straight knees at contact)",
    "limited_knee_bend": "Too little knee bend after landing",
    "upright_trunk_landing": "Upright trunk on landing",
    "lateral_trunk_lean": "Trunk leaning to one side",
    "pelvic_drop": "Hip dropping on one side",
    "hip_shift": "Hips shifting to one side",
    "heel_lift": "Heels lifting",
    "excessive_forward_lean": "Chest falling forward",
    "insufficient_depth": "Squat not deep enough",
    "overstride": "Overstriding (foot lands far ahead)",
    "low_cadence": "Low step rate",
    "vertical_bounce": "Too much bounce",
    "asymmetric_knee_valgus": "One knee caves more than the other",
    "uneven_landing_timing": "Feet land at different times",
}

SIDE_LABELS = {"L": "left", "R": "right", "both": "both sides", "-": ""}


@functools.lru_cache(maxsize=1)
def _load_config_cached(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: Path | str | None = None) -> dict:
    """Load config.yaml (re-read automatically when the file changes)."""
    p = Path(path or CONFIG_PATH)
    return _load_config_cached(str(p), p.stat().st_mtime)


def flag_label(flag_id: str, side: str = "-") -> str:
    label = FLAG_LABELS.get(flag_id, flag_id.replace("_", " ").capitalize())
    side_txt = SIDE_LABELS.get(side, "")
    return f"{label} ({side_txt})" if side_txt else label


def make_flag(flag_id: str, *, side: str = "-", rep: int = 1, severity: float,
              value: str, t: float, keyframe: int, value_num: float | None = None) -> dict:
    """Build one flag (part of contract 3)."""
    return {
        "id": flag_id, "side": side, "rep": int(rep),
        "severity": round(float(min(1.0, max(0.0, severity))), 3),
        "value": value, "value_num": None if value_num is None else round(float(value_num), 2),
        "t": round(float(t), 3), "keyframe": int(keyframe),
    }


def severity(value: float, threshold: float, span: float, *, lower_is_worse: bool = False) -> float:
    """Map how far a value crosses its threshold to a 0..1 severity.

    Just over the threshold gives 0.4, ``span`` beyond it gives 1.0.
    Returns 0 when the threshold is not crossed.
    """
    excess = (threshold - value) if lower_is_worse else (value - threshold)
    if excess <= 0:
        return 0.0
    return min(1.0, 0.4 + 0.6 * excess / max(span, 1e-6))


class BaseAgent:
    """Every agent has one public method (``run``) and a mock mode.

    In mock mode the agent returns canned output that matches its data
    contract, so the app and other agents can be built and demoed even when
    this module is broken.
    """

    name = "base"

    def __init__(self, config: dict | None = None, mock: bool = False):
        self.config = config or load_config()
        self.mock = mock

    def run(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def mock_output(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.mock:
            return self.mock_output(*args, **kwargs)
        return self.run(*args, **kwargs)
