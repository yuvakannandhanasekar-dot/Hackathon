"""End-to-end orchestration (blueprint section 4.3).

capture quality -> pose & kinematics -> movement classifier -> router ->
selected experts -> risk coordinator. The Qwen agents (explanation, plan,
progress) are called separately by the app so the risk card shows first.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .base import load_config
from .capture_quality import CaptureQualityAgent
from .experts import EXPERT_CLASSES
from .movement_classifier import MovementClassifierAgent
from .pose_kinematics import PoseKinematicsAgent, PoseSequence, VideoScan, scan_video
from .risk_coordinator import RiskCoordinatorAgent
from .router import RouterAgent


@dataclass
class Analysis:
    status: str                              # "ok" | "rejected"
    quality: dict
    seq: PoseSequence | None = None
    movement: dict | None = None
    routing: dict | None = None
    experts: dict = field(default_factory=dict)
    report: dict | None = None
    timings: dict = field(default_factory=dict)
    clip_id: str = "clip"
    synthetic: bool = False


def analyse_landmarks(lm: np.ndarray, present: np.ndarray, fps: float, aspect: float, *,
                      clip_id: str = "clip", movement: str | None = None, view: str | None = None,
                      stats: dict | None = None, cfg: dict | None = None) -> Analysis:
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    timings = {}
    quality = CaptureQualityAgent(cfg)(lm, present, fps, aspect, **(stats or {}))
    timings["quality"] = time.perf_counter() - t0
    if not quality["pass"]:
        return Analysis("rejected", quality, timings=timings, clip_id=clip_id)

    seq = PoseKinematicsAgent(cfg)(lm, present, fps, aspect, clip_id=clip_id,
                                   view=view if view in ("front", "side") else None)
    timings["kinematics"] = time.perf_counter() - t0
    mv = MovementClassifierAgent(cfg)(seq, override=movement if movement in ("squat", "landing", "run") else None)
    routing = RouterAgent(cfg)(mv["movement"], seq.view, seq.visibility)
    experts = {name: EXPERT_CLASSES[name](cfg)(seq, mv) for name in routing["weights"]}
    report = RiskCoordinatorAgent(cfg)(experts, routing, mv, seq.view)
    report["view_auto"] = quality["view"]
    report["view_ratio"] = round(seq.view_ratio, 3)
    timings["total"] = time.perf_counter() - t0
    return Analysis("ok", quality, seq, mv, routing, experts, report, timings, clip_id)


def analyse_video(path: str | Path, *, movement: str | None = None, view: str | None = None,
                  cfg: dict | None = None, progress: Callable[[float], None] | None = None,
                  duration_s: float | None = None) -> tuple[Analysis, VideoScan]:
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    scan = scan_video(path, cfg, progress=progress, duration_s=duration_s)
    t_pose = time.perf_counter() - t0
    res = analyse_landmarks(scan.lm, scan.present, scan.fps, scan.aspect, clip_id=Path(path).stem,
                            movement=movement, view=view, cfg=cfg,
                            stats={"brightness": scan.brightness, "sharpness": scan.sharpness,
                                   "shake": scan.shake})
    res.timings["pose"] = t_pose
    res.timings["total"] = time.perf_counter() - t0
    return res, scan


def analyse_sample(sample: dict, *, movement: str | None = None, view: str | None = None,
                   cfg: dict | None = None) -> Analysis:
    """Analyse a contract-1 landmark dict (sample JSON or synthetic clip)."""
    lm = np.array([f["lm"] for f in sample["frames"]], dtype=float)
    present = np.ones(len(lm), bool)
    res = analyse_landmarks(lm, present, sample["fps"], sample.get("aspect", 1.0),
                            clip_id=sample.get("clip_id", "sample"), movement=movement, view=view, cfg=cfg)
    res.synthetic = bool(sample.get("synthetic"))
    return res
