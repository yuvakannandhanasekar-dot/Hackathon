"""Agent 2 - Pose & Kinematics.

Turns a video (or raw landmark arrays) into a clean ``PoseSequence``:
33 landmarks per frame, gap-filled and smoothed, plus joint angles
(contract 1). One pass over the video also collects the frame statistics the
Capture Quality agent needs (brightness, sharpness, camera shake), so the
video is decoded only once for analysis.
"""
from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import kinematics as K
from .base import PARTS, ROOT, BaseAgent, N_LANDMARKS, load_config, log

MODEL_DIR = ROOT / "models"
MODEL_URLS = {
    name: ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
           f"pose_landmarker_{name}/float16/latest/pose_landmarker_{name}.task")
    for name in ("lite", "full", "heavy")
}


def ensure_pose_model(name: str = "full") -> Path:
    """Return the path of a MediaPipe pose model, downloading it once if needed."""
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"pose_landmarker_{name}.task"
    if not path.exists() or path.stat().st_size < 100_000:
        log.info("Downloading MediaPipe pose model '%s' ...", name)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        tmp.replace(path)
    return path


def create_landmarker(name: str = "full", *, live: bool = False, cfg: dict | None = None):
    """Create a MediaPipe PoseLandmarker in VIDEO mode."""
    from mediapipe.tasks.python import BaseOptions, vision

    cfg = cfg or load_config()
    pc = cfg["pose"]
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_pose_model(name))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=pc["min_detection_confidence"],
        min_pose_presence_confidence=pc["min_detection_confidence"],
        min_tracking_confidence=pc["min_tracking_confidence"],
    )
    return vision.PoseLandmarker.create_from_options(opts)


def landmarks_from_result(result) -> np.ndarray | None:
    """MediaPipe result -> (33, 4) array, or None when no person was found."""
    if not result.pose_landmarks:
        return None
    pts = result.pose_landmarks[0]
    return np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0]
                     for p in pts], dtype=float)


@dataclass
class VideoScan:
    """Raw output of one pass over a video."""
    lm: np.ndarray                 # (T, 33, 4), NaN-free; zeros where not present
    present: np.ndarray            # (T,) bool
    fps: float
    width: int
    height: int
    brightness: np.ndarray         # (T,)
    sharpness: np.ndarray          # (T,)
    shake: np.ndarray              # (T,) camera shift in px vs previous frame
    frame_size: tuple[int, int] = (0, 0)   # resized (w, h) used for pose

    @property
    def aspect(self) -> float:
        return self.width / max(self.height, 1)

    @property
    def duration(self) -> float:
        return len(self.present) / max(self.fps, 1e-6)


def scan_video(path: str | Path, cfg: dict | None = None, model: str | None = None,
               progress: Callable[[float], None] | None = None,
               duration_s: float | None = None) -> VideoScan:
    """Decode a video once: pose landmarks + quality statistics per frame.

    ``duration_s`` is the real clip length when the container's frame rate is
    unreliable (browser MediaRecorder WebM often reports 1000 fps or none).
    """
    import cv2

    cfg = cfg or load_config()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open the video. Try MP4 or MOV from your phone camera.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 <= fps <= 480.0):
        fps = 30.0
    total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))   # WebM from browsers reports -1
    target_w = cfg["pose"]["frame_width"]

    landmarker = create_landmarker(model or cfg["pose"]["upload_model"], cfg=cfg)
    import mediapipe as mp

    lms, present, bright, sharp, shake = [], [], [], [], []
    prev_small = None
    w = h = 0
    size = (0, 0)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h0, w0 = frame.shape[:2]
            scale = target_w / w0 if w0 > target_w else 1.0
            if scale != 1.0:
                frame = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            size = (w, h)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, max(1, int(160 * h / w))))
            bright.append(float(gray.mean()))
            sharp.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
            if prev_small is not None:
                (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev_small), np.float32(small))
                shake.append(float(math.hypot(dx, dy)) * (w / 160))
            else:
                shake.append(0.0)
            prev_small = small

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))
            arr = landmarks_from_result(res)
            present.append(arr is not None)
            lms.append(arr if arr is not None else np.zeros((N_LANDMARKS, 4)))
            i += 1
            if progress and total:
                progress(min(1.0, i / total))
    finally:
        landmarker.close()
        cap.release()

    if i == 0:
        raise ValueError("The video has no readable frames.")
    if duration_s and duration_s > 0.5:
        fps = min(120.0, max(5.0, i / duration_s))
    return VideoScan(np.array(lms), np.array(present, bool), float(fps), w, h,
                     np.array(bright), np.array(sharp), np.array(shake), size)


@dataclass
class PoseSequence:
    """Contract 1 in memory: smoothed landmarks, angles and body metrics."""
    clip_id: str
    fps: float
    aspect: float
    lm: np.ndarray                         # (T, 33, 4) smoothed
    present: np.ndarray                    # (T,) bool
    frame_index: np.ndarray                # (T,) index into the original video
    view: str = "front"
    view_ratio: float = 0.0
    angles: dict[str, np.ndarray] = field(default_factory=dict)
    xy: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    H: float = 1.0                         # body height (aspect-corrected units)
    leg: float = 0.5                       # leg length
    facing: float = 1.0                    # +1 faces image right (side view)
    visibility: dict[str, float] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.lm)

    @property
    def t(self) -> np.ndarray:
        return self.frame_index / self.fps

    def time_of(self, i: int) -> float:
        return float(self.frame_index[int(i)] / self.fps)

    def keyframe_of(self, i: int) -> int:
        return int(self.frame_index[int(i)])

    def a(self, key: str) -> np.ndarray:
        return self.angles[key]

    def to_contract(self, include_lm: bool = True) -> dict:
        frames = []
        for i in range(self.T):
            fr = {"t": round(self.time_of(i), 3),
                  "angles": {k: round(float(v[i]), 2) for k, v in self.angles.items()
                             if k in K.ANGLE_KEYS_FOR_CONTRACT}}
            if include_lm:
                fr["lm"] = np.round(self.lm[i], 4).tolist()
            frames.append(fr)
        return {"clip_id": self.clip_id, "fps": self.fps, "aspect": self.aspect,
                "view": self.view, "frames": frames}


class PoseKinematicsAgent(BaseAgent):
    """Build a PoseSequence from raw landmarks (from video or a sample file)."""

    name = "pose_kinematics"

    def run(self, lm: np.ndarray, present: np.ndarray, fps: float, aspect: float,
            clip_id: str = "clip", view: str | None = None) -> PoseSequence:
        pc = self.config["pose"]
        lm, present = K.interpolate_gaps(np.asarray(lm, float), np.asarray(present, bool),
                                         pc["max_gap_frames"])
        idx = np.flatnonzero(present)
        if idx.size < 10:
            raise ValueError("No person was detected in enough frames. Make sure your whole body is in view.")
        # Keep the longest run of consecutive present frames (one person, one clip).
        lm, frame_index = lm[idx[0]: idx[-1] + 1], np.arange(idx[0], idx[-1] + 1)
        keep = present[idx[0]: idx[-1] + 1]
        lm, frame_index = lm[keep], frame_index[keep]

        sm = lm.copy()
        sm[..., :3] = K.smooth(lm[..., :3], pc["smoothing_window"], pc["smoothing_poly"])
        xy = K.to_xy(sm, aspect)
        auto_view, ratio = K.detect_view(xy, self.config["capture_quality"]["side_view_ratio"])

        vis = {part: float(np.clip(sm[:, ids, 3], 0, 1).mean()) for part, ids in PARTS.items()}
        seq = PoseSequence(
            clip_id=clip_id, fps=float(fps), aspect=float(aspect), lm=sm, present=keep,
            frame_index=frame_index, view=view or auto_view, view_ratio=ratio,
            angles=K.compute_angles(xy), xy=xy, H=K.body_height(xy), leg=K.leg_length(xy),
            facing=K.facing_direction(xy), visibility=vis,
        )
        return seq

    @staticmethod
    def from_contract(data: dict, view: str | None = None) -> PoseSequence:
        """Rebuild a PoseSequence from a contract-1 dict (e.g. a sample JSON)."""
        lm = np.array([f["lm"] for f in data["frames"]], dtype=float)
        present = np.ones(len(lm), bool)
        agent = PoseKinematicsAgent()
        return agent.run(lm, present, data["fps"], data.get("aspect", 1.0),
                         data.get("clip_id", "sample"), view=view)
