"""Annotated replay and keyframes.

Draws the skeleton, live joint angles and flag markers on every frame and
writes a browser-playable video (VP8 WebM). Synthetic sample
clips are drawn on a dark canvas. The output lives in memory / a temp file
for the session only; it is never saved to the database.
"""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")   # silence harmless codec-tag warnings
from pathlib import Path

import cv2
import numpy as np

from .base import FLAG_LABELS, MOVEMENT_LABELS, SKELETON
from .pipeline import Analysis

GREEN, RED, AMBER, WHITE, GREY = (90, 200, 90), (60, 60, 235), (40, 180, 250), (245, 245, 245), (150, 150, 150)
BG = (34, 28, 24)

FLAG_JOINTS = {
    "dynamic_knee_valgus": {"L": [23, 25, 27], "R": [24, 26, 28]},
    "asymmetric_knee_valgus": {"L": [25], "R": [26]},
    "stiff_landing": {"*": [25, 26]}, "limited_knee_bend": {"*": [25, 26, 23, 24]},
    "upright_trunk_landing": {"*": [11, 12, 23, 24]}, "lateral_trunk_lean": {"*": [11, 12]},
    "pelvic_drop": {"*": [23, 24]}, "hip_shift": {"*": [23, 24]}, "heel_lift": {"*": [29, 30]},
    "excessive_forward_lean": {"*": [11, 12, 23, 24]}, "insufficient_depth": {"*": [23, 24, 25, 26]},
    "overstride": {"L": [27, 31], "R": [28, 32]}, "low_cadence": {"*": [27, 28]},
    "vertical_bounce": {"*": [23, 24]}, "uneven_landing_timing": {"*": [27, 28, 29, 30]},
}


def joints_for(flag: dict) -> list[int]:
    m = FLAG_JOINTS.get(flag["id"], {})
    if flag["side"] in m:
        return m[flag["side"]]
    if "*" in m:
        return m["*"]
    return sorted({j for v in m.values() for j in v})


def _px(lm: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.stack([lm[:, 0] * w, lm[:, 1] * h], axis=1).astype(int)


def draw_pose(img: np.ndarray, lm: np.ndarray, hot: set[int] | None = None, scale: float = 1.0) -> None:
    h, w = img.shape[:2]
    p = _px(lm, w, h)
    hot = hot or set()
    t = max(2, int(3 * scale))
    for a, b in SKELETON:
        if lm[a, 3] < 0.3 or lm[b, 3] < 0.3:
            continue
        col = RED if (a in hot and b in hot) else WHITE
        cv2.line(img, tuple(p[a]), tuple(p[b]), col, t, cv2.LINE_AA)
    for i in range(11, 33):
        if lm[i, 3] < 0.3 or i in (17, 18, 19, 20, 21, 22):
            continue
        col = RED if i in hot else GREEN
        cv2.circle(img, tuple(p[i]), max(3, int(5 * scale)) + (3 if i in hot else 0), col, -1, cv2.LINE_AA)


def _label(img, text, org, col=WHITE, scale=0.5, bg=(0, 0, 0)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + 4), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def _angle_labels(img, seq, i, view):
    h, w = img.shape[:2]
    lm = seq.lm[i]
    p = _px(lm, w, h)
    a = seq.angles
    if view == "front":
        for s, k in (("L", 25), ("R", 26)):
            v = a[f"fppa_{s}"][i]
            _label(img, f"{v:+.0f}", (p[k][0] + 8, p[k][1]), RED if v > 10 else WHITE, 0.45)
    else:
        for s, k in (("L", 25), ("R", 26)):
            if lm[k, 3] > 0.8:
                _label(img, f"{a[f'knee_flex_{s}'][i]:.0f}", (p[k][0] + 8, p[k][1]), WHITE, 0.45)
        _label(img, f"trunk {a['trunk_flex'][i]:.0f}", (p[11][0] + 8, p[11][1]), WHITE, 0.45)


def _canvas(w=640, h=640):
    img = np.full((h, w, 3), BG, np.uint8)
    cv2.line(img, (0, int(0.925 * h)), (w, int(0.925 * h)), (80, 80, 80), 1)
    return img


def _writer(path_base: str, fps: float, size: tuple[int, int]):
    # VP8 WebM plays in every modern browser and needs no extra codec library
    # (OpenCV's H.264 writer depends on an OpenH264 DLL that is often missing).
    for cc, ext, mime in (("VP80", ".webm", "video/webm"), ("VP90", ".webm", "video/webm"),
                          ("mp4v", ".mp4", "video/mp4")):
        path = path_base + ext
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), fps, size)
        if wr.isOpened():
            return wr, path, mime
        wr.release()
    raise RuntimeError("No video encoder available")


def _flag_windows(an: Analysis) -> list[tuple[int, int, dict]]:
    """(first, last) sequence indices around each flagged rep, for highlighting."""
    out = []
    pad = int(0.25 * an.seq.fps)
    for f in an.report["flags"]:
        for ev in an.movement["events"]:
            if ev["rep"] not in f["reps"]:
                continue
            centre = ev.get("i_max", ev.get("i_bottom", ev.get("i_contact", 0)))
            if f["id"] in ("overstride",) and ev.get("foot") != f["side"]:
                continue
            out.append((max(0, centre - pad), centre + pad, f))
    return out


def render_replay(an: Analysis, video_path: str | Path | None = None, out_dir: str | None = None) -> tuple[bytes, str]:
    """Annotated replay as (video bytes, mime type)."""
    seq, report = an.seq, an.report
    by_frame = {int(fi): i for i, fi in enumerate(seq.frame_index)}
    windows = _flag_windows(an)
    rep_marks = sorted((ev.get("i_end", ev.get("i_contact", 0)), ev["rep"]) for ev in an.movement["events"])
    tmpdir = out_dir or tempfile.mkdtemp(prefix="movesafe_")
    base = os.path.join(tmpdir, "replay")

    cap = None
    if video_path:
        cap = cv2.VideoCapture(str(video_path))
    n_frames = int(seq.frame_index[-1]) + 1
    size = None
    writer = path = mime = None
    try:
        for fi in range(n_frames):
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    break
                h0, w0 = frame.shape[:2]
                if w0 > 640:
                    frame = cv2.resize(frame, (640, int(h0 * 640 / w0)), interpolation=cv2.INTER_AREA)
            else:
                frame = _canvas()
            if writer is None:
                size = (frame.shape[1] // 2 * 2, frame.shape[0] // 2 * 2)
                writer, path, mime = _writer(base, seq.fps, size)
            frame = frame[: size[1], : size[0]]
            i = by_frame.get(fi)
            if i is not None:
                hot, active = set(), []
                for a, b, f in windows:
                    if a <= i <= b:
                        hot |= set(joints_for(f))
                        active.append(f)
                draw_pose(frame, seq.lm[i], hot)
                _angle_labels(frame, seq, i, seq.view)
                reps_done = sum(1 for e, _ in rep_marks if e <= i)
                _label(frame, f"{MOVEMENT_LABELS[report['movement']]} | {seq.view} view | rep {reps_done}/{len(rep_marks)}",
                       (8, 22), WHITE, 0.55, (40, 40, 40))
                for k, f in enumerate(active[:2]):
                    _label(frame, f"! {FLAG_LABELS.get(f['id'], f['id'])} ({f['side']})", (8, 50 + 26 * k), WHITE, 0.55, RED)
            cv2.putText(frame, f"{fi / seq.fps:5.2f}s", (size[0] - 80, size[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
    data = Path(path).read_bytes()
    try:
        os.remove(path)
    except OSError:
        pass
    return data, mime


def read_frame(video_path: str | Path, frame_no: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h0, w0 = frame.shape[:2]
    if w0 > 640:
        frame = cv2.resize(frame, (640, int(h0 * 640 / w0)), interpolation=cv2.INTER_AREA)
    return frame


def keyframe(an: Analysis, flag: dict, video_path: str | Path | None = None) -> np.ndarray:
    """RGB image of the flag's worst frame with the measured angle drawn on it."""
    seq = an.seq
    i = int(flag.get("frame", 0))
    frame = read_frame(video_path, seq.keyframe_of(i)) if video_path else None
    if frame is None:
        frame = _canvas()
    hot = set(joints_for(flag))
    draw_pose(frame, seq.lm[i], hot, 1.2)
    h, w = frame.shape[:2]
    p = _px(seq.lm[i], w, h)
    if flag["id"] in ("dynamic_knee_valgus", "asymmetric_knee_valgus"):
        s = flag["side"] if flag["side"] in ("L", "R") else "L"
        hip, knee, ank = (23, 25, 27) if s == "L" else (24, 26, 28)
        cv2.line(frame, tuple(p[hip]), tuple(p[ank]), AMBER, 2, cv2.LINE_AA)   # ideal hip-ankle line
    _label(frame, flag["label"], (8, 24), WHITE, 0.6, RED)
    _label(frame, f"{flag['value']}  |  rep {flag['reps'][-1] if flag['reps'] else '-'}  |  t={flag['t']:.2f}s",
           (8, 52), WHITE, 0.5, (40, 40, 40))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def event_centre(ev: dict) -> int:
    """The frame that best represents a rep: squat bottom, landing max knee bend, running contact."""
    return int(ev.get("i_bottom", ev.get("i_max", ev.get("i_contact", 0))))


def frame_image(an: Analysis, i: int, height: int = 560) -> np.ndarray:
    """RGB skeleton-only image of frame ``i`` (video is never kept) with angles and flagged joints."""
    seq = an.seq
    i = int(np.clip(i, 0, seq.T - 1))
    w = int(round(height * max(0.4, min(2.0, seq.aspect))))
    img = _canvas(w, height)
    hot: set[int] = set()
    active = []
    for a, b, f in _flag_windows(an):
        if a <= i <= b:
            hot |= set(joints_for(f))
            active.append(f["label"])
    draw_pose(img, seq.lm[i], hot, 1.1)
    _angle_labels(img, seq, i, seq.view)
    _label(img, f"t = {i / seq.fps:.2f} s   frame {i + 1}/{seq.T}", (8, 22), WHITE, 0.5, (40, 40, 40))
    for k, text in enumerate(dict.fromkeys(active)):
        _label(img, text, (8, 50 + 26 * k), WHITE, 0.5, RED)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
