"""Joint-angle library: pure NumPy maths on landmark arrays.

Landmarks are an array of shape (T, 33, 4): x, y, z, visibility, with x and y
normalised to the image (y points down). Before any angle is measured, x is
multiplied by the image aspect ratio (width / height) so that angles are not
distorted by non-square frames.

Angles (degrees):
  knee_flex_L/R   180 - hip-knee-ankle angle (side view: true knee flexion)
  hip_flex_L/R    180 - shoulder-hip-knee angle
  trunk_flex      hip-mid -> shoulder-mid vector from vertical (side view)
  trunk_lean      signed lateral lean in the frontal plane, + = toward subject's left
  shin_L/R        knee -> ankle vector from vertical (side view)
  fppa_L/R        frontal plane projection angle; + = knee medial to hip-ankle line (valgus)
  knee_ankle_ratio knee separation / ankle separation (front view)
  pelvic_tilt     signed hip-line angle from horizontal, + = left hip lower
  heel_rise_L/R   heel height above its ground level, share of body height
  hip_shift       (hip-mid x - ankle-mid x) / hip width, + = toward subject's left
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
L_KNEE, R_KNEE, L_ANK, R_ANK = 25, 26, 27, 28
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32
NOSE = 0


def to_xy(lm: np.ndarray, aspect: float) -> np.ndarray:
    """(T,33,4) normalised landmarks -> (T,33,2) aspect-corrected x, y."""
    xy = lm[..., :2].astype(float).copy()
    xy[..., 0] *= aspect
    return xy


def angle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees for arrays of 2D points (..., 2)."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def from_vertical(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Unsigned angle of the bottom->top vector from straight up, degrees."""
    v = top - bottom
    return np.degrees(np.arctan2(np.abs(v[..., 0]), -v[..., 1] + 1e-12))


def signed_from_vertical(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Signed angle of bottom->top from straight up; + when top is to image right."""
    v = top - bottom
    return np.degrees(np.arctan2(v[..., 0], -v[..., 1] + 1e-12))


def fppa(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray, midline_x: np.ndarray) -> np.ndarray:
    """Frontal plane projection angle, signed: + when the knee is medial (valgus).

    Magnitude is 180 - hip-knee-ankle angle. Medial means toward the body
    midline (``midline_x``), judged from the knee's offset to the hip-ankle line.
    """
    mag = 180.0 - angle3(hip, knee, ankle)
    dy = ankle[..., 1] - hip[..., 1]
    frac = (knee[..., 1] - hip[..., 1]) / np.where(np.abs(dy) < 1e-9, 1e-9, dy)
    line_x = hip[..., 0] + (ankle[..., 0] - hip[..., 0]) * frac
    offset = knee[..., 0] - line_x
    medial_dir = np.sign(midline_x - hip[..., 0])
    sign = np.where(offset * medial_dir >= 0, 1.0, -1.0)
    return mag * sign


def smooth(arr: np.ndarray, window: int = 7, poly: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing along the time axis (axis 0)."""
    n = arr.shape[0]
    if n < 5:
        return arr
    w = min(window, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return arr
    return savgol_filter(arr, w, poly, axis=0)


def interpolate_gaps(lm: np.ndarray, present: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill missing frames (present=False) in gaps up to max_gap long."""
    lm = lm.copy()
    present = present.copy()
    idx = np.flatnonzero(present)
    if idx.size == 0:
        return lm, present
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                w = k / (gap + 1)
                lm[a + k] = (1 - w) * lm[a] + w * lm[b]
                present[a + k] = True
    return lm, present


def body_height(xy: np.ndarray) -> float:
    """Standing body height (nose to ankles, x1.1) in aspect-corrected units."""
    ankle_y = (xy[:, L_ANK, 1] + xy[:, R_ANK, 1]) / 2
    h = (ankle_y - xy[:, NOSE, 1]) * 1.1
    return float(max(np.percentile(h, 90), 1e-3))


def leg_length(xy: np.ndarray) -> float:
    """Median hip-knee-ankle length over both legs."""
    lens = []
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        lens.append(np.linalg.norm(xy[:, hip] - xy[:, knee], axis=-1)
                    + np.linalg.norm(xy[:, knee] - xy[:, ank], axis=-1))
    return float(max(np.median(np.concatenate(lens)), 1e-3))


def detect_view(xy: np.ndarray, threshold: float = 0.35) -> tuple[str, float]:
    """Front vs side from shoulder/hip width relative to torso height.

    Returns (view, ratio). A front-on body has shoulders ~0.6-0.9 torso heights
    wide; a side-on body has shoulders nearly overlapping (< ~0.3).
    """
    sh_w = np.abs(xy[:, L_SH, 0] - xy[:, R_SH, 0])
    hip_w = np.abs(xy[:, L_HIP, 0] - xy[:, R_HIP, 0])
    sh_mid = (xy[:, L_SH] + xy[:, R_SH]) / 2
    hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=-1) + 1e-9
    ratio = float(np.median((sh_w + hip_w * 1.3) / 2 / torso))
    return ("front" if ratio >= threshold else "side"), ratio


def facing_direction(xy: np.ndarray) -> float:
    """+1 if the subject faces image right (side view), -1 if left."""
    toes = (xy[:, L_FOOT, 0] + xy[:, R_FOOT, 0]) / 2
    heels = (xy[:, L_HEEL, 0] + xy[:, R_HEEL, 0]) / 2
    d = float(np.median(toes - heels))
    if abs(d) < 1e-6:
        nose = xy[:, NOSE, 0]
        sh = (xy[:, L_SH, 0] + xy[:, R_SH, 0]) / 2
        d = float(np.median(nose - sh))
    return 1.0 if d >= 0 else -1.0


def compute_angles(xy: np.ndarray) -> dict[str, np.ndarray]:
    """All per-frame angles for a (T,33,2) aspect-corrected sequence."""
    hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    sh_mid = (xy[:, L_SH] + xy[:, R_SH]) / 2
    mid_x = hip_mid[:, 0]
    H = body_height(xy)

    out: dict[str, np.ndarray] = {}
    for s, (sh, hip, knee, ank) in {"L": (L_SH, L_HIP, L_KNEE, L_ANK),
                                    "R": (R_SH, R_HIP, R_KNEE, R_ANK)}.items():
        out[f"knee_flex_{s}"] = 180.0 - angle3(xy[:, hip], xy[:, knee], xy[:, ank])
        out[f"hip_flex_{s}"] = 180.0 - angle3(xy[:, sh], xy[:, hip], xy[:, knee])
        out[f"shin_{s}"] = from_vertical(xy[:, knee], xy[:, ank])
        out[f"fppa_{s}"] = fppa(xy[:, hip], xy[:, knee], xy[:, ank], mid_x)

    out["trunk_flex"] = from_vertical(sh_mid, hip_mid)
    # Subject's left appears on image right in a front view, so image-right
    # lean (+ in signed_from_vertical) is a lean toward the subject's left.
    out["trunk_lean"] = signed_from_vertical(sh_mid, hip_mid)

    knee_sep = np.abs(xy[:, L_KNEE, 0] - xy[:, R_KNEE, 0])
    ank_sep = np.abs(xy[:, L_ANK, 0] - xy[:, R_ANK, 0])
    out["knee_ankle_ratio"] = knee_sep / np.maximum(ank_sep, 1e-6)

    # Hip line angle: + when left hip (image right) is lower (larger y).
    dv = xy[:, L_HIP] - xy[:, R_HIP]
    out["pelvic_tilt"] = np.degrees(np.arctan2(dv[:, 1], np.abs(dv[:, 0]) + 1e-9))

    # Heel rise relative to the toes of the same foot: when the heel lifts, the
    # toe-heel height gap grows. Using the gap cancels jitter that moves the
    # whole foot landmark cluster (common in MediaPipe when the knees bend).
    for s, heel, toe in (("L", L_HEEL, L_FOOT), ("R", R_HEEL, R_FOOT)):
        gap = xy[:, toe, 1] - xy[:, heel, 1]
        base = np.percentile(gap, 20)
        out[f"heel_rise_{s}"] = np.maximum(0.0, (gap - base) / H)

    hip_w = np.maximum(np.abs(xy[:, L_HIP, 0] - xy[:, R_HIP, 0]), 1e-6)
    ank_mid_x = (xy[:, L_ANK, 0] + xy[:, R_ANK, 0]) / 2
    out["hip_shift"] = (hip_mid[:, 0] - ank_mid_x) / np.median(hip_w)
    return out


ANGLE_KEYS_FOR_CONTRACT = (
    "knee_flex_L", "knee_flex_R", "hip_flex_L", "hip_flex_R", "trunk_flex",
    "trunk_lean", "fppa_L", "fppa_R", "knee_ankle_ratio", "pelvic_tilt",
    "heel_rise_L", "heel_rise_R", "shin_L", "shin_R", "hip_shift",
)
