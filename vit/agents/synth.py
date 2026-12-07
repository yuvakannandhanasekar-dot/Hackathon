"""Synthetic landmark clips: a 3D stick-figure model projected to 2D.

These stand in for the blueprint's "sample landmark JSON" files: they let the
whole pipeline (classifier, router, experts, coordinator, UI) be built and
tested without a camera, and give labelled good vs risky clips for the test
matrix (T1-T6). The figure is 1.0 tall; world axes are x = subject's left,
y = up, z = forward. Projection follows MediaPipe conventions: in a front
view the subject's left appears on the image right.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Segment lengths (share of body height).
ANKLE_H, SHANK, THIGH, TRUNK = 0.04, 0.25, 0.245, 0.30
HIP_HW, SH_HW = 0.085, 0.12


@dataclass
class Style:
    """Movement style knobs: defaults = good technique."""
    depth_deg: float = 105.0          # squat knee flexion at bottom
    valgus: float = 0.0               # medial knee shift at peak flexion (share of height)
    valgus_side: str = "L"            # L, R or both
    trunk_excess: float = 0.0         # extra forward trunk lean (deg) vs shin
    trunk_lean: float = 0.0           # lateral trunk lean at peak (deg), + = to subject's left
    hip_shift: float = 0.0            # lateral pelvis shift at peak (share of height)
    heel_lift: float = 0.0            # heel rise at peak (share of height)
    ic_flex: float = 35.0             # landing: knee flexion at initial contact
    max_flex: float = 90.0            # landing: max knee flexion
    landing_trunk: float = 30.0       # landing: trunk flexion at max knee flexion
    contact_lag_ms: float = 0.0       # landing: right foot lands this much later
    cadence: float = 172.0            # running: steps per minute
    overstride: float = 0.03          # running: ankle ahead of hip at contact
    bounce: float = 0.04              # running: hip vertical oscillation (peak-to-peak)
    pelvic_drop: float = 0.0          # running (front): contralateral hip drop (deg)
    extra: dict = field(default_factory=dict)


def _ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


def _leg_from_ankle(ankle: np.ndarray, alpha: float, beta: float):
    """Knee and hip from the ankle, shank tilt alpha and thigh tilt beta (deg)."""
    a, b = math.radians(alpha), math.radians(beta)
    knee = ankle + np.array([0.0, SHANK * math.cos(a), SHANK * math.sin(a)])
    hip = knee + np.array([0.0, THIGH * math.cos(b), -THIGH * math.sin(b)])
    return knee, hip


def _ik_knee(hip: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    """Two-link inverse kinematics in the sagittal plane; knee bends forward (+z)."""
    d_vec = ankle - hip
    d = float(np.linalg.norm(d_vec[1:]))
    d = min(d, THIGH + SHANK - 1e-6)
    cos_h = (THIGH ** 2 + d ** 2 - SHANK ** 2) / (2 * THIGH * d)
    ang = math.acos(max(-1.0, min(1.0, cos_h)))
    base = math.atan2(d_vec[2], -d_vec[1])          # angle of hip->ankle from straight down
    th = base + ang                                  # rotate toward +z (knee forward)
    knee = hip + np.array([0.0, -THIGH * math.cos(th), THIGH * math.sin(th)])
    knee[0] = hip[0] + (ankle[0] - hip[0]) * THIGH / (THIGH + SHANK)
    return knee


def _assemble(hip_l, hip_r, knee_l, knee_r, ank_l, ank_r, trunk_flex, trunk_lat,
              heel_up=(0.0, 0.0), arm_fwd=0.25, arm_swing=0.0, foot_pitch=(0.0, 0.0)) -> np.ndarray:
    """Build all 33 world-space landmarks from the main joints."""
    P = np.zeros((33, 3))
    pelvis = (hip_l + hip_r) / 2
    f, l = math.radians(trunk_flex), math.radians(trunk_lat)
    up = np.array([math.sin(l), math.cos(f) * math.cos(l), math.sin(f) * math.cos(l)])
    lateral = np.array([math.cos(l), -math.sin(l), 0.0])
    sh_mid = pelvis + TRUNK * up
    sh_l, sh_r = sh_mid + SH_HW * lateral, sh_mid - SH_HW * lateral
    nose = sh_mid + 0.10 * up + np.array([0.0, 0.0, 0.05])
    P[0] = nose
    for i, dx in zip(range(1, 7), (0.012, 0.022, 0.032, -0.012, -0.022, -0.032)):
        P[i] = nose + np.array([dx, 0.02, -0.01])
    P[7], P[8] = nose + np.array([0.055, 0.0, -0.07]), nose + np.array([-0.055, 0.0, -0.07])
    P[9], P[10] = nose + np.array([0.015, -0.025, 0.0]), nose + np.array([-0.015, -0.025, 0.0])
    P[11], P[12] = sh_l, sh_r
    for side, sh, sgn in ((0, sh_l, 1), (1, sh_r, -1)):
        swing = arm_swing * (1 if side == 0 else -1)
        elbow = sh + np.array([0.02 * sgn, -0.14, 0.10 * arm_fwd + 0.08 * swing])
        wrist = elbow + np.array([0.0, -0.06 + 0.1 * arm_fwd, 0.12 * arm_fwd + 0.10 * swing])
        P[13 + side], P[15 + side] = elbow, wrist
        for j, off in zip((17, 19, 21), (np.array([0.01 * sgn, -0.02, 0.02]),
                                          np.array([0.0, -0.02, 0.03]),
                                          np.array([-0.01 * sgn, -0.01, 0.02]))):
            P[j + side] = wrist + off
    P[23], P[24], P[25], P[26], P[27], P[28] = hip_l, hip_r, knee_l, knee_r, ank_l, ank_r
    for side, ank in ((0, ank_l), (1, ank_r)):
        pitch = math.radians(foot_pitch[side])     # + = toes down (plantarflexion)
        heel = ank + np.array([0.0, -ANKLE_H, -0.045])
        toe = ank + np.array([0.0, -ANKLE_H - heel_up[side] - 0.13 * math.sin(pitch), 0.13 * math.cos(pitch)])
        P[29 + side], P[31 + side] = heel, toe
    return P


def _squat_frame(s: float, st: Style) -> np.ndarray:
    theta = st.depth_deg * s
    alpha, beta = 0.38 * theta, 0.62 * theta
    lift = st.heel_lift * s
    joints = {}
    for side, sgn in (("L", 1), ("R", -1)):
        ank = np.array([sgn * 0.10, ANKLE_H + lift, 0.0])
        knee, hip = _leg_from_ankle(ank, alpha, beta)
        hip[0] = sgn * HIP_HW + st.hip_shift * s
        knee[0] = (hip[0] + ank[0]) / 2
        if st.valgus and st.valgus_side in (side, "both"):
            knee[0] -= sgn * st.valgus * s
        joints[side] = (hip, knee, ank)
    trunk = alpha + st.trunk_excess * s
    return _assemble(joints["L"][0], joints["R"][0], joints["L"][1], joints["R"][1],
                     joints["L"][2], joints["R"][2], trunk, st.trunk_lean * s,
                     heel_up=(lift, lift), arm_fwd=0.5 + s)


def squat_world(st: Style, reps: int, fps: float) -> list[np.ndarray]:
    frames = []
    seq = [("hold", 0.6)] + [("rep", 2.4), ("hold", 0.5)] * reps
    for kind, dur in seq:
        for i in range(int(dur * fps)):
            s = 0.0 if kind == "hold" else _ease(min(1.0, 2 * i / (dur * fps))) if i < dur * fps / 2 \
                else _ease(2 - 2 * i / (dur * fps))
            frames.append(_squat_frame(s, st))
    return frames


def landing_world(st: Style, reps: int, fps: float) -> list[np.ndarray]:
    """Repeated vertical jumps: dip, take off, flight, land, absorb, recover."""
    frames: list[np.ndarray] = []
    g = 9.81 / 1.7                      # gravity in body heights / s^2
    flight = 0.42
    v0 = g * flight / 2
    lag = st.contact_lag_ms / 1000.0

    def pose(theta, trunk, lift=0.0, s_valgus=0.0, foot_pitch=0.0, r_lift=0.0):
        alpha, beta = 0.42 * theta, 0.58 * theta
        joints = {}
        for side, sgn in (("L", 1), ("R", -1)):
            extra = r_lift if side == "R" else 0.0
            toe_rise = 0.13 * math.sin(math.radians(max(0.0, foot_pitch)))  # heel up, toes down
            ank = np.array([sgn * 0.10, ANKLE_H + lift + extra + toe_rise, 0.0])
            knee, hip = _leg_from_ankle(ank, alpha, beta)
            hip[0] = sgn * HIP_HW
            knee[0] = (hip[0] + ank[0]) / 2
            if st.valgus and st.valgus_side in (side, "both"):
                knee[0] -= sgn * st.valgus * s_valgus
            joints[side] = (hip, knee, ank)
        # keep both hips at the same height (pelvis is rigid): lift the lower leg's hip
        hy = max(joints["L"][0][1], joints["R"][0][1])
        for side in ("L", "R"):
            joints[side][0][1] = hy
        return _assemble(joints["L"][0], joints["R"][0], joints["L"][1], joints["R"][1],
                         joints["L"][2], joints["R"][2], trunk, st.trunk_lean * s_valgus,
                         arm_fwd=0.3, foot_pitch=(foot_pitch, foot_pitch))

    def add(dur, fn):
        n = max(1, int(round(dur * fps)))
        for i in range(n):
            frames.append(fn(i / n))

    add(0.6, lambda u: pose(3, 2))
    for _ in range(reps):
        add(0.30, lambda u: pose(3 + 57 * _ease(u), 2 + 25 * _ease(u)))            # dip
        add(0.15, lambda u: pose(60 - 55 * u, 27 - 25 * u, foot_pitch=40 * u))     # push off
        add(flight, lambda u: pose(5 + (st.ic_flex - 5) * _ease(u), 2 + 3 * u,
                                   lift=v0 * u * flight - 0.5 * g * (u * flight) ** 2,
                                   foot_pitch=40 * (1 - u)))
        absorb = 0.22

        def land(u, absorb=absorb):
            tt = u * absorb
            theta = st.ic_flex + (st.max_flex - st.ic_flex) * _ease(u)
            trunk = 5 + (st.landing_trunk - 5) * _ease(u)
            r_lift = 0.03 * max(0.0, 1 - tt / lag) if lag > 0 and tt < lag else 0.0
            return pose(theta, trunk, s_valgus=_ease(u), r_lift=r_lift)
        add(absorb, land)
        add(0.12, lambda u: pose(st.max_flex, st.landing_trunk, s_valgus=1.0))
        add(0.6, lambda u: pose(st.max_flex - (st.max_flex - 3) * _ease(u),
                                st.landing_trunk - (st.landing_trunk - 2) * _ease(u),
                                s_valgus=1 - _ease(u)))
        add(0.4, lambda u: pose(3, 2))
    return frames


def run_world(st: Style, seconds: float, fps: float) -> list[np.ndarray]:
    """Treadmill running: hip stays in place, feet cycle under it."""
    frames = []
    f_step = st.cadence / 60.0
    stance = 0.38                       # share of a leg cycle on the ground
    toe_off_z = -0.22
    h_mid = ANKLE_H + math.sqrt(THIGH ** 2 + SHANK ** 2 + 2 * THIGH * SHANK * math.cos(math.radians(38)))
    for i in range(int(seconds * fps)):
        t = i / fps
        q = (t * f_step) % 1.0                                    # step phase
        hip_y = h_mid + st.bounce / 2 * (1 - math.cos(2 * math.pi * (q - 0.38 + 0.5)))
        joints, lifts, pitches = {}, [], []
        for side, sgn, ph0 in (("L", 1, 0.0), ("R", -1, 0.5)):
            p = ((t * f_step / 2) + ph0) % 1.0                    # leg cycle phase
            if p < stance:
                u = p / stance
                z = st.overstride + (toe_off_z - st.overstride) * u
                y = ANKLE_H
                pitch = -10 * (1 - u) + 35 * u
            else:
                u = (p - stance) / (1 - stance)
                z = toe_off_z + (st.overstride - toe_off_z) * _ease(u)
                y = ANKLE_H + 0.20 * math.sin(math.pi * min(1.0, u * 1.25))
                pitch = 35 * (1 - u) - 10 * u
            drop = 0.0
            if st.pelvic_drop and p >= stance:                     # swing-side hip drops
                drop = math.tan(math.radians(st.pelvic_drop)) * 2 * HIP_HW * math.sin(math.pi * (p - stance) / (1 - stance))
            hip = np.array([sgn * HIP_HW, hip_y - drop, 0.0])
            ank = np.array([sgn * 0.07, y + 0.13 * math.sin(math.radians(max(0.0, pitch))), z])
            knee = _ik_knee(hip, ank)
            joints[side] = (hip, knee, ank)
            lifts.append(0.0)
            pitches.append(pitch)
        swing = math.sin(2 * math.pi * t * f_step / 2)
        frames.append(_assemble(joints["L"][0], joints["R"][0], joints["L"][1], joints["R"][1],
                                joints["L"][2], joints["R"][2], 8.0, 0.0,
                                arm_fwd=0.4, arm_swing=swing, foot_pitch=tuple(pitches)))
    return frames


def project(world: list[np.ndarray], view: str, noise: float = 0.0025,
            seed: int = 0, facing: int = 1) -> np.ndarray:
    """World frames -> (T, 33, 4) normalised landmarks for a square image."""
    rng = np.random.default_rng(seed)
    scale, ground = 0.80, 0.92
    out = np.zeros((len(world), 33, 4))
    for t, P in enumerate(world):
        if view == "front":
            x = 0.5 + P[:, 0] * scale
            z = -P[:, 2]
        else:
            x = 0.5 + facing * P[:, 2] * scale
            z = -P[:, 0] * facing
        y = ground - P[:, 1] * scale
        out[t, :, 0], out[t, :, 1], out[t, :, 2] = x, y, z * scale
    out[..., :2] += rng.normal(0, noise, out[..., :2].shape)
    vis = np.full((len(world), 33), 0.97)
    if view == "side":
        far = [2, 7, 9, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32] if facing > 0 else \
              [5, 8, 10, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
        vis[:, far] = 0.72
    out[..., 3] = np.clip(vis + rng.normal(0, 0.02, vis.shape), 0, 1)
    return out


# Labelled sample clips (the "acted demo clips" of the test matrix).
SAMPLES = {
    "squat_good_front":   ("squat", "front", Style(), "Good squat, front view (T1)"),
    "squat_valgus_front": ("squat", "front", Style(valgus=0.022, valgus_side="L"),
                           "Squat with left knee caving in, front view (T2)"),
    "squat_good_side":    ("squat", "side", Style(), "Good squat, side view"),
    "squat_faulty_side":  ("squat", "side", Style(trunk_excess=30, heel_lift=0.025, depth_deg=65),
                           "Shallow squat, heels up, chest forward, side view"),
    "landing_stiff_side": ("landing", "side", Style(ic_flex=12, max_flex=38, landing_trunk=4),
                           "Stiff drop landing, side view (T3)"),
    "landing_soft_side":  ("landing", "side", Style(), "Soft landing, side view (T4)"),
    "landing_valgus_front": ("landing", "front", Style(valgus=0.024, valgus_side="L"),
                             "Landing with left knee caving in, front view (T6)"),
    "landing_good_front": ("landing", "front", Style(), "Good landing, front view"),
    "run_overstride_side": ("run", "side", Style(overstride=0.15, cadence=150, bounce=0.09),
                            "Running with overstride, side view (T5)"),
    "run_good_side":      ("run", "side", Style(), "Good running, side view"),
}


def make_sample(name: str, fps: float = 30.0, reps: int = 3, seed: int = 0,
                noise: float = 0.0025) -> dict:
    """Build a contract-1 style dict (landmarks only) for a named sample."""
    movement, view, style, label = SAMPLES[name]
    if movement == "squat":
        world = squat_world(style, reps, fps)
    elif movement == "landing":
        world = landing_world(style, reps, fps)
    else:
        world = run_world(style, 8.0, fps)
    lm = project(world, view, noise=noise, seed=seed)
    return {
        "clip_id": name, "fps": fps, "aspect": 1.0, "view": view,
        "label": label, "movement": movement, "synthetic": True,
        "frames": [{"t": round(i / fps, 3), "lm": np.round(f, 5).tolist()} for i, f in enumerate(lm)],
    }
