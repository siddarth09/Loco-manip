"""ParaHome fridge-opening segments -> G1 reference motions in the fridge frame F, 50 Hz.

  .venv-retarget/bin/python -m fridge.data.retarget [--only s1_3180] [--workers 8] [--no-collision --out DIR]

Writes fridge/data/motions/<seq>_<start>.npz and fridge/data/split.yaml.
World frame of every output array is F (fridge_frame.py). Door frame D = F rotated by door_angle about z.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
from functools import cache
from pathlib import Path

import mink
import mujoco
import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_closing, binary_opening, uniform_filter1d
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from fridge.assets.fridge import FridgeParams, hookable_z_range
from fridge.assets.seal import seal_torque
from fridge.data import parahome_io as io

HERE = Path(__file__).resolve().parent
G1_XML = Path.home() / "mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
DIPLO_PY = HERE.parents[2] / "boxcarry" / "boxcarry" / "data" / "diplo.py"
OUT_DIR = HERE / "motions"
SPLIT = HERE / "split.yaml"

FPS_OUT = 50
G1_STATURE = 1.32
PELVIS_Z_MAX = 0.76
HAND_RADIUS = 0.035
HAND_SITE_POS = {"left": (0.11, -0.01, 0.0), "right": (0.11, 0.01, 0.0)}  # capsule centre in wrist_yaw_link
HAND_TIP_POS = {"left": (0.15, -0.02, 0.0), "right": (0.15, 0.02, 0.0)}     # capsule distal end
HAND_HALF_AXIS = float(np.hypot(0.04, 0.01))
PRE_HOOK_M = 0.12
PRE_OUT_M = 0.13
APPROACH_PHASES = (0.3, 0.15, 0.2)  # s: palm -> beside+outside bar, -> beside bar in gap plane, -> hook
RELEASE_BLEND_S = 0.5                # proxy placement scoring window after contact
ANKLE_Z = 0.035                     # ankle_roll_link origin above sole, q=0
HUMAN_CONTACT_M = 0.04
COAST_TOL_DEG = 5.0
DOOR_DAMPING = FridgeParams().hinge_damping
DOOR_FRICTIONLOSS = FridgeParams().hinge_frictionloss
DOOR_INERTIA = 0.4308
SWING_LIFT_M = 0.03
RELEASE_HOLD_S = 0.2
POST_RELEASE_S = 0.1
ARM_HANDLE_MARGIN_M = 0.04
RETREAT_Y_M = 0.06
SWING_MIN_TRAVEL_M = 0.03
ROBOT_CONTACT_M = 0.03
BLEND_S = 0.5
STANCE_H_M = 0.06
STANCE_V_MS = 0.20
WRIST_ORI_COST = 5.0
POSTURE_COST = 0.05
SOFT_LIMIT_COST = 5.0
SOFT_LIMIT_FACTOR = 0.87          # task threshold; mjlab soft limit (reported) is 0.9
COLL_MIN_HAND_M = 0.003
REACH_M = 0.62
PROXY_STRIDE = 2
PLACE_DX = np.arange(-0.10, 0.41, 0.05)
PLACE_DY = np.arange(-0.25, 0.26, 0.05)
PLACE_DYAW = np.arange(-40.0, 41.0, 10.0)
PLACE_MOVE_COST = 0.02          # m of proxy penetration per m of offset
PLACE_IK_TOP_K = 5
PEN_GATE_M = 0.01
SOFT_COLL_MARGIN_M = 0.015
SOFT_COLL_MARGIN_HAND_M = 0.004
SOFT_COLL_COST = 50.0
FOOT_POS_COST = 100.0
HAND_COST_ACTIVE = 20.0
HAND_COST_FREE = 2.0
FOOT_ROT_COST = 30.0
COLLISION_AVOIDANCE = True
COLL_MIN_M = 0.01
COLL_DETECT_M = 0.10
IK_ITERS = 25
IK_DT = 0.2
IK_DAMPING = 0.05
IK_MAX_STEP_RAD = 0.2           # per joint per IK iteration
FRAME_STEP_RAD = 0.15           # per joint per 50 Hz output frame
IK_POLISH_ITERS = 0             # end-of-frame iterations without the soft collision task
HELDOUT = ("p11", "p21", "p29")

SIDES = ("left", "right")
HUMAN_SIDE = {"left": "Left", "right": "Right"}


def _load_diplo():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("_diplo", DIPLO_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DIPLO_JOINTS, mod.DIPLO_BODIES


DIPLO_JOINTS, DIPLO_BODIES = _load_diplo()


@cache
def g1_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    for s in SIDES:
        spec.body(f"{s}_wrist_yaw_link").add_site(name=f"{s}_hand_centre", pos=HAND_SITE_POS[s], size=[0.01] * 3)
        spec.body(f"{s}_wrist_yaw_link").add_site(name=f"{s}_hand_tip", pos=HAND_TIP_POS[s], size=[0.01] * 3)
    m = spec.compile()
    hinge = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    assert tuple(hinge) == DIPLO_JOINTS, "joint order != DIPLO_JOINTS"
    assert m.nq == 7 + 29
    for b in DIPLO_BODIES:
        assert m.body(b).id > 0, b
    return m


def neutral_q(m: mujoco.MjModel) -> np.ndarray:
    q = np.zeros(m.nq)
    q[:7] = (0, 0, 0.76, 1, 0, 0, 0)
    pose = {
        "hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6, "shoulder_pitch": 0.2,
    }
    for s in SIDES:
        for k, v in pose.items():
            q[m.jnt_qposadr[m.joint(f"{s}_{k}_joint").id]] = v
        q[m.jnt_qposadr[m.joint(f"{s}_shoulder_roll_joint").id]] = 0.2 if s == "left" else -0.2
    return q


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_from_axes(y, up):
    """Rotation with y along `y`, z as close to `up` as possible. (..., 3, 3)."""
    y = unit(y)
    x = unit(np.cross(y, up))
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def yaw_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros(yaw.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1
    return R


def rot_z(q):
    return yaw_rot(np.asarray(q, float))


def runs(mask):
    """[(a, b_inclusive)] of True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def run_containing(mask, i):
    for a, b in runs(mask):
        if a <= i <= b:
            return int(a), int(b)
    return None


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def handle_geometry(p: FridgeParams | None = None) -> dict:
    """Door-frame (D) points of the sim handle: handle_grasp site on the bar axis, hook = capsule centre in the gap."""
    p = p or FridgeParams()
    face = p.geometry["lower_door"]["max"][0]
    bar_x = face + p.handle_gap + p.handle_bar_radius
    site = np.array([bar_x, -p.handle_dist, p.grasp_z])
    hook = np.array([face + p.handle_gap / 2, -p.handle_dist, p.grasp_z])
    zlo, zhi = hookable_z_range(p, HAND_RADIUS)
    assert zlo <= p.grasp_z <= zhi, (zlo, p.grasp_z, zhi)
    assert p.handle_gap >= 2 * HAND_RADIUS, p.handle_gap
    q_max = np.deg2rad(p.hinge_range_deg[1])
    q_min = np.deg2rad(p.hinge_range_deg[0])
    return dict(site=site, hook=hook, q_min=q_min, q_max=q_max, params=p)


def grasp_point(seq: io.Sequence, seg: io.Segment):
    """Nearest door vertex to the active fingers at door_start. Returns (g_D, max hinge-model error over window)."""
    v_l = io.fridge_assets()["mesh"][io.DOOR_PART]
    ds = seg.door_start
    T = seq.T_door_w[ds]
    vw = v_l @ T[:3, :3].T + T[:3, 3]
    f = seq.joints_w[ds, io.FINGERS[seg.hand]]
    dist = np.linalg.norm(f[:, None] - vw[None], axis=2)
    j = int(np.unravel_index(np.argmin(dist), dist.shape)[1])
    g_F = seq.to_F(vw[j])
    g_D = rot_z(-seq.door_q[ds]) @ g_F
    fr = np.arange(seg.w0, seg.w1 + 1)
    Tw = seq.T_door_w[fr]
    pw = np.einsum("tij,j->ti", Tw[:, :3, :3], v_l[j]) + Tw[:, :3, 3]
    pF_data = seq.to_F(pw)
    pF_model = np.einsum("tij,j->ti", rot_z(seq.door_q[fr]), g_D)
    return g_D, float(np.linalg.norm(pF_data - pF_model, axis=1).max()), float(dist.min())


@cache
def door_verts_D(seq_name: str) -> np.ndarray:
    """Door mesh vertices (every 3rd) in D, from the sequence's closed-door frame."""
    seq = io.load_sequence(seq_name)
    k = int(np.argmin(np.abs(seq.door_q)))
    T = seq.T_door_w[k]
    v = io.fridge_assets()["mesh"][io.DOOR_PART][::3]
    return seq.to_F(v @ T[:3, :3].T + T[:3, 3]) @ rot_z(seq.door_q[k])


def finger_door_dist(seq: io.Sequence, fingers: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per frame min distance from finger joints (T, 25, 3) to the door mesh, door in F at angle q."""
    v = door_verts_D(seq.name)
    out = np.empty(len(q))
    for t in range(len(q)):
        f_D = fingers[t] @ rot_z(q[t])
        out[t] = np.sqrt(((f_D[:, None] - v[None]) ** 2).sum(-1)).min()
    return out


def stance_mask(ank, ball, fps):
    """Per-frame stance: low foot height above its 5th percentile and low 3D ankle and ball speed."""
    h = np.minimum(ank[:, 2] - np.percentile(ank[:, 2], 5), ball[:, 2] - np.percentile(ball[:, 2], 5))
    v = np.maximum(np.linalg.norm(np.gradient(ank, 1.0 / fps, axis=0), axis=1),
                   np.linalg.norm(np.gradient(ball, 1.0 / fps, axis=0), axis=1))
    v = uniform_filter1d(v, 5)
    m = (h < STANCE_H_M) & (v < STANCE_V_MS)
    k = max(int(0.1 * fps), 1)
    mp = np.pad(m, k, mode="edge")
    mp = binary_opening(binary_closing(mp, np.ones(k)), np.ones(k))
    m = mp[k:-k]
    if not m.any():
        m[np.argmin(h)] = True
    h_ank = ank[:, 2] - np.percentile(ank[:, 2], 5)
    return m, h, h_ank


def lock_offsets(val, mask):
    """Offset added to `val` so it is constant over each stance run; linear between runs."""
    off = np.full(val.shape, np.nan)
    for a, b in runs(mask):
        off[a : b + 1] = val[a : b + 1].mean(0) - val[a : b + 1]
    idx = np.arange(len(val))
    good = ~np.isnan(off[:, 0]) if off.ndim > 1 else ~np.isnan(off)
    if off.ndim == 1:
        return np.interp(idx, idx[good], off[good])
    return np.stack([np.interp(idx, idx[good], off[good, k]) for k in range(off.shape[1])], 1)


def coast_stop(q0: float, qd0: float, q_max: float, dt: float = 2e-3) -> float:
    """Angle where a released door stops: I*qdd = -b*qd - f*sign(qd) + seal(q), hinge stop at q_max."""
    q, qd = q0, qd0
    for _ in range(int(10.0 / dt)):
        if qd <= 0.0 or q >= q_max:
            break
        qdd = (-DOOR_DAMPING * qd - DOOR_FRICTIONLOSS + float(seal_torque(q))) / DOOR_INERTIA
        qd += qdd * dt
        q += max(qd, 0.0) * dt
    return min(q, q_max)


def coast_traj(q0: float, qd0: float, n: int, q_max: float, dt_out: float, dt: float = 2e-3) -> np.ndarray:
    """Free-coast door angle at n+1 output frames from (q0, qd0); same model as coast_stop."""
    q, qd = q0, max(qd0, 0.0)
    out = np.empty(n + 1)
    sub = int(round(dt_out / dt))
    out[0] = q
    for i in range(1, n + 1):
        for _ in range(sub):
            if qd <= 0.0 or q >= q_max:
                qd = 0.0
                break
            qdd = (-DOOR_DAMPING * qd - DOOR_FRICTIONLOSS + float(seal_torque(q))) / DOOR_INERTIA
            qd = max(qd + qdd * dt, 0.0)
            q = min(q + qd * dt, q_max)
        out[i] = q
    return out


def coast_release(q: np.ndarray, i0: int, q_max: float) -> tuple[int, float]:
    """Earliest frame >= i0 after which the reference door is consistent with free coasting:
    |coast stop angle - max reference angle from that frame on| <= COAST_TOL_DEG."""
    qs = uniform_filter1d(q, 3)
    qd = np.gradient(qs, 1.0 / io.FPS)
    tol = np.deg2rad(COAST_TOL_DEG)
    peak = np.maximum.accumulate(q[::-1])[::-1]
    for k in range(i0, len(q)):
        e = coast_stop(q[k], qd[k], q_max) - peak[k]
        if abs(e) <= tol:
            return k, float(e)
    return len(q) - 1, float("nan")


def scaled_keypoints(seq: io.Sequence, seg: io.Segment) -> dict:
    """Human keypoints in F (30 fps), scaled and palm-anchored to the hook target at door start."""
    fr = np.arange(seg.w0, seg.w1 + 1)
    P = seq.to_F(seq.joints_w[fr])
    stature = float(np.percentile(seq.to_F(seq.head_tip_w)[:, 2], 95))
    s = G1_STATURE / stature
    ids = seg.door_start - seg.w0
    g_D, hinge_err, grasp_dist0 = grasp_point(seq, seg)
    q_raw = seq.door_q[fr]
    q = q_raw - seg.q_closed
    hg = handle_geometry()
    palm0 = P[ids, io.PALM[seg.hand]].mean(0)
    centre = np.array([palm0[0], palm0[1], 0.0])
    hook0 = rot_z(q[ids]) @ hg["hook"]
    shift = np.array([hook0[0] - palm0[0], hook0[1] - palm0[1], 0.0])
    Ps = centre + s * (P - centre) + shift
    hd = finger_door_dist(seq, P[:, io.FINGERS[seg.hand]], q_raw)
    hc = run_containing(hd <= HUMAN_CONTACT_M, ids)
    c1_human = hc[1] if hc is not None else ids
    q_c = np.clip(q, hg["q_min"], hg["q_max"])
    c1_phys, stop_err = coast_release(q_c, ids, hg["q_max"])
    c1 = max(c1_human, c1_phys)
    return dict(P=P, Ps=Ps, s=s, stature=stature, ids=ids, c1=c1, c1_human=c1_human, c1_phys=c1_phys,
                coast_stop_err=stop_err, hc_found=hc is not None, q=q,
                q_clip=np.clip(q, hg["q_min"], hg["q_max"]), g_D=g_D, hinge_err=hinge_err,
                grasp_dist0=grasp_dist0, centre=centre, shift=shift, pivot=np.array([hook0[0], hook0[1], 0.0]),
                hg=hg)


def place(x: np.ndarray, pivot: np.ndarray, placement) -> np.ndarray:
    """Rigid xy placement (dx, dy, dyaw) about pivot, applied to points (..., 3)."""
    dx, dy, dyaw = placement
    R = rot_z(dyaw)
    return (x - pivot) @ R.T + pivot + np.array([dx, dy, 0.0])


PROXY_BONES = (
    ("pHipOrigin", "jL5S1", 0.11), ("jL5S1", "jT9T8", 0.11), ("jT9T8", "jT1C7", 0.10),
    ("jT1C7", "jC1Head", 0.07),
    ("jRightHip", "jRightKnee", 0.06), ("jRightKnee", "jRightAnkle", 0.05), ("jRightAnkle", "jRightBallFoot", 0.04),
    ("jLeftHip", "jLeftKnee", 0.06), ("jLeftKnee", "jLeftAnkle", 0.05), ("jLeftAnkle", "jLeftBallFoot", 0.04),
    ("jRightShoulder", "jRightElbow", 0.04), ("jRightElbow", "jRightWrist", 0.035),
    ("jLeftShoulder", "jLeftElbow", 0.04), ("jLeftElbow", "jLeftWrist", 0.035),
)


def _box_sd(p, lo, hi):
    c, h = (lo + hi) / 2, (hi - lo) / 2
    d = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(d.max(-1), 0.0)


@cache
def fridge_boxes() -> dict:
    """Axis-aligned boxes: door panel + handle in D; cabinet + upper door in F (from FridgeParams)."""
    p = FridgeParams()
    g = p.geometry
    dmin, dmax = np.array(g["lower_door"]["min"]), np.array(g["lower_door"]["max"])
    face = dmax[0]
    bar_x = face + p.handle_gap + p.handle_bar_radius
    r = p.handle_bar_radius
    z0, z1 = p.handle_center_z - p.handle_length / 2, p.handle_center_z + p.handle_length / 2
    handle = (np.array([face, -p.handle_dist - r, z0]), np.array([bar_x + r, -p.handle_dist + r, z1]))
    bmin, bmax = np.array(g["body"]["min"]), np.array(g["body"]["max"])
    cab = (bmin, np.array([dmin[0] - p.body_door_clearance, bmax[1], bmax[2]]))
    return dict(door=[(dmin, dmax), handle], static=[cab])


def proxy_penetration(kp: dict, active: str, placements: np.ndarray) -> np.ndarray:
    """Max capsule-proxy penetration [m] of the placed scaled skeleton into the door (swept) and cabinet.

    Palms are spheres. Around contact the active forearm runs from the human elbow towards the hook
    target (first 60%, the hand end is allowed at the handle) and the active palm is dropped. (N,) per placement.
    """
    Ps, q = kp["Ps"], kp["q_clip"]
    fr = np.arange(0, len(q), PROXY_STRIDE)
    near = np.zeros(len(q), bool)
    post_s = APPROACH_PHASES[1] + APPROACH_PHASES[2] + RELEASE_BLEND_S
    near[max(kp["ids"] - round(BLEND_S * io.FPS), 0) : kp["c1"] + round(post_s * io.FPS) + 1] = True
    nf = near[fr]
    hook = np.einsum("tij,j->ti", rot_z(q[fr]), kp["hg"]["hook"])
    A = HUMAN_SIDE[active]
    pts, rad, excl = [], [], []
    for a, b, r in PROXY_BONES:
        fore = (a, b) == (f"j{A}Elbow", f"j{A}Wrist")
        for u in np.linspace(0, 1, 4):
            pts.append((1 - u) * Ps[fr, io.J[a]] + u * Ps[fr, io.J[b]])
            rad.append(r)
            excl.append(nf.copy() if fore else np.zeros(len(fr), bool))
    for side in SIDES:
        pts.append(Ps[fr][:, io.PALM[side]].mean(1))
        rad.append(0.045)
        excl.append(nf.copy() if side == active else np.zeros(len(fr), bool))
    pts = np.stack(pts, 1)
    rad = np.r_[rad, np.full(4, 0.035)]
    excl = np.concatenate([np.stack(excl, 1), np.repeat(~nf[:, None], 4, 1)], 1)
    elbow = Ps[fr, io.J[f"j{A}Elbow"]]
    us = 0.6 * np.linspace(0, 1, 4)
    Rq = rot_z(-q[fr])
    out = np.empty(len(placements))
    bx = fridge_boxes()
    for i, pl in enumerate(placements):
        e = place(elbow, kp["pivot"], pl)
        fore = e[:, None] + us[None, :, None] * (hook - e)[:, None]
        x = np.concatenate([place(pts, kp["pivot"], pl), fore], 1)
        xD = np.einsum("fij,fkj->fki", Rq, x)
        pen = np.zeros(x.shape[:2])
        for lo, hi in bx["door"]:
            pen = np.maximum(pen, rad - _box_sd(xD, lo, hi))
        for lo, hi in bx["static"]:
            pen = np.maximum(pen, rad - _box_sd(x, lo, hi))
        pen[excl] = 0.0
        out[i] = pen.max()
    return np.maximum(out, 0.0)


def proxy_reach_ok(kp: dict, active: str, placements: np.ndarray) -> np.ndarray:
    """Placed active shoulder within REACH_M of the hook target over the contact frames."""
    sh = kp["Ps"][kp["ids"] : kp["c1"] + 1, io.J[f"j{HUMAN_SIDE[active]}Shoulder"]]
    hook = np.einsum("tij,j->ti", rot_z(kp["q_clip"][kp["ids"] : kp["c1"] + 1]), kp["hg"]["hook"])
    ok = np.empty(len(placements), bool)
    for i, pl in enumerate(placements):
        ok[i] = np.linalg.norm(place(sh, kp["pivot"], pl) - hook, axis=1).max() <= REACH_M
    return ok


def placement_grid() -> np.ndarray:
    g = np.stack(np.meshgrid(PLACE_DX, PLACE_DY, np.deg2rad(PLACE_DYAW), indexing="ij"), -1).reshape(-1, 3)
    return g


def build_targets(seq: io.Sequence, seg: io.Segment, placement=(0.0, 0.0, 0.0), kp: dict | None = None) -> dict:
    """Scaled, placed keypoints -> G1 IK targets splined to 50 Hz."""
    kp = kp or scaled_keypoints(seq, seg)
    P, s, ids, q, hg = kp["P"], kp["s"], kp["ids"], kp["q"], kp["hg"]
    n = len(q)
    Ps = place(kp["Ps"], kp["pivot"], placement)

    def jp(name):
        return Ps[:, io.J[name]]

    pel = jp("pHipOrigin").copy()
    dz = max(0.0, float(np.median(pel[:, 2])) - PELVIS_Z_MAX)
    pel[:, 2] -= dz
    R_pel = frame_from_axes(jp("jLeftHip") - jp("jRightHip"), unit(jp("jL4L3") - jp("pHipOrigin")))
    R_tor = frame_from_axes(jp("jLeftShoulder") - jp("jRightShoulder"), unit(jp("jT1C7") - jp("jT9T8")))

    feet, stance = {}, {}
    for side in SIDES:
        S = HUMAN_SIDE[side]
        ank, ball = jp(f"j{S}Ankle"), jp(f"j{S}BallFoot")
        m, _, h_ank = stance_mask(P[:, io.J[f"j{S}Ankle"]], P[:, io.J[f"j{S}BallFoot"]], io.FPS)
        fwd = ball - ank
        yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
        xy = ank[:, :2] + lock_offsets(ank[:, :2], m)
        yaw = yaw + lock_offsets(yaw, m)
        z = ANKLE_Z + s * np.maximum(h_ank, 0.0)
        for a_, b_ in runs(~m):
            if np.linalg.norm(xy[b_] - xy[a_]) > SWING_MIN_TRAVEL_M or a_ == 0 or b_ == n - 1:
                u = (np.arange(a_, b_ + 1) - a_ + 1) / (b_ - a_ + 2)
                z[a_ : b_ + 1] = np.maximum(z[a_ : b_ + 1], ANKLE_Z + SWING_LIFT_M * np.sin(np.pi * u))
        z[m] = ANKLE_Z
        feet[side] = (np.c_[xy, z], yaw)
        stance[side] = m

    palm = {side: Ps[:, io.PALM[side]].mean(1) for side in SIDES}
    elbow = {side: jp(f"j{HUMAN_SIDE[side]}Elbow") for side in SIDES}
    S_ = HUMAN_SIDE[seg.hand]
    hdir_D = rot_z(-q[ids]) @ (Ps[ids, io.J[f"j{S_}ThirdMCP"]] - Ps[ids, io.J[f"j{S_}Wrist"]])
    tip_sign = 1.0 if hdir_D[1] >= 0 else -1.0

    t30 = np.arange(n) / io.FPS
    t50 = np.minimum(np.arange(0.0, t30[-1] + 1e-9, 1.0 / FPS_OUT), t30[-1])

    def sp(x):
        return CubicSpline(t30, x, axis=0)(t50)

    def sp_rot(R):
        return Slerp(t30, Rot.from_matrix(R))(t50).as_matrix()

    q50_raw = sp(q)
    q50 = np.clip(q50_raw, hg["q_min"], hg["q_max"])
    i_rel = int(min(np.searchsorted(t50, t30[kp["c1"]] + 1e-9) - 1, len(t50) - 1))
    i_end = int(min(i_rel + round(POST_RELEASE_S * FPS_OUT), len(t50) - 1))
    qd_rel = float(np.gradient(uniform_filter1d(q50, 5), 1.0 / FPS_OUT)[i_rel])
    coast = coast_traj(float(q50[i_rel]), qd_rel, i_end - i_rel, hg["q_max"], 1.0 / FPS_OUT)
    q50 = q50.copy()
    q50_raw = q50_raw.copy()
    nc = min(len(coast), len(q50) - i_rel)
    q50[i_rel : i_rel + nc] = coast[:nc]
    q50[i_rel + nc :] = coast[nc - 1]
    q50_raw[i_rel:] = q50[i_rel:]
    R50 = rot_z(q50)
    ey = np.array([0.0, 1.0, 0.0])
    hook50 = np.einsum("tij,j->ti", R50, hg["hook"])
    site50 = np.einsum("tij,j->ti", R50, hg["site"])
    pre50 = np.einsum("tij,j->ti", R50, hg["hook"] - tip_sign * PRE_HOOK_M * ey)
    tipdir50 = np.einsum("tij,j->ti", R50, tip_sign * ey)

    ex = np.array([1.0, 0.0, 0.0])
    preout50 = np.einsum("tij,j->ti", R50, hg["hook"] - tip_sign * PRE_HOOK_M * ey + PRE_OUT_M * ex)
    c0, c1 = t30[ids], t30[kp["c1"]]

    def ramp(t_a, dur_in, t_b, dur_out):
        return smoothstep((t50 - t_a) / dur_in) * (1 - smoothstep((t50 - t_b) / dur_out))

    t_far, t_side, t_slide = APPROACH_PHASES
    t_rel = c1 + t_slide + t_side + RELEASE_HOLD_S
    w_far = ramp(c0 - t_far - t_side - t_slide, t_far, t_rel, RELEASE_BLEND_S)
    w_side = ramp(c0 - t_side - t_slide, t_side, c1 + t_slide, t_side)
    w_hook = ramp(c0 - t_slide, t_slide, c1, t_slide)
    hand_tgt = {side: sp(palm[side]) for side in SIDES}
    a = seg.hand
    near = (1 - w_side)[:, None] * preout50 + w_side[:, None] * pre50
    near = (1 - w_hook)[:, None] * near + w_hook[:, None] * hook50
    hand_tgt[a] = (1 - w_far)[:, None] * hand_tgt[a] + w_far[:, None] * near
    hand_w = w_far

    def nearest_mask(m):
        return m[np.clip(np.round(t50 * io.FPS).astype(int), 0, n - 1)]

    i0 = int(np.searchsorted(t50, c0 - 1e-9))
    i1 = int(np.searchsorted(t50, c1 + 1e-9) - 1)
    tg = dict(
        t=t50, scale=s, stature=kp["stature"], pelvis_dz=dz, g_D=kp["g_D"], hinge_err=kp["hinge_err"],
        grasp_dist0=kp["grasp_dist0"], door_q=q50, door_q_raw=q50_raw, hook50=hook50, site50=site50,
        hook_D=hg["hook"], site_D=hg["site"], tip_sign=tip_sign, tipdir50=tipdir50, blend=hand_w,
        w_hook=w_hook, w_ori=np.maximum(w_side, w_hook), ref_contact=(i0, i1), human_contact_found=kp["hc_found"], door_start=i0,
        pelvis=sp(pel), R_pelvis=sp_rot(R_pel), R_torso=sp_rot(R_tor),
        feet={side: (sp(feet[side][0]), sp(feet[side][1])) for side in SIDES},
        stance={side: nearest_mask(stance[side]) for side in SIDES},
        hands=hand_tgt, elbows={side: sp(elbow[side]) for side in SIDES},
        centre=kp["centre"], shift=kp["shift"], placement=np.asarray(placement, float), active=seg.hand,
    )
    return cut_targets(tg, i_end)


def cut_targets(tg: dict, i_end: int) -> dict:
    """Truncate all per-frame targets to frames [0, i_end] (release + POST_RELEASE_S)."""
    T = i_end + 1
    out = dict(tg)
    for k in ("t", "door_q", "door_q_raw", "hook50", "site50", "tipdir50", "blend", "w_hook", "w_ori", "pelvis",
              "R_pelvis", "R_torso"):
        out[k] = tg[k][:T]
    out["feet"] = {s: (p[:T], y[:T]) for s, (p, y) in tg["feet"].items()}
    out["stance"] = {s: m[:T] for s, m in tg["stance"].items()}
    out["hands"] = {s: x[:T] for s, x in tg["hands"].items()}
    out["elbows"] = {s: x[:T] for s, x in tg["elbows"].items()}
    out["release_end"] = i_end
    return out


@cache
def ik_model() -> mujoco.MjModel:
    """g1_model sites + M0c fridge (prefix fr_), door hinge frozen during IK."""
    from fridge.assets.fridge import FRIDGE_BODY, fridge_spec
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    for s in SIDES:
        spec.body(f"{s}_wrist_yaw_link").add_site(name=f"{s}_hand_centre", pos=HAND_SITE_POS[s], size=[0.01] * 3)
        spec.body(f"{s}_wrist_yaw_link").add_site(name=f"{s}_hand_tip", pos=HAND_TIP_POS[s], size=[0.01] * 3)
    spec.worldbody.add_frame().attach_body(fridge_spec().body(FRIDGE_BODY), "fr_", "")
    spec.joint("fr_door_hinge").limited = mujoco.mjtLimited.mjLIMITED_FALSE
    m = spec.compile()
    assert m.nq == 37 and m.joint("fr_door_hinge").qposadr[0] == 36
    return m


def robot_geom_names(m: mujoco.MjModel) -> list[str]:
    return [m.geom(g).name for g in range(m.ngeom)
            if m.geom(g).name.endswith("_collision") and not m.geom(g).name.startswith("fr_")]


def fridge_geom_names(m: mujoco.MjModel) -> list[str]:
    return [m.geom(g).name for g in range(m.ngeom) if m.geom(g).name.startswith("fr_")]


DOOR_GEOMS = ("fr_door_panel", "fr_handle_bar", "fr_handle_standoff_bottom", "fr_handle_standoff_top")
HANDLE_GEOMS = ("fr_handle_bar", "fr_handle_standoff_bottom", "fr_handle_standoff_top")
STATIC_GEOMS = ("fr_cabinet", "fr_upper_door")


def door_penetration(qpos: np.ndarray, door_q: np.ndarray, active: str, contact: tuple[int, int]) -> dict:
    """Gate metric: per-frame max robot penetration into door panel + handle.

    Excluded: active hand capsule vs handle geoms inside the contact window [c0, c1].
    Also returns cabinet/upper-door penetration and the worst (frame, robot geom, fridge geom).
    """
    m = ik_model()
    d = mujoco.MjData(m)
    rg = [m.geom(n).id for n in robot_geom_names(m)]
    dg = [m.geom(n).id for n in DOOR_GEOMS]
    hg_ = {m.geom(n).id for n in HANDLE_GEOMS}
    sg = [m.geom(n).id for n in STATIC_GEOMS]
    ah = m.geom(f"{active}_hand_collision").id
    T = len(qpos)
    pen = np.zeros(T)
    pen_static = np.zeros(T)
    worst = (0.0, -1, "", "")
    ft = np.zeros(6)
    for t in range(T):
        d.qpos[:36] = qpos[t]
        d.qpos[36] = door_q[t]
        mujoco.mj_kinematics(m, d)
        inc = contact[0] <= t <= contact[1]
        for g in rg:
            for h in dg:
                if inc and g == ah and h in hg_:
                    continue
                p = -mujoco.mj_geomDistance(m, d, g, h, 0.05, ft)
                if p > pen[t]:
                    pen[t] = p
                    if p > worst[0]:
                        worst = (p, t, m.geom(g).name, m.geom(h).name)
            for h in sg:
                pen_static[t] = max(pen_static[t], -mujoco.mj_geomDistance(m, d, g, h, 0.05, ft))
    return dict(pen=np.maximum(pen, 0.0), pen_static=np.maximum(pen_static, 0.0), worst=worst)


class SoftLimitTask(mink.Task):
    """Cost on robot hinge joints beyond SOFT_LIMIT_FACTOR of their range (one-sided, zero inside)."""

    def __init__(self, model: mujoco.MjModel, joint_ids, cost: float, factor: float):
        super().__init__(cost=np.zeros(model.nv), gain=1.0, lm_damping=0.0)
        self.k = model.nv
        self.cost[:] = cost
        jr = model.jnt_range[joint_ids]
        mid, half = jr.mean(1), (jr[:, 1] - jr[:, 0]) / 2
        self.lo, self.hi = mid - factor * half, mid + factor * half
        self.qadr = model.jnt_qposadr[joint_ids]
        self.dadr = model.jnt_dofadr[joint_ids]

    def compute_error(self, configuration: mink.Configuration) -> np.ndarray:
        q = configuration.q[self.qadr]
        e = np.zeros(self.k)
        e[self.dadr] = q - np.clip(q, self.lo, self.hi)
        return e

    def compute_jacobian(self, configuration: mink.Configuration) -> np.ndarray:
        q = configuration.q[self.qadr]
        J = np.zeros((self.k, self.k))
        act = (q < self.lo) | (q > self.hi)
        J[self.dadr[act], self.dadr[act]] = 1.0
        return J


class SoftCollisionTask(mink.Task):
    """Least-squares push-out: residual d - margin on geom pairs closer than margin (penetrations included).

    Complements mink's hard collision limit, which only forbids getting closer and cannot undo a penetration
    caused by the door moving between frames.
    """

    def __init__(self, model: mujoco.MjModel, pairs, margin, cost: float, distmax: float):
        self.pairs = [(model.geom(a).id, model.geom(b).id) for a, b in pairs]
        super().__init__(cost=np.zeros(len(self.pairs)), gain=1.0, lm_damping=0.0)
        self.k = len(self.pairs)
        self.cost[:] = cost
        self.model, self.distmax = model, distmax
        self.margin = np.broadcast_to(np.asarray(margin, float), (self.k,)).copy()
        self.skip = np.zeros(self.k, bool)
        self._ft, self._n = np.empty(6), np.empty(3)
        self._j1, self._j2 = np.empty((3, model.nv)), np.empty((3, model.nv))

    def _eval(self, configuration):
        from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian
        m, d = self.model, configuration.data
        e = np.zeros(self.k)
        J = np.zeros((self.k, m.nv))
        for i, (g1, g2) in enumerate(self.pairs):
            if self.skip[i]:
                continue
            dist = mujoco.mj_geomDistance(m, d, g1, g2, self.distmax, self._ft)
            if dist >= self.margin[i]:
                continue
            row = compute_contact_normal_jacobian(m, d, g1, g2, self._ft, self._n, self._j1, self._j2)
            e[i] = dist - self.margin[i]
            J[i] = row if dist >= 0 else -row
        return e, J

    def compute_error(self, configuration):
        return self._eval(configuration)[0]

    def compute_jacobian(self, configuration):
        return self._eval(configuration)[1]


class FrameStepLimit(mink.Limit):
    """Per-frame joint step box: |q - q_prev| <= cap on robot hinge joints, across all IK iterations of a frame."""

    def __init__(self, model: mujoco.MjModel, joint_ids, cap: float):
        self.qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        didx = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.P = np.eye(model.nv)[didx]
        self.cap = cap
        self.lo = np.full(len(didx), -np.inf)
        self.hi = np.full(len(didx), np.inf)

    def set_reference(self, q_prev):
        if q_prev is None:
            self.lo[:], self.hi[:] = -np.inf, np.inf
        else:
            self.lo, self.hi = q_prev[self.qadr] - self.cap, q_prev[self.qadr] + self.cap

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        if not np.isfinite(self.lo).all():
            return mink.limits.limit.Constraint()
        q = configuration.q[self.qadr]
        h = np.r_[np.maximum(self.hi - q, 0.0), np.maximum(q - self.lo, 0.0)]
        return mink.limits.limit.Constraint(G=np.vstack([self.P, -self.P]), h=h)


def _align(a, b):
    """Minimal rotation matrix taking unit a to unit b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def solve(tg: dict, active: str) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Per-frame mink IK at the 50 Hz output rate with robot-fridge collision avoidance, warm-started.

    Joint limits, the per-iteration step limit and the per-frame step box (FRAME_STEP_RAD from the previous
    output frame) are in every QP, including fallbacks; also returns the per-frame mask where the box binds.

    Stance feet are equality constraints; swing feet and everything else are costs.
    Returns qpos (T, 36), per-frame max joint-limit violation before clamp, and the number of
    QP failures: collision limits are dropped first; if stance constraints are still infeasible all tasks
    go soft. Returns the count of failed attempts.
    """
    m = ik_model()
    cfg = mink.Configuration(m)
    q0 = np.r_[neutral_q(g1_model()), 0.0]
    door_adr = 36
    door_dof = int(m.joint("fr_door_hinge").dofadr[0])
    tasks = {}
    tasks["pelvis"] = mink.FrameTask("pelvis", "body", position_cost=[2.0, 2.0, 1.0], orientation_cost=1.0)
    tasks["torso"] = mink.FrameTask("torso_link", "body", position_cost=0.0, orientation_cost=1.0)
    for s in SIDES:
        tasks[f"{s}_foot"] = mink.FrameTask(f"{s}_ankle_roll_link", "body", position_cost=FOOT_POS_COST,
                                            orientation_cost=FOOT_ROT_COST)
        tasks[f"{s}_hand"] = mink.FrameTask(f"{s}_hand_centre", "site", position_cost=HAND_COST_FREE,
                                            orientation_cost=0.0)
        tasks[f"{s}_elbow"] = mink.FrameTask(f"{s}_elbow_link", "body", position_cost=0.3, orientation_cost=0.0)
    tasks["wrist_ori"] = mink.FrameTask(f"{active}_wrist_yaw_link", "body", position_cost=0.0, orientation_cost=0.0)
    pc = np.full(m.nv, POSTURE_COST)
    pc[door_dof] = 0.0
    post = mink.PostureTask(m, cost=pc)
    post.set_target(q0)
    soft = SoftLimitTask(m, np.arange(1, 30), SOFT_LIMIT_COST, SOFT_LIMIT_FACTOR)
    freeze = mink.DofFreezingTask(m, dof_indices=[door_dof])
    step = FrameStepLimit(m, range(1, 30), FRAME_STEP_RAD)
    lim_basic = [mink.ConfigurationLimit(m, gain=0.95, min_distance_from_limits=0.01),
                 mink.VelocityLimit(m, {m.joint(j).name: IK_MAX_STEP_RAD / IK_DT for j in range(1, 30)}),
                 step]
    robot = robot_geom_names(m)
    ahand = f"{active}_hand_collision"
    fr_all = fridge_geom_names(m)

    def coll(cls, fr):
        return lim_basic + [
            cls(m, [([g for g in robot if g != ahand], fr)], gain=0.85,
                minimum_distance_from_collisions=COLL_MIN_M, collision_detection_distance=COLL_DETECT_M),
            cls(m, [([ahand], fr)], gain=0.85,
                minimum_distance_from_collisions=COLL_MIN_HAND_M, collision_detection_distance=COLL_DETECT_M),
        ]

    chain = [coll(mink.CollisionAvoidanceLimit, fr_all)] if COLLISION_AVOIDANCE else []
    door_like = list(DOOR_GEOMS) + list(STATIC_GEOMS)
    sc_pairs = [(g, h) for g in robot for h in door_like]
    arm = {f"{active}_{k}_collision" for k in ("shoulder_yaw", "elbow_yaw", "wrist")}
    margins = np.array([SOFT_COLL_MARGIN_HAND_M if g == ahand
                        else (ARM_HANDLE_MARGIN_M if g in arm and h in HANDLE_GEOMS else SOFT_COLL_MARGIN_M)
                        for g, h in sc_pairs])
    sc = SoftCollisionTask(m, sc_pairs, margins, SOFT_COLL_COST, COLL_DETECT_M)
    hook_skip = np.array([g == ahand and h in HANDLE_GEOMS for g, h in sc_pairs])
    T = len(tg["t"])
    q = q0.copy()
    q[:2] = tg["pelvis"][0, :2]
    yaw0 = np.arctan2(tg["R_pelvis"][0, 1, 0], tg["R_pelvis"][0, 0, 0])
    q[3:7] = Rot.from_euler("z", yaw0).as_quat(scalar_first=True)
    q[door_adr] = tg["door_q"][0]
    cfg.update(q)
    out = np.zeros((T, 36))
    jr = m.jnt_range[1:30]
    ad = m.jnt_qposadr[1:30]
    viol = np.zeros(T)
    n_fail = 0
    bind = np.zeros(T, bool)
    q_prev = None
    n_it = IK_ITERS * 4
    wid = m.body(f"{active}_wrist_yaw_link").id
    a_loc = unit(np.array(HAND_TIP_POS[active]) - np.array(HAND_SITE_POS[active]))
    q_coll = tg["door_q"]

    def se3(R, p):
        return mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p)

    for t in range(T):
        tasks["pelvis"].set_target(se3(tg["R_pelvis"][t], tg["pelvis"][t]))
        tasks["torso"].set_target(se3(tg["R_torso"][t], np.zeros(3)))
        for s in SIDES:
            p, yaw = tg["feet"][s]
            tasks[f"{s}_foot"].set_target(se3(yaw_rot(np.array(yaw[t])), p[t]))
            tasks[f"{s}_hand"].set_target(se3(np.eye(3), tg["hands"][s][t]))
            tasks[f"{s}_elbow"].set_target(se3(np.eye(3), tg["elbows"][s][t]))
        tasks[f"{active}_hand"].set_position_cost(
            HAND_COST_FREE + (HAND_COST_ACTIVE - HAND_COST_FREE) * tg["blend"][t])
        tasks["wrist_ori"].set_orientation_cost(WRIST_ORI_COST * tg["w_ori"][t])
        q = cfg.q.copy()
        q[door_adr] = q_coll[t]
        cfg.update(q)
        hard = [f"{s}_foot" for s in SIDES if tg["stance"][s][t]]
        sc.skip = hook_skip if tg["w_hook"][t] > 1e-3 else np.zeros_like(hook_skip)
        extra = [post, soft] + ([sc] if COLLISION_AVOIDANCE else [])
        tl_soft = [v_ for k_, v_ in tasks.items() if k_ not in hard] + extra
        tl_all = list(tasks.values()) + extra
        cons = [freeze] + [tasks[k_] for k_ in hard]
        n_frame = n_it if t == 0 else IK_ITERS
        step.set_reference(q_prev)
        for it in range(n_frame + IK_POLISH_ITERS):
            if it == n_frame:
                tl_soft = [x for x in tl_soft if x is not sc]
                tl_all = [x for x in tl_all if x is not sc]
            Rc = cfg.data.xmat[wid].reshape(3, 3)
            tasks["wrist_ori"].set_target(se3(_align(Rc @ a_loc, tg["tipdir50"][t]) @ Rc, cfg.data.xpos[wid]))
            v = None
            for lim in chain:
                try:
                    v = mink.solve_ik(cfg, tl_soft, IK_DT, "daqp", damping=IK_DAMPING, limits=lim, constraints=cons)
                    break
                except mink.NoSolutionFound:
                    n_fail += 1
            if v is None:
                try:
                    v = mink.solve_ik(cfg, tl_soft, IK_DT, "daqp", damping=IK_DAMPING, limits=lim_basic,
                                      constraints=cons)
                except mink.NoSolutionFound:
                    n_fail += 1
                    try:
                        v = mink.solve_ik(cfg, tl_all, IK_DT, "daqp", damping=IK_DAMPING, limits=lim_basic,
                                          constraints=[freeze])
                    except mink.NoSolutionFound:
                        n_fail += 1
                        v = np.zeros(m.nv)
            cfg.integrate_inplace(v, IK_DT)
        qq = cfg.q[:36].copy()
        viol[t] = float(np.maximum(np.maximum(jr[:, 0] - qq[ad], qq[ad] - jr[:, 1]), 0).max())
        qq[ad] = np.clip(qq[ad], jr[:, 0], jr[:, 1])
        if q_prev is not None:
            bind[t] = bool((np.abs(qq[ad] - q_prev[ad]) > FRAME_STEP_RAD - 1e-4).any())
        out[t] = qq
        q_prev = cfg.q.copy()
    return out, viol, n_fail, bind


def kinematics(qpos: np.ndarray) -> dict:
    m = g1_model()
    d = mujoco.MjData(m)
    bid = [m.body(b).id for b in DIPLO_BODIES]
    T = len(qpos)
    pos = np.zeros((T, len(bid), 3))
    quat = np.zeros((T, len(bid), 4))
    hand = {s: np.zeros((T, 3)) for s in SIDES}
    ankle = {s: np.zeros((T, 3)) for s in SIDES}
    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)
        pos[t] = d.xpos[bid]
        quat[t] = d.xquat[bid]
        for s in SIDES:
            hand[s][t] = d.site_xpos[m.site(f"{s}_hand_centre").id]
            ankle[s][t] = d.xpos[m.body(f"{s}_ankle_roll_link").id]
    return dict(pos=pos, quat=quat, hand=hand, ankle=ankle)


def ang_vel_w(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity from (T, ..., 4) wxyz quats, central differences."""
    sh = quat_wxyz.shape
    q = quat_wxyz.reshape(sh[0], -1, 4)
    w = np.zeros(q.shape[:2] + (3,))
    for k in range(q.shape[1]):
        r = Rot.from_quat(q[:, k], scalar_first=True)
        if sh[0] < 2:
            continue
        a = np.r_[0, np.arange(sh[0] - 1)]
        b = np.r_[np.arange(1, sh[0]), sh[0] - 1]
        span = (b - a) * dt
        w[:, k] = (r[b] * r[a].inv()).as_rotvec() / span[:, None]
    return w.reshape(sh[:-1] + (3,))


def continuous_quat(q):
    q = q.copy()
    for t in range(1, len(q)):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t][flip] *= -1
    return q


def evaluate(tg: dict, active: str) -> dict:
    qpos, viol, n_fail, bind = solve(tg, active)
    k = kinematics(qpos)
    hand_err = np.linalg.norm(k["hand"][active] - tg["hook50"], axis=1)
    rc = tg["ref_contact"]
    dp = door_penetration(qpos, tg["door_q"], active, rc)
    return dict(qpos=qpos, viol=viol, n_fail=n_fail, bind=bind, k=k, hand_err=hand_err,
                hand_med=float(np.median(hand_err[rc[0] : rc[1] + 1])), dp=dp, pen_max=float(dp["pen"].max()))


def choose_placement(seq: io.Sequence, seg: io.Segment) -> tuple[dict, dict, dict]:
    """Proxy grid search over rigid placements, then IK on the top-K; pick the lowest max door
    penetration among candidates whose hand gate passes (else the lowest hand error)."""
    kp = scaled_keypoints(seq, seg)
    grid = placement_grid()
    pen = proxy_penetration(kp, seg.hand, grid)
    ok = proxy_reach_ok(kp, seg.hand, grid)
    move = np.linalg.norm(grid[:, :2], axis=1) + 0.3 * np.abs(grid[:, 2])
    score = pen + PLACE_MOVE_COST * move + np.where(ok, 0.0, 1.0)
    order = np.argsort(score)
    cands = [np.zeros(3)] + [grid[i] for i in order[:PLACE_IK_TOP_K]]
    tried = []
    best = None
    for pl in cands:
        if any(np.allclose(pl, c["placement"]) for c in tried):
            continue
        tg = build_targets(seq, seg, pl, kp)
        ev = evaluate(tg, seg.hand)
        rec = dict(placement=pl, tg=tg, ev=ev, proxy_pen=float(pen[np.argmin(np.abs(grid - pl).sum(1))]))
        tried.append(rec)
        key = (ev["hand_med"] > ROBOT_CONTACT_M, ev["pen_max"] if ev["hand_med"] <= ROBOT_CONTACT_M else ev["hand_med"])
        if best is None or key < best[0]:
            best = (key, rec)
    info = dict(
        tried=[dict(placement=[round(float(x), 4) for x in r["placement"]], proxy_pen_m=round(r["proxy_pen"], 4),
                    pen_max_m=round(r["ev"]["pen_max"], 4), hand_med_m=round(r["ev"]["hand_med"], 4))
               for r in tried],
        proxy_best_pen_m=float(pen[order[0]]), proxy_identity_pen_m=float(pen[np.argmin(np.abs(grid).sum(1))]),
    )
    return best[1]["tg"], best[1]["ev"], info


def retreat_needed(hand_F: np.ndarray, q: float) -> bool:
    """Hand capsule centre inside the handle gap box (D frame): door face < x < bar outer surface,
    |y + handle_dist| < RETREAT_Y_M, handle z extent."""
    p = FridgeParams()
    face = p.geometry["lower_door"]["max"][0]
    x, y, z = rot_z(q).T @ hand_F
    return bool(face < x < face + p.handle_gap + 2 * p.handle_bar_radius
                and abs(y + p.handle_dist) < RETREAT_Y_M
                and p.handle_center_z - p.handle_length / 2 < z < p.handle_center_z + p.handle_length / 2)


def process(seg: io.Segment) -> dict:
    seq = io.load_sequence(seg.seq)
    tg, ev, pinfo = choose_placement(seq, seg)
    kp = scaled_keypoints(seq, seg)
    to50 = lambda i: int(min(round(i / io.FPS * FPS_OUT), len(tg["door_q"]) - 1))
    qpos, viol, n_fail, k, hand_err = ev["qpos"], ev["viol"], ev["n_fail"], ev["k"], ev["hand_err"]
    dt = 1.0 / FPS_OUT
    quat = continuous_quat(k["quat"])
    rc = tg["ref_contact"]
    cw = run_containing(hand_err <= ROBOT_CONTACT_M, rc[0])
    if cw is None:
        inside = np.flatnonzero(hand_err[rc[0] : rc[1] + 1] <= ROBOT_CONTACT_M)
        cw = (int(rc[0] + inside[0]), int(rc[0] + inside[-1])) if len(inside) else (-1, -1)
    q50 = tg["door_q"]
    obj_R = rot_z(q50)
    obj_quat = Rot.from_matrix(obj_R).as_quat(scalar_first=True)
    obj_pos = tg["site50"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f32 = np.float32
    np.savez(
        OUT_DIR / f"{seg.key}.npz",
        fps=np.array([float(FPS_OUT)]),
        joint_pos=qpos[:, 7:].astype(f32),
        joint_vel=np.gradient(qpos[:, 7:], dt, axis=0).astype(f32),
        body_pos_w=k["pos"].astype(f32),
        body_quat_w=quat.astype(f32),
        body_lin_vel_w=np.gradient(k["pos"], dt, axis=0).astype(f32),
        body_ang_vel_w=ang_vel_w(quat, dt).astype(f32),
        object_pos_w=obj_pos.astype(f32),
        object_quat_w=obj_quat.astype(f32),
        object_lin_vel_w=np.gradient(obj_pos, dt, axis=0).astype(f32),
        object_ang_vel_w=np.c_[np.zeros((len(q50), 2)), np.gradient(q50, dt)].astype(f32),
        door_angle=q50.astype(f32),
        door_vel=np.gradient(q50, dt).astype(f32),
        contact_hand=np.array(seg.hand),
        contact_window=np.array(cw, dtype=np.int64),
        ref_contact_window=np.array(rc, dtype=np.int64),
        door_start_index=np.array([tg["door_start"]], dtype=np.int64),
        grasp_point_door=tg["hook_D"].astype(f32),
        door_angle_raw=tg["door_q_raw"].astype(f32),
        handle_grasp_door=tg["site_D"].astype(f32),
        hand_target_w=tg["hands"][seg.hand].astype(f32),
        hook_target_w=tg["hook50"].astype(f32),
        hand_blend=tg["blend"].astype(f32),
        hook_blend=tg["w_hook"].astype(f32),
        hand_tip_sign_y_door=np.array([tg["tip_sign"]]),
        human_grasp_vertex_door=tg["g_D"].astype(f32),
        stance_left=tg["stance"]["left"],
        stance_right=tg["stance"]["right"],
        height_scale=np.array([tg["scale"]]),
        human_stature_m=np.array([tg["stature"]]),
        pelvis_dz_m=np.array([tg["pelvis_dz"]]),
        scale_centre_F=tg["centre"].astype(f32),
        placement_shift_F=tg["shift"].astype(f32),
        placement_F=tg["placement"].astype(f32),
        release_index=np.array([rc[1]], dtype=np.int64),
        door_angle_at_release=np.array([float(q50[rc[1]])]),
        door_pen_m=ev["dp"]["pen"].astype(f32),
        static_pen_m=ev["dp"]["pen_static"].astype(f32),
        limit_violation_preclamp=viol.astype(f32),
        ik_qp_fallbacks=np.array([n_fail]),
        step_cap_bound=ev["bind"],
        clip_end_index=np.array([tg["release_end"]], dtype=np.int64),
        retreat_needed=np.array(retreat_needed(k["hand"][seg.hand][-1], float(q50[-1]))),
        source=np.array(json.dumps(dict(
            dataset="ParaHome", seq=seg.seq, participant=io.participants()[seg.seq],
            segment=[seg.start, seg.end], door_start_frame=seg.door_start,
            door_start_frame_audit=seg.door_start_audit, door_closed_deg=float(np.rad2deg(seg.q_closed)),
            release_human_index=to50(kp["c1_human"]), release_coast_index=to50(kp["c1_phys"]),
            coast_stop_err_deg=float(np.rad2deg(kp["coast_stop_err"])),
            door_angle_at_onset_deg=float(np.rad2deg(tg["door_q"][tg["door_start"]])),
            placement_search=pinfo, pen_worst=[float(ev["dp"]["worst"][0]), int(ev["dp"]["worst"][1]),
                                               ev["dp"]["worst"][2], ev["dp"]["worst"][3]],
            window_frames=[seg.w0, seg.w1], source_fps=io.FPS,
            clipped_pre=seg.clipped_pre, clipped_post=seg.clipped_post,
            hinge_model_err_m=tg["hinge_err"], grasp_dist_at_door_start_m=tg["grasp_dist0"],
            fridge_base_drift_m=seq.base_drift_m, human_contact_run_found=tg["human_contact_found"], door_angle_window_start_deg=float(np.rad2deg(q50[0])),
        ))),
    )
    return dict(key=seg.key, T=len(q50), median_err=ev["hand_med"], pen=ev["pen_max"], pl=tg["placement"])


def write_split(segs: list[io.Segment], dropped: list[dict]) -> dict:
    part = io.participants()
    by = {}
    for s in segs:
        by.setdefault(part[s.seq], []).append(s)
    held = list(HELDOUT)
    assert all(p in by for p in held), held
    ev = sorted(s.key for s in segs if part[s.seq] in held)
    tr = sorted(s.key for s in segs if part[s.seq] not in held)
    split = dict(
        generated_by="fridge/data/retarget.py",
        motions_dir="fridge/data/motions",
        heldout_participants=held,
        heldout_rule="fixed (chosen in M0b v1: first 3 participants with both left- and right-hand clips, "
                     "by clip count desc then id)",
        participants={p: sorted(x.key for x in ss) for p, ss in sorted(by.items(), key=lambda kv: int(kv[0][1:]))},
        train=tr,
        eval=ev,
        hands={s.key: s.hand for s in segs},
        dropped=dropped,
    )
    SPLIT.write_text(yaml.safe_dump(split, sort_keys=False))
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-collision", action="store_true", help="IK without robot-fridge collision limits")
    ap.add_argument("--out", default=None, help="motions dir (default fridge/data/motions)")
    args = ap.parse_args()
    global COLLISION_AVOIDANCE, OUT_DIR
    if args.no_collision:
        COLLISION_AVOIDANCE = False
    if args.out:
        OUT_DIR = Path(args.out)
    segs, dropped = io.usable_segments(with_dropped=True)
    print(f"[retarget] {len(segs)} usable segments; dropped (door open at onset): {dropped}")
    split = write_split(segs, dropped)
    print(f"[retarget] split: held-out {split['heldout_participants']}  train {len(split['train'])}  eval {len(split['eval'])}")
    todo = [s for s in segs if not args.only or s.key in args.only]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for r in pool.imap_unordered(process, todo):
            print(f"  {r['key']}: T={r['T']}  hook err med {r['median_err'] * 100:.2f} cm  door pen max "
                  f"{r['pen'] * 100:.2f} cm  placement {np.round(r['pl'], 3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
