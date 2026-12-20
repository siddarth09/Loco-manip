"""Replay test: kinematically forced G1 reference vs dynamic fridge door.

CPU MuJoCo. Robot: qpos/qvel overwritten from the reference before every
physics step, bodies x1e3 mass + gravcomp (contact impulses cannot slow it), no
self/floor collision. Door: hinge + seal torque.

    python -m fridge.scripts.replay_test [--clips ID ...] [--n-perturb 16]
        [--seed 0] [--workers N] [--report docs/replay_report.csv]
        [--render 1]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import multiprocessing as mp
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from fridge.assets.fridge import (
    DOOR_BODY,
    DOOR_JOINT,
    FRIDGE_BODY,
    FridgeParams,
    fridge_spec,
)
from fridge.assets.g1_model import g1_xml
from fridge.assets.seal import Q0, Q1, TAU_MAX, seal_torque

ROOT = Path(__file__).resolve().parents[2]
G1_XML = g1_xml()
DIPLO_PY = ROOT.parent / "boxcarry" / "boxcarry" / "data" / "diplo.py"
MOTIONS = ROOT / "fridge" / "data" / "motions"
SPLIT = ROOT / "fridge" / "data" / "split.yaml"
RETARGET_CSV = ROOT / "docs" / "retarget_report.csv"
REPORT = ROOT / "docs" / "replay_report.csv"
RENDER_DIR = ROOT / "fridge" / "scripts" / "renders"

DT = 0.005
SUBSTEPS = 4
# Free coast after the clip, robot contacts off (the retreat is learned).
TAIL_S = 2.0
ROBOT_MASS_SCALE = 1e3
TARGET_DEG = 60.0
PEN_GATE_M = 0.02
SEAL_CONTACT_WINDOW = 10  # Physics steps before the q > q1 crossing.
HARD_FORCE_N = 50.0  # Non-active geom vs door, reported flag.
CLOSING_TORQUE_NM = 0.5  # Robot contact torque counted as closing below -this.
# Door angle lost to closing robot contact while the reference door opens/holds.
PUSHED_CLOSED_DEG = 2.0
JOINT_STEP_FLAG_RAD = 0.4  # Per 50 Hz frame (20 rad/s).
PERTURB = dict(tau=(0.7, 1.3), damp=(0.5, 2.0), mass=(0.75, 1.5), xy=0.01,
               yaw_deg=2.0)
HANDLE_GEOMS = ("fr_handle_bar", "fr_handle_standoff_bottom",
                "fr_handle_standoff_top")
NQ_ROBOT, NV_ROBOT = 36, 35


def _load_diplo() -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Loaded by path: the retarget env has no mjlab, so fridge.tasks (and
    # boxcarry's package) cannot be imported.
    spec = importlib.util.spec_from_file_location("_diplo", DIPLO_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DIPLO_JOINTS, mod.DIPLO_BODIES


DIPLO_JOINTS, DIPLO_BODIES = _load_diplo()


@dataclass
class Perturb:
    """Door/placement perturbation of one replay; idx 0 is nominal."""

    idx: int = 0
    tau_scale: float = 1.0
    damp_scale: float = 1.0
    mass_scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    dyaw_deg: float = 0.0


def sample_perturbs(n: int, seed: int, clip_idx: int) -> list[Perturb]:
    """Returns the nominal Perturb followed by n seeded random ones."""
    rng = np.random.default_rng([seed, clip_idx])
    out = [Perturb()]
    for k in range(1, n + 1):
        out.append(Perturb(
            idx=k,
            tau_scale=float(rng.uniform(*PERTURB["tau"])),
            damp_scale=float(rng.uniform(*PERTURB["damp"])),
            mass_scale=float(rng.uniform(*PERTURB["mass"])),
            dx=float(rng.uniform(-PERTURB["xy"], PERTURB["xy"])),
            dy=float(rng.uniform(-PERTURB["xy"], PERTURB["xy"])),
            dyaw_deg=float(rng.uniform(-PERTURB["yaw_deg"],
                                       PERTURB["yaw_deg"])),
        ))
    return out


def build_model(pt: Perturb, render: bool = False) -> mujoco.MjModel:
    """G1 + perturbed fridge model with the replay contact/mass settings."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for geom in spec.geoms:
        if geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity = 2, 1  # Collide with fridge only.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    if render:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[3, 3, 0.05], rgba=[0.5, 0.5, 0.5, 1],
                                contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[1.5, 0.5, 3.0], dir=[-0.4, -0.2, -1.0])
    p0 = FridgeParams()
    params = FridgeParams(door_mass=p0.door_mass * pt.mass_scale,
                          hinge_damping=p0.hinge_damping * pt.damp_scale)
    half_yaw = math.radians(pt.dyaw_deg) / 2
    frame = spec.worldbody.add_frame(
        pos=[pt.dx, pt.dy, 0.0],
        quat=[math.cos(half_yaw), 0, 0, math.sin(half_yaw)])
    frame.attach_body(fridge_spec(params).body(FRIDGE_BODY), "fr_", "")
    m = spec.compile()
    fridge_id = m.body("fr_" + FRIDGE_BODY).id
    door_id = m.body("fr_" + DOOR_BODY).id
    pairs = {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}
    assert (min(fridge_id, door_id), max(fridge_id, door_id)) in pairs, (
        "fridge/door exclude missing")
    hinges = [m.joint(i).name for i in range(m.njnt)
              if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
              and not m.joint(i).name.startswith("fr_")]
    assert tuple(hinges) == DIPLO_JOINTS, "g1.xml joint order != npz order"
    assert m.nq == NQ_ROBOT + 1
    assert m.joint("fr_" + DOOR_JOINT).qposadr[0] == NQ_ROBOT
    for b in range(1, m.nbody):
        if not m.body(b).name.startswith("fr_"):
            m.body_mass[b] *= ROBOT_MASS_SCALE
            m.body_inertia[b] *= ROBOT_MASS_SCALE
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def quat_slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def quat_local_angvel(q0: np.ndarray, q1: np.ndarray, dt: float) -> np.ndarray:
    """Body-frame angular velocity taking q0 -> q1 in dt (wxyz)."""
    dq = np.empty(4)
    mujoco.mju_mulQuat(dq, np.array([q0[0], -q0[1], -q0[2], -q0[3]]), q1)
    if dq[0] < 0:
        dq = -dq
    w = np.empty(3)
    mujoco.mju_quat2Vel(w, dq, dt)
    return w


class Ref:
    """Robot reference of one motion npz, interpolated between frames."""

    def __init__(self, clip):
        self.jp = clip["joint_pos"].astype(float)
        self.bp = clip["body_pos_w"][:, 0].astype(float)
        self.bq = clip["body_quat_w"][:, 0].astype(float)
        self.T = len(self.jp)
        self.dt = 1.0 / float(clip["fps"][0])

    def state(self, t: int, a: float) -> tuple[np.ndarray, np.ndarray]:
        """qpos(36), qvel(35) at t + a frames; velocity = segment slope."""
        t1 = min(t + 1, self.T - 1)
        qpos = np.empty(NQ_ROBOT)
        qvel = np.zeros(NV_ROBOT)
        qpos[:3] = (1 - a) * self.bp[t] + a * self.bp[t1]
        qpos[3:7] = quat_slerp(self.bq[t], self.bq[t1], a)
        qpos[7:] = (1 - a) * self.jp[t] + a * self.jp[t1]
        if t1 > t:
            qvel[:3] = (self.bp[t1] - self.bp[t]) / self.dt
            qvel[3:6] = quat_local_angvel(self.bq[t], self.bq[t1], self.dt)
            qvel[6:] = (self.jp[t1] - self.jp[t]) / self.dt
        return qpos, qvel


def fk_check(m: mujoco.MjModel, clip) -> float:
    """Max body-position error [m] of FK(joint_pos, pelvis) vs body_pos_w."""
    d = mujoco.MjData(m)
    ids = [m.body(b).id for b in DIPLO_BODIES]
    err = 0.0
    ref = Ref(clip)
    for t in range(0, ref.T, 5):
        d.qpos[:NQ_ROBOT] = ref.state(t, 0.0)[0]
        mujoco.mj_kinematics(m, d)
        err = max(err, float(np.abs(d.xpos[ids] - clip["body_pos_w"][t]).max()))
    return err


class _ContactLog:
    """Per-physics-step robot-door contact record of one replay."""

    def __init__(self, m: mujoco.MjModel, hand: str, num_steps: int):
        self.jid = m.joint("fr_" + DOOR_JOINT).id
        door_body = m.body("fr_" + DOOR_BODY).id
        self.door_geoms = {g for g in range(m.ngeom)
                           if m.geom_bodyid[g] == door_body}
        self.handle = {m.geom(name).id for name in HANDLE_GEOMS}
        self.active_hand = m.geom(f"{hand}_hand_collision").id
        self.robot_geoms = {g for g in range(m.ngeom)
                            if m.geom(g).name.endswith("_collision")
                            and not m.geom(g).name.startswith("fr_")}
        self.hand_handle = np.zeros(num_steps, bool)
        self.hand_door = np.zeros(num_steps, bool)
        self.tau_robot = np.zeros(num_steps)
        self.max_pen, self.max_pen_pair, self.k_pen = 0.0, "", 0
        self.other_force, self.other_pen, self.other_pair = 0.0, 0.0, ""
        self._f6 = np.zeros(6)

    def record(self, m: mujoco.MjModel, d: mujoco.MjData, k: int) -> None:
        """Logs robot-door contacts after physics step k."""
        anchor = d.xanchor[self.jid].copy()
        axis = d.xaxis[self.jid].copy()
        f6 = self._f6
        torque = 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self.door_geoms and g2 in self.robot_geoms:
                door_geom, robot_geom, sign = g1, g2, -1.0
            elif g2 in self.door_geoms and g1 in self.robot_geoms:
                door_geom, robot_geom, sign = g2, g1, 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            f_door = sign * (con.frame.reshape(3, 3).T @ f6[:3])
            torque += float(np.dot(np.cross(con.pos - anchor, f_door), axis))
            pen = max(0.0, -float(con.dist))
            pair = f"{m.geom(robot_geom).name} vs {m.geom(door_geom).name}"
            if pen > self.max_pen:
                self.max_pen, self.max_pen_pair, self.k_pen = pen, pair, k
            if robot_geom == self.active_hand:
                self.hand_door[k] = True
                if door_geom in self.handle:
                    self.hand_handle[k] = True
            else:
                if f6[0] > self.other_force:
                    self.other_force, self.other_pair = float(f6[0]), pair
                self.other_pen = max(self.other_pen, pen)
        self.tau_robot[k] = torque


def _replay_renderer(m: mujoco.MjModel):
    renderer = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.3, -0.4, 0.6)
    cam.distance, cam.azimuth, cam.elevation = 2.5, 140.0, -50.0
    return renderer, cam, mujoco.MjvOption()


def simulate(path: Path, pt: Perturb, frames_out: list | None = None,
             m: mujoco.MjModel | None = None) -> dict:
    """Replays one clip under pt and returns its report row.

    Args:
        path: Motion npz.
        pt: Door/placement perturbation.
        frames_out: If given, rendered frames (one per 50 Hz frame) are
            appended to it.
        m: Prebuilt model for pt; built here if None.

    Returns:
        One row of the replay report (column name -> value).
    """
    clip = np.load(path)
    m = m or build_model(pt, render=frames_out is not None)
    d = mujoco.MjData(m)
    ref = Ref(clip)
    hand = str(clip["contact_hand"])
    tau_max = TAU_MAX * pt.tau_scale
    n_main = (ref.T - 1) * SUBSTEPS
    n_tail = int(round(TAIL_S / DT))
    log = _ContactLog(m, hand, n_main + n_tail)
    qa, va = m.jnt_qposadr[log.jid], m.jnt_dofadr[log.jid]

    d.qpos[:NQ_ROBOT], d.qvel[:NV_ROBOT] = ref.state(0, 0.0)
    d.qpos[qa] = 0.0
    mujoco.mj_forward(m, d)

    q = np.zeros(n_main + n_tail)
    renderer = cam = opt = None
    if frames_out is not None:
        renderer, cam, opt = _replay_renderer(m)

    last_qpos, _ = ref.state(ref.T - 1, 0.0)
    robot_idx = np.array(sorted(log.robot_geoms))
    saved_contype = m.geom_contype[robot_idx].copy()
    saved_conaffinity = m.geom_conaffinity[robot_idx].copy()
    for k in range(n_main + n_tail):
        if k == n_main:
            m.geom_contype[robot_idx] = 0
            m.geom_conaffinity[robot_idx] = 0
        if k < n_main:
            t, s = divmod(k, SUBSTEPS)
            qpos, qvel = ref.state(t, s / SUBSTEPS)
        else:
            qpos, qvel = last_qpos, np.zeros(NV_ROBOT)
        d.qpos[:NQ_ROBOT] = qpos
        d.qvel[:NV_ROBOT] = qvel
        d.qfrc_applied[va] = seal_torque(float(d.qpos[qa]), tau_max, Q0, Q1)
        if renderer is not None and k % SUBSTEPS == 0:
            mujoco.mj_kinematics(m, d)
            renderer.update_scene(d, cam, opt)
            frames_out.append(renderer.render())
        mujoco.mj_step(m, d)
        log.record(m, d, k)
        q[k] = float(d.qpos[qa])
    m.geom_contype[robot_idx] = saved_contype
    m.geom_conaffinity[robot_idx] = saved_conaffinity
    if renderer is not None:
        renderer.close()
    return _report_row(path, pt, clip, ref, hand, q, log, n_main, n_tail)


def _report_row(path: Path, pt: Perturb, clip, ref: Ref, hand: str,
                q: np.ndarray, log: _ContactLog, n_main: int,
                n_tail: int) -> dict:
    release = int(clip["release_index"][0])
    cw = [int(x) for x in clip["contact_window"]]
    deg = np.degrees(q)
    main = deg[:n_main]
    tsec = (np.arange(n_main + n_tail) + 1) * DT
    over = np.flatnonzero(q[:n_main] > Q1)
    k_seal = int(over[0]) if len(over) else -1
    seal_window = log.hand_door[max(0, k_seal - SEAL_CONTACT_WINDOW):k_seal + 1]
    seal_by_hand = bool(k_seal >= 0 and seal_window.any())
    hit60 = np.flatnonzero(deg >= TARGET_DEG)
    hh = np.flatnonzero(log.hand_handle[:n_main])
    dq = np.diff(np.r_[0.0, deg])
    ref_deg = np.degrees(clip["door_angle"].astype(float))
    ref_vel = np.repeat(np.diff(ref_deg), SUBSTEPS)
    ref_vel = np.r_[ref_vel, np.zeros(n_tail)]
    closing = (log.tau_robot < -CLOSING_TORQUE_NM) & (ref_vel >= 0.0)
    jstep = np.abs(np.diff(ref.jp, axis=0))
    k_rel = min(release * SUBSTEPS, n_main - 1)
    nan = float("nan")
    r = dict(
        clip=path.stem, hand=hand, T=ref.T, **asdict(pt),
        max_door_deg=float(main.max()), end_door_deg=float(main[-1]),
        tail_max_deg=float(deg.max()), tail_end_deg=float(deg[-1]),
        min_door_deg=float(deg.min()),
        ref_max_deg=float(ref_deg.max()),
        ref_at_release_deg=float(ref_deg[release]),
        sim_at_release_deg=float(main[k_rel]),
        seal_broken=k_seal >= 0,
        t_seal_s=float(tsec[k_seal]) if k_seal >= 0 else nan,
        seal_by_active_hand=seal_by_hand,
        hand_handle_contact_s=float(log.hand_handle[:n_main].sum() * DT),
        hand_door_contact_s=float(log.hand_door[:n_main].sum() * DT),
        first_hand_handle_s=float(tsec[hh[0]]) if len(hh) else nan,
        last_hand_handle_s=float(tsec[hh[-1]]) if len(hh) else nan,
        ref_contact_s=f"{cw[0] / 50:.2f}-{cw[1] / 50:.2f}",
        ref_release_s=release / 50.0,
        t_door60_s=float(tsec[hit60[0]]) if len(hit60) else nan,
        reached60=bool(len(hit60)),
        reached60_tail=bool(deg.max() >= TARGET_DEG),
        max_pen_cm=100 * log.max_pen, max_pen_pair=log.max_pen_pair,
        nonactive_max_force_n=log.other_force,
        nonactive_max_pen_cm=100 * log.other_pen,
        nonactive_force_pair=log.other_pair,
        nonactive_hard_hit=log.other_force > HARD_FORCE_N,
        min_robot_torque_nm=float(log.tau_robot.min()),
        max_robot_torque_nm=float(log.tau_robot.max()),
        closing_drop_deg=float(-dq[closing & (dq < 0)].sum()),
        max_joint_step_rad=float(jstep.max()),
        max_joint_step_name=DIPLO_JOINTS[int(jstep.max(0).argmax())],
        frames_joint_step_gt_0p4=int(
            (jstep.max(1) > JOINT_STEP_FLAG_RAD).sum()),
    )
    k_pen = log.k_pen
    f_pen = k_pen // SUBSTEPS
    r["max_pen_t_s"] = float(tsec[k_pen])
    if k_pen >= n_main:
        r["max_pen_phase"] = "tail"
    elif f_pen < cw[0]:
        r["max_pen_phase"] = "approach"
    elif f_pen <= release:
        r["max_pen_phase"] = "contact"
    else:
        r["max_pen_phase"] = "post_release"
    r["max_pen_at_joint_jump"] = bool(
        f_pen < len(jstep) and jstep[f_pen].max() > JOINT_STEP_FLAG_RAD)
    r["pushed_closed"] = r["closing_drop_deg"] > PUSHED_CLOSED_DEG
    r["pass"] = bool(r["reached60"] and r["seal_by_active_hand"]
                     and r["max_pen_cm"] <= 100 * PEN_GATE_M)
    r["fail_reason"] = fail_reason(r)
    return r


def fail_reason(r: dict) -> str:
    """Returns the first matching failure reason of a report row, or ''."""
    if r["pass"]:
        return ""
    if (r["max_pen_cm"] > 100 * PEN_GATE_M and r["reached60"]
            and r["seal_by_active_hand"]):
        return "penetration_only"
    if r["hand_handle_contact_s"] == 0 and not r["seal_broken"]:
        return "no_handle_contact_seal_intact"
    if not r["seal_broken"]:
        return "handle_contact_seal_intact"
    if not r["seal_by_active_hand"]:
        return "seal_broken_by_other_geom"
    if r["pushed_closed"]:
        return "below60_door_pushed_closed"
    return "below60_released_early"


def _job(args) -> dict:
    path, pt = args
    return simulate(Path(path), pt)


def _pass_rate(rows: list[dict]) -> str:
    n_pass = sum(r["pass"] for r in rows)
    return f"{n_pass}/{len(rows)} ({100 * n_pass / max(1, len(rows)):.1f}%)"


def summarise(rows: list[dict], label: str, sel) -> str:
    """One summary line: nominal and perturbed pass rates of rows sel picks."""
    rs = [r for r in rows if sel(r)]
    nom = [r for r in rs if r["idx"] == 0]
    per = [r for r in rs if r["idx"] > 0]
    return (f"{label:<26} clips {len(nom):>3}  nominal {_pass_rate(nom):<16} "
            f"perturbed {_pass_rate(per)}")


def render_clip(path: Path, out: Path) -> None:
    """Writes an mp4 of the nominal replay of one clip."""
    import imageio.v2 as imageio
    frames: list = []
    simulate(path, Perturb(), frames_out=frames)
    imageio.mimwrite(out, frames, fps=50, macro_block_size=1)


def _annotate(rows: list[dict]) -> None:
    """Adds split, participant, retarget-gate and exclusion columns."""
    split = yaml.safe_load(SPLIT.read_text())
    eval_set = set(split["eval"])
    excl = split.get("excluded") or []
    excluded = set(excl if isinstance(excl, list) else excl.keys())
    participant = {c: p for p, cs in split["participants"].items()
                   for c in cs}
    m0b = {}
    with open(RETARGET_CSV) as fh:
        for row in csv.DictReader(fh):
            m0b[row["clip"]] = row["pass_all"] == "True"
    for r in rows:
        r["split"] = "eval" if r["clip"] in eval_set else "train"
        r["participant"] = participant.get(r["clip"], "")
        r["pass_m0b"] = m0b.get(r["clip"], False)
        r["excluded"] = r["clip"] in excluded


def _write_report(rows: list[dict], out: Path) -> None:
    head = ["clip", "participant", "hand", "split", "excluded", "pass_m0b"]
    keys = head + [k for k in rows[0] if k not in head]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                        for k, v in r.items()})
    print(f"wrote {out} ({len(rows)} runs)")


def _print_summary(rows: list[dict], n_perturb: int, seed: int) -> None:
    print(f"\nPass = door >= {TARGET_DEG:.0f} deg within the clip or the free "
          f"coast after it (robot contacts off), seal "
          f"(q>{math.degrees(Q1):.0f} deg) broken during "
          f"active-hand contact, robot-door penetration <= "
          f"{PEN_GATE_M * 100:.0f} cm. "
          f"Perturbed = {n_perturb} seeded runs per clip (seed {seed}).")
    for label, sel in [
        ("all", lambda r: True),
        ("M0b pass_all", lambda r: r["pass_m0b"]),
        ("M0b fail", lambda r: not r["pass_m0b"]),
        ("train", lambda r: r["split"] == "train"),
        ("train, not excluded",
         lambda r: r["split"] == "train" and not r["excluded"]),
        ("excluded", lambda r: r["excluded"]),
        ("eval", lambda r: r["split"] == "eval"),
        ("right hand", lambda r: r["hand"] == "right"),
        ("left hand", lambda r: r["hand"] == "left"),
        ("M0b pass_all & right",
         lambda r: r["pass_m0b"] and r["hand"] == "right"),
        ("M0b pass_all & left",
         lambda r: r["pass_m0b"] and r["hand"] == "left"),
    ]:
        print(summarise(rows, label, sel))

    for tag, sel in [("nominal", lambda r: r["idx"] == 0),
                     ("perturbed", lambda r: r["idx"] > 0)]:
        reasons = Counter(r["fail_reason"] for r in rows
                          if sel(r) and not r["pass"])
        print(f"fail reasons ({tag}): {dict(reasons.most_common())}")
        pen = [r for r in rows
               if sel(r) and r["max_pen_cm"] > 100 * PEN_GATE_M]
        phases = Counter(r["max_pen_phase"] for r in pen).most_common()
        pairs = Counter(r["max_pen_pair"] for r in pen).most_common(4)
        n_jump = sum(r["max_pen_at_joint_jump"] for r in pen)
        print(f"  pen>2cm ({tag}) {len(pen)}: phase {dict(phases)}, "
              f"at a >{JOINT_STEP_FLAG_RAD} rad/frame joint jump {n_jump}, "
              f"pair {dict(pairs)}")
        xs = [r for r in rows if sel(r)]
        n_ok = sum(r["reached60"] and r["seal_by_active_hand"] for r in xs)
        print(f"  door>=60 & seal by active hand, ignoring penetration "
              f"({tag}): {n_ok}/{len(xs)}")

    nom = [r for r in rows if r["idx"] == 0]
    n_jump_clips = sum(r["frames_joint_step_gt_0p4"] > 0 for r in nom)
    step_median = np.median([r["max_joint_step_rad"] for r in nom])
    print("clips with a >0.4 rad/frame reference joint jump:", n_jump_clips,
          f"/ {len(nom)}; max joint step median {step_median:.2f} rad/frame")
    for k in ("max_door_deg", "sim_at_release_deg", "ref_at_release_deg",
              "hand_handle_contact_s", "max_pen_cm", "nonactive_max_force_n"):
        v = np.array([r[k] for r in nom], float)
        print(f"nominal {k:<24} min {np.nanmin(v):7.2f}  "
              f"median {np.nanmedian(v):7.2f}  max {np.nanmax(v):7.2f}")
    print("nominal flags: seal_broken", sum(r["seal_broken"] for r in nom),
          "seal_by_active_hand", sum(r["seal_by_active_hand"] for r in nom),
          "pushed_closed", sum(r["pushed_closed"] for r in nom),
          "nonactive_hard_hit", sum(r["nonactive_hard_hit"] for r in nom),
          "pen>2cm", sum(r["max_pen_cm"] > 100 * PEN_GATE_M for r in nom),
          "reached60_tail", sum(r["reached60_tail"] for r in nom))


def _render_examples(nom: list[dict]) -> None:
    """Renders the first passing clip per hand and the worst nominal fail."""
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    picks = {}
    for hand in ("right", "left"):
        ok = [r for r in nom if r["hand"] == hand and r["pass"]]
        if ok:
            picks[f"pass_{hand}"] = ok[0]["clip"]
    bad = [r for r in nom if not r["pass"]]
    if bad:
        worst = min(bad, key=lambda r: (r["max_door_deg"], -r["max_pen_cm"]))
        picks["worst_fail"] = worst["clip"]
    for tag, clip in picks.items():
        out = RENDER_DIR / f"{tag}_{clip}.mp4"
        render_clip(MOTIONS / f"{clip}.npz", out)
        print(f"render {tag}: {out}")
    rule = ("first (sorted by clip id) nominal-passing right / left clip; "
            "worst fail = lowest nominal max door angle (ties: larger "
            "penetration)")
    (RENDER_DIR / "renders.json").write_text(
        json.dumps(dict(rule=rule, picks=picks), indent=1))


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perturb", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--render", type=int, default=1)
    args = ap.parse_args()

    files = sorted(MOTIONS.glob("*.npz"))
    if args.clips:
        files = [f for f in files if f.stem in args.clips]

    m_nom = build_model(Perturb())
    fk = max(fk_check(m_nom, np.load(f)) for f in files)
    print(f"FK(joint_pos, pelvis) vs body_pos_w max error over clips: "
          f"{fk * 100:.3f} cm")

    jobs = [(str(f), pt) for i, f in enumerate(files)
            for pt in sample_perturbs(args.n_perturb, args.seed, i)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    _annotate(rows)
    _write_report(rows, Path(args.report))
    _print_summary(rows, args.n_perturb, args.seed)
    if args.render:
        _render_examples([r for r in rows if r["idx"] == 0])


if __name__ == "__main__":
    main()
