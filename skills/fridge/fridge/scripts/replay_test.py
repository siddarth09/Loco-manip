"""M0d replay test: kinematically forced G1 reference vs dynamic fridge door (CPU MuJoCo).

Robot: qpos/qvel overwritten from the reference before every physics step, bodies ×1e3 mass +
gravcomp (contact impulses cannot slow it), no self/floor collision. Door: hinge + seal torque.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from fridge.assets.fridge import DOOR_BODY, DOOR_JOINT, FRIDGE_BODY, FridgeParams, fridge_spec
from fridge.assets.seal import Q0, Q1, TAU_MAX, seal_torque

ROOT = Path(__file__).resolve().parents[2]
G1_XML = Path.home() / "mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
DIPLO_PY = ROOT.parent / "boxcarry" / "boxcarry" / "data" / "diplo.py"
MOTIONS = ROOT / "fridge" / "data" / "motions"
SPLIT = ROOT / "fridge" / "data" / "split.yaml"
RETARGET_CSV = ROOT / "docs" / "retarget_report.csv"
REPORT = ROOT / "docs" / "replay_report.csv"
RENDER_DIR = ROOT / "fridge" / "scripts" / "renders"

DT = 0.005
SUBSTEPS = 4
TAIL_S = 2.0                    # free coast after the clip; robot contacts off (retreat is learned)
ROBOT_MASS_SCALE = 1e3
TARGET_DEG = 60.0
PEN_GATE_M = 0.02
SEAL_CONTACT_WINDOW = 10        # physics steps before the q > q1 crossing
HARD_FORCE_N = 50.0             # non-active geom vs door, reported flag
CLOSING_TORQUE_NM = 0.5         # robot contact torque counted as closing below -this
PUSHED_CLOSED_DEG = 2.0         # door angle lost to closing robot contact while the reference door opens/holds
JOINT_STEP_FLAG_RAD = 0.4       # per 50 Hz frame (20 rad/s)
PERTURB = dict(tau=(0.7, 1.3), damp=(0.5, 2.0), mass=(0.75, 1.5), xy=0.01, yaw_deg=2.0)
HANDLE_GEOMS = ("fr_handle_bar", "fr_handle_standoff_bottom", "fr_handle_standoff_top")


def _diplo():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_diplo", DIPLO_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DIPLO_JOINTS, mod.DIPLO_BODIES


DIPLO_JOINTS, DIPLO_BODIES = _diplo()


@dataclass
class Perturb:
    idx: int = 0
    tau_scale: float = 1.0
    damp_scale: float = 1.0
    mass_scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    dyaw_deg: float = 0.0


def sample_perturbs(n: int, seed: int, clip_idx: int) -> list[Perturb]:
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
            dyaw_deg=float(rng.uniform(-PERTURB["yaw_deg"], PERTURB["yaw_deg"])),
        ))
    return out


def build_model(pt: Perturb, render: bool = False) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for g in spec.geoms:
        if g.name.endswith("_collision"):
            g.contype, g.conaffinity = 2, 1      # vs fridge (1/1) only
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    if render:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                                rgba=[0.5, 0.5, 0.5, 1], contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[1.5, 0.5, 3.0], dir=[-0.4, -0.2, -1.0])
    p0 = FridgeParams()
    fp = FridgeParams(door_mass=p0.door_mass * pt.mass_scale,
                      hinge_damping=p0.hinge_damping * pt.damp_scale)
    h = math.radians(pt.dyaw_deg) / 2
    frame = spec.worldbody.add_frame(pos=[pt.dx, pt.dy, 0.0], quat=[math.cos(h), 0, 0, math.sin(h)])
    frame.attach_body(fridge_spec(fp).body(FRIDGE_BODY), "fr_", "")
    m = spec.compile()
    fb, db = m.body("fr_" + FRIDGE_BODY).id, m.body("fr_" + DOOR_BODY).id
    pairs = {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}
    assert (min(fb, db), max(fb, db)) in pairs, "fridge/door exclude missing"
    hinge = [m.joint(i).name for i in range(m.njnt)
             if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and not m.joint(i).name.startswith("fr_")]
    assert tuple(hinge) == DIPLO_JOINTS, "g1.xml joint order != npz joint order"
    assert m.nq == 37 and m.joint("fr_" + DOOR_JOINT).qposadr[0] == 36
    for b in range(1, m.nbody):
        if not m.body(b).name.startswith("fr_"):
            m.body_mass[b] *= ROBOT_MASS_SCALE
            m.body_inertia[b] *= ROBOT_MASS_SCALE
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def quat_slerp(q0, q1, a):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def quat_local_angvel(q0, q1, dt):
    """Body-frame angular velocity taking q0 -> q1 in dt (wxyz)."""
    dq = np.empty(4)
    mujoco.mju_mulQuat(dq, np.array([q0[0], -q0[1], -q0[2], -q0[3]]), q1)
    if dq[0] < 0:
        dq = -dq
    w = np.empty(3)
    mujoco.mju_quat2Vel(w, dq, dt)
    return w


class Ref:
    def __init__(self, z):
        self.jp = z["joint_pos"].astype(float)
        self.bp = z["body_pos_w"][:, 0].astype(float)
        self.bq = z["body_quat_w"][:, 0].astype(float)
        self.T = len(self.jp)
        self.dt = 1.0 / float(z["fps"][0])

    def state(self, t: int, a: float):
        """qpos(36), qvel(35) at t + a frames; velocity = slope of the frame segment."""
        t1 = min(t + 1, self.T - 1)
        qpos = np.empty(36)
        qvel = np.zeros(35)
        qpos[:3] = (1 - a) * self.bp[t] + a * self.bp[t1]
        qpos[3:7] = quat_slerp(self.bq[t], self.bq[t1], a)
        qpos[7:] = (1 - a) * self.jp[t] + a * self.jp[t1]
        if t1 > t:
            qvel[:3] = (self.bp[t1] - self.bp[t]) / self.dt
            qvel[3:6] = quat_local_angvel(self.bq[t], self.bq[t1], self.dt)
            qvel[6:] = (self.jp[t1] - self.jp[t]) / self.dt
        return qpos, qvel


def fk_check(m, z) -> float:
    """Max body-position error [m] of FK(joint_pos, pelvis pose) vs body_pos_w over the clip."""
    d = mujoco.MjData(m)
    ids = [m.body(b).id for b in DIPLO_BODIES]
    err = 0.0
    ref = Ref(z)
    for t in range(0, ref.T, 5):
        d.qpos[:36] = ref.state(t, 0.0)[0]
        mujoco.mj_kinematics(m, d)
        err = max(err, float(np.abs(d.xpos[ids] - z["body_pos_w"][t]).max()))
    return err


def simulate(path: Path, pt: Perturb, frames_out: list | None = None, m=None) -> dict:
    z = np.load(path)
    m = m or build_model(pt, render=frames_out is not None)
    d = mujoco.MjData(m)
    ref = Ref(z)
    hand = str(z["contact_hand"])
    release = int(z["release_index"][0])
    cw = [int(x) for x in z["contact_window"]]
    tau_max = TAU_MAX * pt.tau_scale
    jid = m.joint("fr_" + DOOR_JOINT).id
    qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    door_body = m.body("fr_" + DOOR_BODY).id
    door_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == door_body}
    handle = {m.geom(n).id for n in HANDLE_GEOMS}
    ahand = m.geom(f"{hand}_hand_collision").id
    robot_geoms = {g for g in range(m.ngeom)
                   if m.geom(g).name.endswith("_collision") and not m.geom(g).name.startswith("fr_")}

    d.qpos[:36], d.qvel[:35] = ref.state(0, 0.0)
    d.qpos[qa] = 0.0
    mujoco.mj_forward(m, d)

    n_main = (ref.T - 1) * SUBSTEPS
    n_tail = int(round(TAIL_S / DT))
    q = np.zeros(n_main + n_tail)
    ah_handle = np.zeros(n_main + n_tail, bool)
    ah_door = np.zeros(n_main + n_tail, bool)
    tau_robot = np.zeros(n_main + n_tail)
    max_pen = 0.0
    max_pen_geom = ""
    k_pen = 0
    na_force = na_pen = 0.0
    na_geom = ""
    f6 = np.zeros(6)
    cam = opt = renderer = None
    if frames_out is not None:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (0.3, -0.4, 0.6)
        cam.distance, cam.azimuth, cam.elevation = 2.5, 140.0, -50.0
        opt = mujoco.MjvOption()

    last_qpos, last_qvel = ref.state(ref.T - 1, 0.0)
    rg_idx = np.array(sorted(robot_geoms))
    saved_ct, saved_ca = m.geom_contype[rg_idx].copy(), m.geom_conaffinity[rg_idx].copy()
    for k in range(n_main + n_tail):
        if k == n_main:
            m.geom_contype[rg_idx] = 0
            m.geom_conaffinity[rg_idx] = 0
        if k < n_main:
            t, s = divmod(k, SUBSTEPS)
            qp, qv = ref.state(t, s / SUBSTEPS)
        else:
            qp, qv = last_qpos, np.zeros(35)
        d.qpos[:36] = qp
        d.qvel[:35] = qv
        d.qfrc_applied[va] = seal_torque(float(d.qpos[qa]), tau_max, Q0, Q1)
        if renderer is not None and k % SUBSTEPS == 0:
            mujoco.mj_kinematics(m, d)
            renderer.update_scene(d, cam, opt)
            frames_out.append(renderer.render())
        mujoco.mj_step(m, d)
        anchor = d.xanchor[jid].copy()
        axis = d.xaxis[jid].copy()
        tr = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in door_geoms and g2 in robot_geoms:
                dg, rg, sgn = g1, g2, -1.0
            elif g2 in door_geoms and g1 in robot_geoms:
                dg, rg, sgn = g2, g1, 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            f_door = sgn * (c.frame.reshape(3, 3).T @ f6[:3])
            tr += float(np.dot(np.cross(c.pos - anchor, f_door), axis))
            pen = max(0.0, -float(c.dist))
            if pen > max_pen:
                max_pen, max_pen_geom, k_pen = pen, f"{m.geom(rg).name} vs {m.geom(dg).name}", k
            if rg == ahand:
                ah_door[k] = True
                if dg in handle:
                    ah_handle[k] = True
            else:
                if f6[0] > na_force:
                    na_force, na_geom = float(f6[0]), f"{m.geom(rg).name} vs {m.geom(dg).name}"
                na_pen = max(na_pen, pen)
        tau_robot[k] = tr
        q[k] = float(d.qpos[qa])
    m.geom_contype[rg_idx], m.geom_conaffinity[rg_idx] = saved_ct, saved_ca
    if renderer is not None:
        renderer.close()

    deg = np.degrees(q)
    main = deg[:n_main]
    tsec = (np.arange(n_main + n_tail) + 1) * DT
    over = np.flatnonzero(q[:n_main] > Q1)
    k_seal = int(over[0]) if len(over) else -1
    seal_by_hand = bool(k_seal >= 0 and ah_door[max(0, k_seal - SEAL_CONTACT_WINDOW):k_seal + 1].any())
    hit60 = np.flatnonzero(deg >= TARGET_DEG)
    hh = np.flatnonzero(ah_handle[:n_main])
    dq = np.diff(np.r_[0.0, deg])
    ref_vel = np.repeat(np.diff(np.degrees(z["door_angle"].astype(float))), SUBSTEPS)
    ref_vel = np.r_[ref_vel, np.zeros(n_tail)]
    closing = (tau_robot < -CLOSING_TORQUE_NM) & (ref_vel >= 0.0)
    jstep = np.abs(np.diff(ref.jp, axis=0))
    k_rel = min(release * SUBSTEPS, n_main - 1)
    ref_deg = np.degrees(z["door_angle"].astype(float))
    r = dict(
        clip=path.stem, hand=hand, T=ref.T, **{k_: v for k_, v in asdict(pt).items()},
        max_door_deg=float(main.max()), end_door_deg=float(main[-1]),
        tail_max_deg=float(deg.max()), tail_end_deg=float(deg[-1]), min_door_deg=float(deg.min()),
        ref_max_deg=float(ref_deg.max()), ref_at_release_deg=float(ref_deg[release]),
        sim_at_release_deg=float(main[k_rel]),
        seal_broken=k_seal >= 0, t_seal_s=float(tsec[k_seal]) if k_seal >= 0 else float("nan"),
        seal_by_active_hand=seal_by_hand,
        hand_handle_contact_s=float(ah_handle[:n_main].sum() * DT),
        hand_door_contact_s=float(ah_door[:n_main].sum() * DT),
        first_hand_handle_s=float(tsec[hh[0]]) if len(hh) else float("nan"),
        last_hand_handle_s=float(tsec[hh[-1]]) if len(hh) else float("nan"),
        ref_contact_s=f"{cw[0] / 50:.2f}-{cw[1] / 50:.2f}", ref_release_s=release / 50.0,
        t_door60_s=float(tsec[hit60[0]]) if len(hit60) else float("nan"),
        reached60=bool(len(hit60)), reached60_tail=bool(deg.max() >= TARGET_DEG),
        max_pen_cm=100 * max_pen, max_pen_pair=max_pen_geom,
        nonactive_max_force_n=na_force, nonactive_max_pen_cm=100 * na_pen, nonactive_force_pair=na_geom,
        nonactive_hard_hit=na_force > HARD_FORCE_N,
        min_robot_torque_nm=float(tau_robot.min()), max_robot_torque_nm=float(tau_robot.max()),
        closing_drop_deg=float(-dq[closing & (dq < 0)].sum()),
        max_joint_step_rad=float(jstep.max()), max_joint_step_name=DIPLO_JOINTS[int(jstep.max(0).argmax())],
        frames_joint_step_gt_0p4=int((jstep.max(1) > JOINT_STEP_FLAG_RAD).sum()),
    )
    f_pen = k_pen // SUBSTEPS
    r["max_pen_t_s"] = float(tsec[k_pen])
    r["max_pen_phase"] = ("tail" if k_pen >= n_main else "approach" if f_pen < cw[0]
                          else "contact" if f_pen <= release else "post_release")
    r["max_pen_at_joint_jump"] = bool(f_pen < len(jstep) and jstep[f_pen].max() > JOINT_STEP_FLAG_RAD)
    r["pushed_closed"] = r["closing_drop_deg"] > PUSHED_CLOSED_DEG
    r["pass"] = bool(r["reached60"] and r["seal_by_active_hand"] and r["max_pen_cm"] <= 100 * PEN_GATE_M)
    r["fail_reason"] = fail_reason(r)
    return r


def fail_reason(r: dict) -> str:
    if r["pass"]:
        return ""
    if r["max_pen_cm"] > 100 * PEN_GATE_M and r["reached60"] and r["seal_by_active_hand"]:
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


def _job(args):
    path, pt = args
    return simulate(Path(path), pt)


def summarise(rows: list[dict], label: str, sel) -> str:
    rs = [r for r in rows if sel(r)]
    nom = [r for r in rs if r["idx"] == 0]
    per = [r for r in rs if r["idx"] > 0]
    f = lambda xs: f"{sum(r['pass'] for r in xs)}/{len(xs)} ({100 * sum(r['pass'] for r in xs) / max(1, len(xs)):.1f}%)"
    return f"{label:<26} clips {len(nom):>3}  nominal {f(nom):<16} perturbed {f(per)}"


def render_clip(path: Path, out: Path):
    import imageio.v2 as imageio
    frames: list = []
    simulate(path, Perturb(), frames_out=frames)
    imageio.mimwrite(out, frames, fps=50, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perturb", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--render", type=int, default=1)
    args = ap.parse_args()

    files = sorted(MOTIONS.glob("*.npz"))
    if args.clips:
        files = [f for f in files if f.stem in args.clips]
    split = yaml.safe_load(SPLIT.read_text())
    eval_set = set(split["eval"])
    excl = split.get("excluded") or []
    excluded = set(excl if isinstance(excl, list) else excl.keys())
    part = {c: p for p, cs in split["participants"].items() for c in cs}
    m0b = {}
    with open(RETARGET_CSV) as fh:
        for row in csv.DictReader(fh):
            m0b[row["clip"]] = row["pass_all"] == "True"

    m_nom = build_model(Perturb())
    fk = max(fk_check(m_nom, np.load(f)) for f in files)
    print(f"FK(joint_pos, pelvis) vs body_pos_w max error over clips: {fk * 100:.3f} cm")

    jobs = [(str(f), pt) for i, f in enumerate(files) for pt in sample_perturbs(args.n_perturb, args.seed, i)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    for r in rows:
        r["split"] = "eval" if r["clip"] in eval_set else "train"
        r["participant"] = part.get(r["clip"], "")
        r["pass_m0b"] = m0b.get(r["clip"], False)
        r["excluded"] = r["clip"] in excluded

    head = ["clip", "participant", "hand", "split", "excluded", "pass_m0b"]
    keys = head + [k for k in rows[0] if k not in head]
    out = Path(args.report)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {out} ({len(rows)} runs)")

    print(f"\nPass = door >= {TARGET_DEG:.0f} deg within the clip or the free coast after it (robot contacts off), seal (q>{math.degrees(Q1):.0f} deg) broken during "
          f"active-hand contact, robot-door penetration <= {PEN_GATE_M * 100:.0f} cm. "
          f"Perturbed = {args.n_perturb} seeded runs per clip (seed {args.seed}).")
    for label, sel in [
        ("all", lambda r: True),
        ("M0b pass_all", lambda r: r["pass_m0b"]),
        ("M0b fail", lambda r: not r["pass_m0b"]),
        ("train", lambda r: r["split"] == "train"),
        ("train, not excluded", lambda r: r["split"] == "train" and not r["excluded"]),
        ("excluded", lambda r: r["excluded"]),
        ("eval", lambda r: r["split"] == "eval"),
        ("right hand", lambda r: r["hand"] == "right"),
        ("left hand", lambda r: r["hand"] == "left"),
        ("M0b pass_all & right", lambda r: r["pass_m0b"] and r["hand"] == "right"),
        ("M0b pass_all & left", lambda r: r["pass_m0b"] and r["hand"] == "left"),
    ]:
        print(summarise(rows, label, sel))

    from collections import Counter
    for tag, sel in [("nominal", lambda r: r["idx"] == 0), ("perturbed", lambda r: r["idx"] > 0)]:
        c = Counter(r["fail_reason"] for r in rows if sel(r) and not r["pass"])
        print(f"fail reasons ({tag}): {dict(c.most_common())}")
        pen = [r for r in rows if sel(r) and r["max_pen_cm"] > 100 * PEN_GATE_M]
        print(f"  pen>2cm ({tag}) {len(pen)}: phase {dict(Counter(r['max_pen_phase'] for r in pen).most_common())}, "
              f"at a >{JOINT_STEP_FLAG_RAD} rad/frame joint jump {sum(r['max_pen_at_joint_jump'] for r in pen)}, "
              f"pair {dict(Counter(r['max_pen_pair'] for r in pen).most_common(4))}")
        xs = [r for r in rows if sel(r)]
        print(f"  door>=60 & seal by active hand, ignoring penetration ({tag}): "
              f"{sum(r['reached60'] and r['seal_by_active_hand'] for r in xs)}/{len(xs)}")
    nom = [r for r in rows if r["idx"] == 0]
    print("clips with a >0.4 rad/frame reference joint jump:", sum(r["frames_joint_step_gt_0p4"] > 0 for r in nom),
          f"/ {len(nom)}; max joint step median {np.median([r['max_joint_step_rad'] for r in nom]):.2f} rad/frame")
    stats = lambda k: np.array([r[k] for r in nom], float)
    for k in ("max_door_deg", "sim_at_release_deg", "ref_at_release_deg", "hand_handle_contact_s", "max_pen_cm",
              "nonactive_max_force_n"):
        v = stats(k)
        print(f"nominal {k:<24} min {np.nanmin(v):7.2f}  median {np.nanmedian(v):7.2f}  max {np.nanmax(v):7.2f}")
    print("nominal flags: seal_broken", sum(r["seal_broken"] for r in nom), "seal_by_active_hand",
          sum(r["seal_by_active_hand"] for r in nom), "pushed_closed", sum(r["pushed_closed"] for r in nom),
          "nonactive_hard_hit", sum(r["nonactive_hard_hit"] for r in nom), "pen>2cm",
          sum(r["max_pen_cm"] > 100 * PEN_GATE_M for r in nom), "reached60_tail", sum(r["reached60_tail"] for r in nom))

    if args.render:
        RENDER_DIR.mkdir(parents=True, exist_ok=True)
        picks = {}
        for h in ("right", "left"):
            ok = [r for r in nom if r["hand"] == h and r["pass"]]
            if ok:
                picks[f"pass_{h}"] = ok[0]["clip"]
        bad = [r for r in nom if not r["pass"]]
        if bad:
            worst = min(bad, key=lambda r: (r["max_door_deg"], -r["max_pen_cm"]))
            picks["worst_fail"] = worst["clip"]
        for tag, c in picks.items():
            outp = RENDER_DIR / f"{tag}_{c}.mp4"
            render_clip(MOTIONS / f"{c}.npz", outp)
            print(f"render {tag}: {outp}")
        (RENDER_DIR / "renders.json").write_text(json.dumps(
            dict(rule="first (sorted by clip id) nominal-passing right / left clip; worst fail = lowest nominal "
                      "max door angle (ties: larger penetration)", picks=picks), indent=1))


if __name__ == "__main__":
    main()
