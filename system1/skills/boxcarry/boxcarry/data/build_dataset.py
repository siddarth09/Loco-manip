"""DiPLO -> boxcarry motions: select, order-check, replay-filter, split, convert, report.

    python -m boxcarry.data.build_dataset [--workers 8]

Outputs (paths in diplo.yaml): motions_out/*.npz, split_file, report (docs/data_report.md),
and motions_out/replay_stats.json (raw per-clip numbers the report is generated from).
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
import yaml

from boxcarry.data import diplo
from boxcarry.tasks.links import FEET_BODIES, HAND_BODIES, NONHAND_BODIES, check_links

_M: mujoco.MjModel | None = None
_D: mujoco.MjData | None = None


def _setup() -> dict:
    m = diplo.replay_model()
    joints, bodies = diplo.model_names(m)
    jmap, bmap = diplo.index_maps(joints, bodies)
    check_links(m, set(bodies))
    box_g = m.geom(diplo.BOX_GEOM).id
    floor_g = m.geom("floor").id
    robot_geoms = [
        g for g in range(m.ngeom)
        if (m.geom_contype[g] or m.geom_conaffinity[g])
        and m.body(m.geom_bodyid[g]).name in bodies
    ]
    geom_body = [m.body(m.geom_bodyid[g]).name for g in robot_geoms]
    hinge = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    assert [m.joint(i).name for i in hinge] == joints
    return dict(
        jmap=jmap, bmap=bmap, box_g=box_g, floor_g=floor_g, robot_geoms=robot_geoms,
        geom_body=geom_body, jnt_range=m.jnt_range[hinge].copy(),
        box_qadr=m.jnt_qposadr[m.joint("box_joint").id], bodies=bodies, joints=joints,
        hand_origin_bodies=[m.body(n).id for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")],
    )


def _init_worker():
    global _M, _D
    _M = diplo.replay_model()
    _D = mujoco.MjData(_M)


def replay(traj: dict, b: int, S: dict, c: dict) -> dict:
    """Kinematic replay of solve b. Per-frame signed distances -> per-clip stats."""
    m, d = _M, _D
    assert m is not None and d is not None
    T = traj["dof_pos"].shape[1]
    G = len(S["robot_geoms"])
    dist_box = np.empty((T, G))
    hand_origin_depth = np.empty((T, 2))
    half = np.array(diplo.box_half_extents())
    dist_floor = np.empty((T, G))
    box_floor = np.empty(T)
    ft = np.zeros(6)
    qa = S["box_qadr"]
    for t in range(T):
        d.qpos[:3] = traj["root_pos"][b, t]
        d.qpos[3:7] = traj["root_rot"][b, t]
        d.qpos[7:36] = traj["dof_pos"][b, t]  # DiPLO order == MuJoCo order, asserted by index_maps
        d.qpos[qa:qa + 3] = traj["object_pos"][b, t]
        d.qpos[qa + 3:qa + 7] = traj["object_rot"][b, t]
        mujoco.mj_kinematics(m, d)
        for k, g in enumerate(S["robot_geoms"]):
            dist_box[t, k] = mujoco.mj_geomDistance(m, d, g, S["box_g"], 0.2, ft)
            dist_floor[t, k] = mujoco.mj_geomDistance(m, d, g, S["floor_g"], 0.2, ft)
        box_floor[t] = mujoco.mj_geomDistance(m, d, S["box_g"], S["floor_g"], 0.2, ft)
        bx = d.geom_xpos[S["box_g"]]
        bR = d.geom_xmat[S["box_g"]].reshape(3, 3)
        for k, hb in enumerate(S["hand_origin_bodies"]):
            p = bR.T @ (d.xpos[hb] - bx)
            hand_origin_depth[t, k] = max(float(np.min(half - np.abs(p))), 0.0)

    gb = np.array(S["geom_body"])
    hand = np.isin(gb, HAND_BODIES)
    nonhand = np.isin(gb, NONHAND_BODIES)
    feet = np.isin(gb, FEET_BODIES)

    q = traj["dof_pos"][b]
    lo, hi = S["jnt_range"][:, 0], S["jnt_range"][:, 1]
    jl = np.maximum(np.maximum(lo - q, q - hi), 0.0)

    seg = np.full(T, "body", dtype=object)
    seg[: c["head_frames"]] = "head"
    seg[T - c["tail_frames"]:] = "tail"

    pen_nonhand = np.maximum(-dist_box[:, nonhand | feet].min(1), 0)
    pen_hand_geom = np.maximum(-dist_box[:, hand].min(1), 0)
    pen_hand = hand_origin_depth.max(1)
    pen_floor = np.maximum(-dist_floor[:, ~hand].min(1), 0)
    pen_floor_hand_geom = np.maximum(-dist_floor[:, hand].min(1), 0)
    pen_box_floor = np.maximum(-box_floor, 0)
    jl_max = jl.max(1)

    in_c = dist_box < c["contact"]["distance_m"]
    nonhand_names = [n for n in NONHAND_BODIES]
    links_in = np.stack(
        [(in_c[:, gb == n]).any(1) for n in nonhand_names], 1
    )
    n_nonhand = links_in.sum(1)
    hand_in = in_c[:, hand].any(1)
    z0 = traj["object_pos"][b, 0, 2]
    carry = (traj["object_pos"][b, :, 2] > z0 + c["contact"]["lifted_m"]) & (seg == "body")
    any_robot_near = in_c.any(1)
    unsupported = (box_floor > c["contact"]["distance_m"]) & ~any_robot_near

    def segmax(x):
        return {s: float(x[seg == s].max()) if (seg == s).any() else 0.0 for s in ("head", "body", "tail")}

    def argfirst(x, thr):
        i = np.nonzero(x > thr)[0]
        return int(i[0]) if len(i) else -1

    f = c["filter"]
    return dict(
        T=int(T),
        pen_nonhand=segmax(pen_nonhand),
        pen_hand=segmax(pen_hand),
        pen_hand_geom=segmax(pen_hand_geom),
        pen_floor=segmax(pen_floor),
        pen_floor_hand_geom=segmax(pen_floor_hand_geom),
        pen_box_floor=segmax(pen_box_floor),
        joint_limit=segmax(jl_max),
        first_bad=dict(  # first frame over threshold, any segment
            nonhand=argfirst(pen_nonhand, f["nonhand_box_penetration_m"]),
            hand=argfirst(pen_hand, f["hand_box_penetration_m"]),
            floor=argfirst(pen_floor, f["robot_floor_penetration_m"]),
            box_floor=argfirst(pen_box_floor, f["box_floor_penetration_m"]),
            joint_limit=argfirst(jl_max, f["joint_limit_violation_rad"]),
        ),
        carry_frames=int(carry.sum()),
        nonhand_mean_carry=float(n_nonhand[carry].mean()) if carry.any() else 0.0,
        nonhand_max_carry=int(n_nonhand[carry].max()) if carry.any() else 0,
        frac_ge2_carry=float((n_nonhand[carry] >= 2).mean()) if carry.any() else 0.0,
        hand_contact_frac_carry=float(hand_in[carry].mean()) if carry.any() else 0.0,
        link_contact_frac_carry={
            n: float(links_in[carry, i].mean()) if carry.any() else 0.0
            for i, n in enumerate(nonhand_names)
        },
        unsupported_box_frames=int((unsupported & (seg == "body")).sum()),
        box_max_z=float(traj["object_pos"][b, :, 2].max()),
    )


def _check_meta_alignment(name: str, kin, sb, mm: dict) -> None:
    B = sb["dof_pos"].shape[0]
    assert mm["n_tube"] == B == len(mm["cost"]) == len(mm["dof_rmse"]), name
    assert list(mm["kept"]) == list(range(B)), f"{name}: kept != range(B)"
    assert mm["frames"] == sb["dof_pos"].shape[1] == kin["dof_pos"].shape[1], name
    rmse = np.sqrt(((sb["dof_pos"] - kin["dof_pos"]) ** 2).mean((1, 2)))
    err = np.abs(rmse - np.array(mm["dof_rmse"])).max()
    assert err < 1e-4, f"{name}: meta dof_rmse not aligned with sbto index (max err {err})"


def _vel_rel_err(x, v, dt):
    sl = slice(1, -1)
    fd = np.gradient(x, dt, axis=0)[sl]
    return float(np.linalg.norm(fd - v[sl]) / max(np.linalg.norm(v[sl]), 1e-9))


def process(name: str) -> dict:
    c = diplo.cfg()
    S = _setup()
    mm = diplo.meta()["motions"][name]
    root = diplo.path("diplo_dir") / name
    kin = dict(np.load(root / "kinematic_traj.npz"))
    sb = dict(np.load(root / "sbto_traj.npz"))
    for z in (kin, sb):
        assert float(z["fps"][0]) == c["fps"], f"{name}: fps {z['fps']}"
    _check_meta_alignment(name, kin, sb, mm)
    b = int(np.argmin(mm["cost"]))
    out = dict(
        name=name, sbto_index=b, cost=float(mm["cost"][b]), n_tube=len(mm["cost"]),
        cost_median=float(np.median(mm["cost"])), stats=replay(sb, b, S, c),
    )
    if diplo.ORIGINAL_RE.match(name):
        out["kin_stats"] = replay(kin, 0, S, c)
    dt = 1.0 / c["fps"]
    out["vel_err"] = dict(
        joint=_vel_rel_err(sb["dof_pos"][b], sb["dof_vel"][b], dt),
        body_lin=_vel_rel_err(sb["body_pos_w"][b], sb["body_lin_vel_w"][b], dt),
        object_lin=_vel_rel_err(sb["object_pos"][b], sb["object_lin_vel"][b], dt),
    )
    return out


def verdict(st: dict, f: dict) -> list[str]:
    """Drop reasons, simulated segment only (head/tail are unsimulated and trimmed)."""
    checks = (
        ("pen_nonhand", "nonhand_box_penetration_m", "non-hand box penetration", "m"),
        ("pen_hand", "hand_box_penetration_m", "hand-origin box penetration", "m"),
        ("pen_floor", "robot_floor_penetration_m", "robot floor penetration", "m"),
        ("pen_box_floor", "box_floor_penetration_m", "box floor penetration", "m"),
        ("joint_limit", "joint_limit_violation_rad", "joint limit violation", "rad"),
    )
    return [
        f"{lab} {st[k]['body']:.3f} {u}"
        for k, thr, lab, u in checks
        if st[k]["body"] > f[thr]
    ]


def clearance(sb, b: int, S: dict, frames: range) -> np.ndarray:
    """Per frame: min signed distance from any robot collision geom to the box."""
    m, d = _M, _D
    assert m is not None and d is not None
    qa = S["box_qadr"]
    ft = np.zeros(6)
    out = np.empty(len(frames))
    for i, t in enumerate(frames):
        d.qpos[:3] = sb["root_pos"][b, t]
        d.qpos[3:7] = sb["root_rot"][b, t]
        d.qpos[7:36] = sb["dof_pos"][b, t]
        d.qpos[qa:qa + 3] = sb["object_pos"][b, t]
        d.qpos[qa + 3:qa + 7] = sb["object_rot"][b, t]
        mujoco.mj_kinematics(m, d)
        out[i] = min(
            mujoco.mj_geomDistance(m, d, g, S["box_g"], 0.5, ft) for g in S["robot_geoms"]
        )
    return out


def convert(name: str, b: int, S: dict, out_dir: Path) -> Path:
    """Chosen solve, simulated segment [head, T-tail), entity order."""
    c = diplo.cfg()
    sb = np.load(diplo.path("diplo_dir") / name / "sbto_traj.npz")
    T = sb["dof_pos"].shape[1]
    t = slice(c["head_frames"], T - c["tail_frames"])
    j, bm = S["jmap"], S["bmap"]
    dst = out_dir / f"{name}.npz"
    np.savez(
        dst,
        fps=np.array([c["fps"]]),
        joint_pos=sb["dof_pos"][b, t][:, j].astype(np.float32),
        joint_vel=sb["dof_vel"][b, t][:, j].astype(np.float32),
        body_pos_w=sb["body_pos_w"][b, t][:, bm].astype(np.float32),
        body_quat_w=sb["body_quat_w"][b, t][:, bm].astype(np.float32),
        body_lin_vel_w=sb["body_lin_vel_w"][b, t][:, bm].astype(np.float32),
        body_ang_vel_w=sb["body_ang_vel_w"][b, t][:, bm].astype(np.float32),
        object_pos_w=sb["object_pos"][b, t].astype(np.float32),
        object_quat_w=sb["object_rot"][b, t].astype(np.float32),
        object_lin_vel_w=sb["object_lin_vel"][b, t].astype(np.float32),
        object_ang_vel_w=sb["object_ang_vel"][b, t].astype(np.float32),
        sbto_index=np.array([b]),
        source_frames=np.array([c["head_frames"], T - c["tail_frames"]]),
        box_clearance=clearance(sb, b, S, range(T)[t]).astype(np.float32),
    )
    return dst


def d4_duplicates(names: list[str], out_dir: Path) -> list[dict]:
    """Per original clip: max |diff| of each variant's converted robot/box arrays vs identity."""
    groups = defaultdict(list)
    for n in names:
        groups[diplo.parse_dir(n)[1]].append(n)
    rows = []
    for orig, ns in sorted(groups.items()):
        if orig not in ns:
            continue
        a = np.load(out_dir / f"{orig}.npz")
        for n in sorted(ns):
            if n == orig:
                continue
            v = np.load(out_dir / f"{n}.npz")
            same_T = a["joint_pos"].shape == v["joint_pos"].shape
            rows.append(dict(
                orig=orig, variant=diplo.parse_dir(n)[2], same_T=same_T,
                joint=float(np.abs(a["joint_pos"] - v["joint_pos"]).max()) if same_T else float("nan"),
                root=float(np.abs(a["body_pos_w"][:, 0] - v["body_pos_w"][:, 0]).max()) if same_T else float("nan"),
                box_pos=float(np.abs(a["object_pos_w"] - v["object_pos_w"]).max()) if same_T else float("nan"),
            ))
    return rows


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def write_report(results: list[dict], kept: dict, dropped: dict, split: dict, path: Path,
                 dups: list[dict]) -> None:
    c = diplo.cfg()
    f = c["filter"]
    L = []
    w = L.append
    w("# DiPLO data report")
    w("")
    w(f"Generated by `boxcarry/data/build_dataset.py` on {datetime.date.today()}. "
      "Do not edit by hand; rerun the script.")
    w("")
    w("## Source and checks")
    w("")
    w(f"- Dataset: `{c['diplo_dir']}` (HF `Atarilab/diplo-dataset`), {len(results)} motion dirs.")
    w("- Joint order and body order asserted equal (as sets, then index-mapped) to the "
      "boxcarry robot entity (`g1_29dof_rev_1_0`); the index maps are the identity.")
    w("- fps == 50 asserted for every kinematic and SBTO file.")
    w("- `conversion_meta.json` cost/dof_rmse asserted aligned with the SBTO batch index "
      "(recomputed dof RMSE vs kinematic matches meta to < 1e-4 for every dir).")
    w(f"- Reference per dir: lowest-cost SBTO solve (`{c['reference']}`).")
    w(f"- Box: primitive, half extents {c['box_half_extents']} m (see walkthrough for derivation).")
    w("")
    w("## Filter thresholds")
    w("")
    w("Revision (2026-12-06, after the first full run): hand/wrist capsules were removed from "
      "the robot-floor check, for the same reason they are not used in the box check (their "
      "depth measures the hand-model mismatch, not the clip). First run with them included: "
      "112 kept, 120 dropped (88 for robot floor penetration). Thresholds unchanged.")
    w("")
    for k, v in f.items():
        w(f"- `{k}`: {v}")
    w(f"- contact distance {c['contact']['distance_m']} m; carry frames = box z > frame-0 z + "
      f"{c['contact']['lifted_m']} m")
    w("")
    w(f"## Outcome: {len(kept)} kept, {len(dropped)} dropped of {len(results)}")
    w("")
    reasons = Counter(r.rsplit(" ", 2)[0] for v in dropped.values() for r in v)
    for r, n in reasons.most_common():
        w(f"- {r}: {n} dirs")
    w("")
    w("## Split")
    w("")
    w(f"Held-out subject: **{split['heldout_subject']}** (all its D4 augmentations).")
    w("")
    w("| subject | original clips | dirs total | dirs kept | split |")
    w("|---|---|---|---|---|")
    by_sub = defaultdict(lambda: [set(), 0, 0])
    for r in results:
        s, o, _ = diplo.parse_dir(r["name"])
        by_sub[s][0].add(o)
        by_sub[s][1] += 1
        by_sub[s][2] += r["name"] in kept
    for s in sorted(by_sub, key=lambda x: int(x[3:])):
        o, n, k = by_sub[s]
        w(f"| {s} | {len(o)} | {n} | {k} | {'eval' if s == split['heldout_subject'] else 'train'} |")
    w("")
    w(f"Train dirs: {len(split['train'])}; eval dirs: {len(split['eval'])}.")
    w("")
    w("## Non-hand contact during carry (bear-hug measurement, kept dirs, chosen SBTO solve)")
    w("")
    w("Not used for filtering. Distance-based (geom-box signed distance < contact distance) "
      "on the kinematic replay of the reference, so it measures what the reference asks for, "
      "not what a policy will do.")
    w("")
    ks = [r for r in results if r["name"] in kept]
    assert ks, "no dirs kept"
    fr = np.array([r["stats"]["frac_ge2_carry"] for r in ks])
    mn = np.array([r["stats"]["nonhand_mean_carry"] for r in ks])
    hf = np.array([r["stats"]["hand_contact_frac_carry"] for r in ks])
    w("| quantity | min | p25 | median | p75 | max |")
    w("|---|---|---|---|---|---|")
    for lab, x in (("fraction of carry frames with >=2 non-hand links", fr),
                   ("mean non-hand links in contact during carry", mn),
                   ("fraction of carry frames with any hand contact", hf)):
        w(f"| {lab} | {x.min():.3f} | {_pct(x, 25):.3f} | {_pct(x, 50):.3f} | "
          f"{_pct(x, 75):.3f} | {x.max():.3f} |")
    w("")
    w(f"Dirs with frac(>=2 non-hand) == 0: {int((fr == 0).sum())} of {len(ks)}; "
      f">= 0.5: {int((fr >= 0.5).sum())}.")
    w("")
    w("Per-link fraction of carry frames in contact (median over kept dirs):")
    w("")
    for n in NONHAND_BODIES:
        x = np.array([r["stats"]["link_contact_frac_carry"][n] for r in ks])
        w(f"- `{n}`: {_pct(x, 50):.3f} (max {x.max():.3f})")
    w("")
    w("## Why SBTO and not the kinematic reference (29 original clips)")
    w("")
    orig = [r for r in results if "kin_stats" in r]
    w("| metric (max over frames, per clip; median over clips) | kinematic | SBTO min-cost |")
    w("|---|---|---|")
    for key, lab in (("pen_nonhand", "non-hand box penetration, body segment [m]"),
                     ("pen_hand", "hand-origin box penetration, body segment [m]"),
                     ("pen_hand_geom", "hand capsule box penetration, body segment [m]"),
                     ("pen_floor", "robot floor penetration (no hand geoms), body segment [m]"),
                     ("pen_floor_hand_geom", "hand capsule floor penetration, body segment [m]"),
                     ("pen_box_floor", "box floor penetration, body segment [m]")):
        a = np.median([r["kin_stats"][key]["body"] for r in orig])
        bb = np.median([r["stats"][key]["body"] for r in orig])
        w(f"| {lab} | {a:.4f} | {bb:.4f} |")
    a = np.median([r["kin_stats"]["unsupported_box_frames"] for r in orig])
    bb = np.median([r["stats"]["unsupported_box_frames"] for r in orig])
    w(f"| frames with box off the floor and no robot geom within contact distance | {a:.0f} | {bb:.0f} |")
    a = np.median([r["kin_stats"]["frac_ge2_carry"] for r in orig])
    bb = np.median([r["stats"]["frac_ge2_carry"] for r in orig])
    w(f"| fraction of carry frames with >=2 non-hand links | {a:.3f} | {bb:.3f} |")
    w("")
    w("## D4 augmentations vs identity (converted arrays, max |diff|)")
    w("")
    w("Rotation variants turn the box about its own z axis. With a square-footprint box "
      "the geometry is unchanged, so a variant whose robot arrays equal the identity's is a "
      "duplicate for training except for the box-yaw label.")
    w("")
    w("| variant | n | max joint_pos diff [rad] | max root pos diff [m] | max box pos diff [m] |")
    w("|---|---|---|---|---|")
    byv = defaultdict(list)
    for r in dups:
        byv[r["variant"]].append(r)
    for v, rs in sorted(byv.items()):
        w(f"| {v} | {len(rs)} | {max(r['joint'] for r in rs):.2e} | "
          f"{max(r['root'] for r in rs):.2e} | {max(r['box_pos'] for r in rs):.2e} |")
    w("")
    w("## Velocity consistency (chosen solve, relative L2 error vs central difference)")
    w("")
    for k in ("joint", "body_lin", "object_lin"):
        x = np.array([r["vel_err"][k] for r in results])
        w(f"- {k}: median {np.median(x):.3f}, max {x.max():.3f}")
    w("")
    w("Dataset velocities are kept (simulator instantaneous values); the gap to central "
      "differences of 50 Hz positions is expected at this magnitude.")
    w("")
    w("## Every dir")
    w("")
    w("Penetrations / joint-limit: max over head / body / tail segment; only `body` "
      "(simulated) is filtered and kept. `hand pen` = depth of the wrist_yaw_link origin "
      "inside the box; `hand geom` = hand/wrist capsule depth in the box (report only, "
      "hand-model mismatch, see walkthrough); `floor pen` excludes hand/wrist capsules, "
      "whose floor depth is `hand-floor`. "
      "`>=2nh` = fraction of carry frames with >= 2 non-hand links in contact.")
    w("")
    w("| dir | sbto idx | cost (median) | nonhand pen [m] | hand pen [m] | hand geom [m] | "
      "floor pen [m] | hand-floor [m] | jl [rad] | carry fr | >=2nh | verdict |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def hbt(x):
        return f"{x['head']:.3f} / {x['body']:.3f} / {x['tail']:.3f}"

    for r in sorted(results, key=lambda r: r["name"]):
        st = r["stats"]
        v = "kept" if r["name"] in kept else "DROP: " + "; ".join(dropped[r["name"]])
        w(f"| {r['name']} | {r['sbto_index']}/{r['n_tube']} | {r['cost']:.1f} ({r['cost_median']:.1f}) | "
          f"{hbt(st['pen_nonhand'])} | {hbt(st['pen_hand'])} | {hbt(st['pen_hand_geom'])} | "
          f"{hbt(st['pen_floor'])} | {hbt(st['pen_floor_hand_geom'])} | "
          f"{hbt(st['joint_limit'])} | {st['carry_frames']} | {st['frac_ge2_carry']:.2f} | {v} |")
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N dirs only")
    args = ap.parse_args()

    c = diplo.cfg()
    root = diplo.path("diplo_dir")
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and diplo.DIR_RE.match(p.name))
    assert set(names) == set(diplo.meta()["motions"]), "dirs != conversion_meta motions"
    assert float(diplo.meta()["fps"]) == c["fps"]
    tf = diplo.meta()["transition_frames"]
    assert tf[0] == c["head_frames"] and tf[1] == c["tail_frames"], tf
    if args.limit:
        names = names[: args.limit]
    S = _setup()
    print(f"[build] {len(names)} dirs, order maps identity: "
          f"{(S['jmap'] == np.arange(29)).all() and (S['bmap'] == np.arange(30)).all()}")

    with mp.get_context("fork").Pool(args.workers, initializer=_init_worker) as pool:
        results = pool.map(process, names, chunksize=1)

    kept, dropped = {}, {}
    for r in results:
        why = verdict(r["stats"], c["filter"])
        (dropped if why else kept)[r["name"]] = why if why else r["sbto_index"]

    held = c["heldout_subject"]
    train = sorted(n for n in kept if diplo.parse_dir(n)[0] != held)
    ev = sorted(n for n in kept if diplo.parse_dir(n)[0] == held)
    assert not {diplo.parse_dir(n)[1] for n in train} & {diplo.parse_dir(n)[1] for n in ev}

    out_dir = diplo.path("motions_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    _init_worker()
    for n in train + ev:
        convert(n, kept[n], S, out_dir)
    (out_dir / "replay_stats.json").write_text(json.dumps(results, indent=1))

    split = dict(
        generated_by="boxcarry/data/build_dataset.py",
        date=str(datetime.date.today()),
        motions_dir=c["motions_out"],
        heldout_subject=held,
        box_half_extents=c["box_half_extents"],
        train=train,
        eval=ev,
        sbto_index={n: int(kept[n]) for n in train + ev},
        dropped={n: v for n, v in sorted(dropped.items())},
    )
    diplo.path("split_file").write_text(yaml.safe_dump(split, sort_keys=False))
    dups = d4_duplicates(train + ev, out_dir)
    write_report(results, kept, dropped, split, diplo.path("report"), dups)
    print(f"[build] kept {len(kept)} dropped {len(dropped)}; train {len(train)} eval {len(ev)}")
    print(f"[build] wrote {diplo.path('split_file')}, {diplo.path('report')}, {out_dir}")


if __name__ == "__main__":
    main()
