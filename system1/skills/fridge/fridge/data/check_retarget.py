"""Check retargeted fridge motions against the retarget gates; render a few clips.

  MUJOCO_GL=egl .venv-retarget/bin/python -m fridge.data.check_retarget [--render 0|1] [--motions DIR --report CSV]

Gates per clip:
  hand: median |hand capsule centre - hook target| over the reference contact window <= 3 cm.
    Hook target = handle_grasp site moved -x (door frame) into the gap between bar and door face,
    rotated with the door angle; |hand - handle_grasp site| is reported too (>= gap/2 + bar radius by design).
  limits: max joint-limit violation <= 1e-3 rad
  skate: max stance-foot xy drift from stance onset <= 2 cm (frame 0 included)
  drag: foot xy travel on frames with ankle height above stance < 2 cm and xy speed > 0.3 m/s <= 5 cm per foot
  door overlap: max robot penetration into door panel + handle <= 1 cm over the clip, excluding the
    active hand capsule vs the handle geoms inside the reference contact window
  joint step: max |joint_pos[t+1] - joint_pos[t]| <= 0.15 rad per 50 Hz frame
  inter-frame overlap: door overlap rule at SUBFRAMES points between consecutive frames (joint and base
    position linear, base quat nlerp, door angle linear); contact exclusion when both frames are in it
Writes docs/retarget_report.csv; renders to fridge/data/renders/. On the default motions dir also rewrites
split.yaml: train = train_all minus clips failing skate/drag (`excluded`), plus `eval_gate_status`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from fridge.assets.fridge import DOOR_JOINT, FRIDGE_BODY, fridge_spec

from fridge.data import retarget as rt

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "retarget_report.csv"
RENDER_DIR = Path(__file__).resolve().parent / "renders"

HAND_GATE_M = 0.03
LIMIT_GATE_RAD = 1e-3
SKATE_GATE_M = 0.02
DRAG_H_M = 0.02
DRAG_V_MS = 0.3
DRAG_GATE_M = 0.05
SOFT_LIMIT_FACTOR = 0.9
PEN_GATE_M = 0.01
STEP_GATE_RAD = 0.15
SUBFRAMES = 4
RENDER_CLIPS = ("s108_573", "s101_1290", "s28_2250")



# Train clips excluded for reasons outside the gates (task success needs door >= 60 deg at episode end).
MANUAL_EXCLUDE = {
    "s20_3000": "reference door closing at clip end (49.8 deg), free coast ends below 60 deg",
}
# Eval clips kept, with the same property recorded.
EVAL_NOTES = {
    "s108_573": "reference door 59.1 deg at clip end; free coast below 60 deg: reference alone cannot meet the end-angle criterion",
    "s110_3720": "reference door 52.3 deg at clip end, closing; free coast below 60 deg: reference alone cannot meet the end-angle criterion",
}

def scene_model() -> mujoco.MjModel:
    """G1 (hand sites) + floor + fridge (fridge/assets/fridge.py, prefix fr_) + target marker."""
    spec = mujoco.MjSpec.from_file(str(rt.G1_XML))
    for s in rt.SIDES:
        spec.body(f"{s}_wrist_yaw_link").add_site(name=f"{s}_hand_centre", pos=rt.HAND_SITE_POS[s], size=[0.01] * 3)
    wb = spec.worldbody
    wb.add_light(pos=[1.5, 0.5, 3.0], dir=[-0.4, -0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], rgba=[0.35, 0.35, 0.38, 1])
    wb.add_frame().attach_body(fridge_spec().body(FRIDGE_BODY), "fr_", "")
    tgt = wb.add_body(name="target", mocap=True)
    tgt.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 1],
                 contype=0, conaffinity=0)
    return spec.compile()


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def qpos_from(z, t):
    return np.r_[z["body_pos_w"][t, 0], z["body_quat_w"][t, 0], z["joint_pos"][t]]


def check(path: Path, m: mujoco.MjModel) -> dict:
    z = np.load(path)
    d = mujoco.MjData(m)
    T = z["joint_pos"].shape[0]
    side = str(z["contact_hand"])
    src = json.loads(str(z["source"]))
    hsite = m.site(f"{side}_hand_centre").id
    door_q = z["door_angle"].astype(float)
    R = rt.rot_z(door_q)
    tgt = np.einsum("tij,j->ti", R, z["grasp_point_door"].astype(float))
    site = np.einsum("tij,j->ti", R, z["handle_grasp_door"].astype(float))
    hinge_adr = m.jnt_qposadr[m.joint("fr_" + DOOR_JOINT).id]
    hc0, hc1 = (int(x) for x in z["ref_contact_window"])
    door_geoms = [m.geom(n).id for n in rt.DOOR_GEOMS]
    handle_geoms = {m.geom(n).id for n in rt.HANDLE_GEOMS}
    static_geoms = [m.geom(n).id for n in rt.STATIC_GEOMS]
    hand_geom = m.geom(f"{side}_hand_collision").id
    robot_geoms = [m.geom(n).id for n in rt.robot_geom_names(m)]
    hand = np.zeros((T, 3))
    pen_door = np.zeros(T)
    pen_static = np.zeros(T)
    pen_hand_handle = np.zeros(T)
    axis_tilt = np.zeros(T)
    worst = (0.0, -1, "", "")
    ft = np.zeros(6)
    for t in range(T):
        d.qpos[:36] = qpos_from(z, t)
        d.qpos[hinge_adr] = door_q[t]
        mujoco.mj_kinematics(m, d)
        hand[t] = d.site_xpos[hsite]
        inc = hc0 <= t <= hc1
        for g in robot_geoms:
            for h in door_geoms:
                p = -mujoco.mj_geomDistance(m, d, g, h, 0.05, ft)
                if g == hand_geom and h in handle_geoms:
                    pen_hand_handle[t] = max(pen_hand_handle[t], p)
                    if inc:
                        continue
                if p > pen_door[t]:
                    pen_door[t] = p
                    if p > worst[0]:
                        worst = (p, t, m.geom(g).name, m.geom(h).name)
            for h in static_geoms:
                pen_static[t] = max(pen_static[t], -mujoco.mj_geomDistance(m, d, g, h, 0.05, ft))
        ax = d.geom_xmat[hand_geom].reshape(3, 3)[:, 2]
        axis_tilt[t] = np.degrees(np.arcsin(min(abs(ax @ R[t][:, 0]), 1.0)))
    qa = np.c_[z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]].astype(float)
    pen_sub, worst_sub = 0.0, (0.0, -1, "", "")
    for t in range(T - 1):
        inc = hc0 <= t and t + 1 <= hc1
        for k in range(1, SUBFRAMES + 1):
            al = k / (SUBFRAMES + 1)
            qi = (1 - al) * qa[t] + al * qa[t + 1]
            qi[3:7] /= np.linalg.norm(qi[3:7])
            d.qpos[:36] = qi
            d.qpos[hinge_adr] = (1 - al) * door_q[t] + al * door_q[t + 1]
            mujoco.mj_kinematics(m, d)
            for g in robot_geoms:
                for h in door_geoms:
                    if inc and g == hand_geom and h in handle_geoms:
                        continue
                    p = -mujoco.mj_geomDistance(m, d, g, h, 0.05, ft)
                    if p > worst_sub[0]:
                        worst_sub = (p, t, m.geom(g).name, m.geom(h).name)
    pen_sub = max(worst_sub[0], 0.0)
    jstep = np.abs(np.diff(z["joint_pos"].astype(float), axis=0))
    jmax = int(np.argmax(jstep.max(0)))
    step_t = int(np.argmax(jstep[:, jmax]))
    pen_door, pen_static, pen_hand_handle = (np.maximum(x, 0.0) for x in (pen_door, pen_static, pen_hand_handle))
    err = np.linalg.norm(hand - tgt, axis=1)
    err_site = np.linalg.norm(hand - site, axis=1)
    cw = [int(x) for x in z["contact_window"]]
    e_hc = err[hc0 : hc1 + 1]
    ds = int(z["door_start_index"][0])
    wt = worst[1]
    phase = "" if wt < 0 else ("approach" if wt < hc0 else ("contact" if wt <= hc1 else "after_release"))

    jr = m.jnt_range[1:30]
    q = z["joint_pos"].astype(float)
    viol = np.maximum(np.maximum(jr[:, 0] - q, q - jr[:, 1]), 0).max()
    mid, half = jr.mean(1), (jr[:, 1] - jr[:, 0]) / 2
    soft = np.abs(q - mid) > SOFT_LIMIT_FACTOR * half

    bi = {b: i for i, b in enumerate(rt.DIPLO_BODIES)}
    skate, stance_z = 0.0, 0.0
    for s in rt.SIDES:
        p = z["body_pos_w"][:, bi[f"{s}_ankle_roll_link"]].astype(float)
        for a, b in runs(z[f"stance_{s}"]):
            skate = max(skate, float(np.linalg.norm(p[a : b + 1, :2] - p[a, :2], axis=1).max()))
            stance_z = max(stance_z, float(np.abs(p[a : b + 1, 2] - rt.ANKLE_Z).max()))
    drag = 0.0
    for s in rt.SIDES:
        p = z["body_pos_w"][:, bi[f"{s}_ankle_roll_link"]].astype(float)
        step = np.r_[0.0, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)]
        v = step * float(z["fps"][0])
        low = (p[:, 2] - rt.ANKLE_Z) < DRAG_H_M
        drag = max(drag, float(step[low & (v > DRAG_V_MS)].sum()))
    rel = int(z["release_index"][0])
    dq = np.gradient(door_q, 1.0 / float(z["fps"][0]))
    coast_over = float(np.rad2deg(door_q[rel:].max() - rt.coast_stop(float(door_q[rel]), float(dq[rel]), float(np.deg2rad(110.0)))))
    both_air = int((~z["stance_left"] & ~z["stance_right"]).sum())
    pz = z["body_pos_w"][:, 0, 2]
    nan = any(np.isnan(z[k]).any() for k in z.files if z[k].dtype.kind == "f")

    r = dict(
        clip=path.stem, participant=src["participant"], hand=side, T=T,
        ref_contact_frames=hc1 - hc0 + 1,
        hand_err_med_cm=round(float(np.median(e_hc)) * 100, 3),
        hand_err_max_cm=round(float(e_hc.max()) * 100, 3),
        hand_frac_le3cm=round(float((e_hc <= HAND_GATE_M).mean()), 3),
        hand_err_door_start_cm=round(float(err[min(ds, T - 1)]) * 100, 3),
        hand_to_site_med_cm=round(float(np.median(err_site[hc0 : hc1 + 1])) * 100, 3),
        contact_window=f"{cw[0]}-{cw[1]}",
        limit_viol_rad=float(f"{viol:.2e}"),
        soft_limit_frames=int(soft.any(1).sum()),
        skate_cm=round(skate * 100, 3),
        drag_cm=round(drag * 100, 2),
        joint_step_max_rad=round(float(jstep.max()), 4),
        joint_step_worst=f"{rt.DIPLO_JOINTS[jmax]} @ {step_t}->{step_t + 1}",
        step_cap_bound_frames=int(z["step_cap_bound"].sum()) if "step_cap_bound" in z.files else -1,
        subframe_pen_max_cm=round(pen_sub * 100, 2),
        retreat_needed=bool(z["retreat_needed"]),
        frames_after_release=T - 1 - int(z["release_index"][0]),
        subframe_pen_worst=f"{worst_sub[2]} vs {worst_sub[3]} @ {worst_sub[1]}+" if worst_sub[1] >= 0 else "",
        coast_overshoot_deg=round(coast_over, 1),
        door_deg_at_onset=round(float(np.rad2deg(door_q[min(ds, T - 1)])), 2),
        door_closed_raw_deg=round(src["door_closed_deg"], 2),
        release_human_index=src["release_human_index"], release_coast_index=src["release_coast_index"],
        stance_z_dev_cm=round(stance_z * 100, 3),
        both_feet_swing_frames=both_air,
        pelvis_z_min=round(float(pz.min()), 3), pelvis_z_max=round(float(pz.max()), 3),
        door_deg_start=round(float(np.rad2deg(door_q[0])), 1),
        door_deg_max=round(float(np.rad2deg(door_q.max())), 1),
        door_raw_deg_max=round(float(np.rad2deg(z["door_angle_raw"].max())), 1),
        door_pen_max_cm=round(float(pen_door.max()) * 100, 2),
        door_pen_frames=int((pen_door > PEN_GATE_M).sum()),
        door_pen_worst=f"{worst[2]} vs {worst[3]} @ {wt} ({phase})" if wt >= 0 else "",
        static_pen_max_cm=round(float(pen_static.max()) * 100, 2),
        hand_handle_pen_contact_max_cm=round(float(pen_hand_handle[hc0 : hc1 + 1].max()) * 100, 2),
        hand_axis_tilt_contact_med_deg=round(float(np.median(axis_tilt[hc0 : hc1 + 1])), 1),
        release_index=int(z["release_index"][0]),
        door_deg_at_release=round(float(np.rad2deg(z["door_angle_at_release"][0])), 1),
        placement=" ".join(f"{x:.3f}" for x in z["placement_F"]),
        ik_qp_fallbacks=int(z["ik_qp_fallbacks"][0]),
        height_scale=round(float(z["height_scale"][0]), 3),
        hinge_model_err_cm=round(src["hinge_model_err_m"] * 100, 2),
        clipped=bool(src["clipped_pre"] or src["clipped_post"]),
        nan=nan,
    )
    r["pass_hand"] = r["hand_err_med_cm"] <= HAND_GATE_M * 100
    r["pass_limits"] = viol <= LIMIT_GATE_RAD
    r["pass_skate"] = r["skate_cm"] <= SKATE_GATE_M * 100
    r["pass_pen"] = r["door_pen_max_cm"] <= PEN_GATE_M * 100
    r["pass_drag"] = r["drag_cm"] <= DRAG_GATE_M * 100
    r["pass_step"] = r["joint_step_max_rad"] <= STEP_GATE_RAD + 1e-4
    r["pass_subpen"] = r["subframe_pen_max_cm"] <= PEN_GATE_M * 100
    r["pass_all"] = (r["pass_hand"] and r["pass_limits"] and r["pass_skate"] and r["pass_pen"]
                     and r["pass_drag"] and r["pass_step"] and r["pass_subpen"] and not nan)
    return r


def render(path: Path, m: mujoco.MjModel, out: Path, w=640, h=480):
    import imageio.v2 as imageio
    z = np.load(path)
    d = mujoco.MjData(m)
    hinge_adr = m.jnt_qposadr[m.joint("fr_" + DOOR_JOINT).id]
    door_q = z["door_angle"].astype(float)
    tgt = z["hook_target_w"].astype(float)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.35, -0.15, 0.6)
    cam.distance, cam.azimuth, cam.elevation = 2.4, 110.0, -15.0
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    with mujoco.Renderer(m, h, w) as r:
        frames = []
        for t in range(z["joint_pos"].shape[0]):
            d.qpos[:36] = qpos_from(z, t)
            d.qpos[hinge_adr] = door_q[t]
            d.mocap_pos[0] = tgt[t]
            mujoco.mj_kinematics(m, d)
            r.update_scene(d, cam, opt)
            frames.append(r.render())
    imageio.mimwrite(out, frames, fps=int(z["fps"][0]), macro_block_size=1)


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", type=int, default=1)
    ap.add_argument("--motions", default=str(rt.OUT_DIR))
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()
    m = scene_model()
    mdir = Path(args.motions)
    report = Path(args.report)
    files = sorted(mdir.glob("*.npz"))
    split = yaml.safe_load(rt.SPLIT.read_text())
    ev = set(split["eval"])
    rows = []
    for f in files:
        r = check(f, m)
        r["split"] = "eval" if r["clip"] in ev else "train"
        rows.append(r)
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    if mdir.resolve() == rt.OUT_DIR.resolve():
        by = {r["clip"]: r for r in rows}
        tr = split.get("train_all", split["train"])
        excl = {}
        for c in tr:
            why = [f"{g} gate ({by[c][k]} cm)" for g, k in (("skate", "skate_cm"), ("drag", "drag_cm"))
                   if not by[c][f"pass_{g}"]]
            if c in MANUAL_EXCLUDE:
                why.append(MANUAL_EXCLUDE[c])
            if why:
                excl[c] = "; ".join(why)
        split["train_all"] = tr
        split["train"] = [c for c in tr if c not in excl]
        split["excluded"] = excl
        split["excluded_rule"] = ("train clips failing the skate or drag gate, or listed in "
                                  "MANUAL_EXCLUDE (check_retarget.py)")
        split["eval_notes"] = {c: EVAL_NOTES[c] for c in split["eval"] if c in EVAL_NOTES}
        split["eval_gate_status"] = {c: {g: bool(by[c][f"pass_{g}"]) for g in ("hand", "limits", "skate", "drag", "pen", "step", "subpen", "all")}
                                     for c in split["eval"]}
        rt.SPLIT.write_text(yaml.safe_dump(split, sort_keys=False))
        print(f"[check] split.yaml: train {len(split['train'])} (excluded {len(excl)}), eval {len(split['eval'])}")

    def col(k):
        return np.array([r[k] for r in rows], float)

    n = len(rows)
    print(f"[check] {n} clips from {mdir} -> {report}")
    print(f"  hand gate (median hook err over ref contact window <= 3 cm): {sum(r['pass_hand'] for r in rows)}/{n}")
    print(f"  limit gate (max violation <= 1e-3 rad): {sum(r['pass_limits'] for r in rows)}/{n}")
    print(f"  skate gate (stance foot xy drift <= 2 cm): {sum(r['pass_skate'] for r in rows)}/{n}")
    print(f"  door-overlap gate (max robot-door/handle penetration <= 1 cm): {sum(r['pass_pen'] for r in rows)}/{n}")
    print(f"  drag gate (low fast foot travel <= 5 cm): {sum(r['pass_drag'] for r in rows)}/{n}")
    print(f"  joint step gate (<= {STEP_GATE_RAD} rad/frame): {sum(r['pass_step'] for r in rows)}/{n}")
    print(f"  inter-frame overlap gate ({SUBFRAMES} sub-frames, <= 1 cm): {sum(r['pass_subpen'] for r in rows)}/{n}")
    print(f"  retreat_needed (active hand in handle gap at clip end): {sum(r['retreat_needed'] for r in rows)}/{n}")
    print(f"  per-frame AND inter-frame overlap: {sum(r['pass_pen'] and r['pass_subpen'] for r in rows)}/{n}")
    print(f"  NaN clips: {sum(r['nan'] for r in rows)}")
    print(f"  all gates: {sum(r['pass_all'] for r in rows)}/{n}")
    for sp_ in ("train", "eval"):
        rs = [r for r in rows if r["split"] == sp_]
        print(f"  {sp_} ({len(rs)}): " + ", ".join(f"{g} {sum(r[f'pass_{g}'] for r in rs)}" for g in
                                                    ("hand", "limits", "skate", "drag", "pen", "step", "subpen", "all")))
    for k in ("hand_err_med_cm", "hand_err_max_cm", "hand_frac_le3cm", "limit_viol_rad", "skate_cm",
              "door_pen_max_cm", "door_pen_frames", "static_pen_max_cm", "hand_handle_pen_contact_max_cm",
              "hand_axis_tilt_contact_med_deg", "soft_limit_frames", "door_deg_at_release", "door_deg_max",
              "door_raw_deg_max", "ref_contact_frames", "stance_z_dev_cm", "pelvis_z_min", "pelvis_z_max",
              "hand_to_site_med_cm", "both_feet_swing_frames", "ik_qp_fallbacks", "height_scale",
              "hinge_model_err_cm", "door_deg_start", "drag_cm", "coast_overshoot_deg",
              "door_deg_at_onset", "door_closed_raw_deg", "joint_step_max_rad", "step_cap_bound_frames",
              "subframe_pen_max_cm", "frames_after_release", "T"):
        c = col(k)
        print(f"  {k}: min {c.min():.4g}  median {np.median(c):.4g}  max {c.max():.4g}")
    fails = [r["clip"] for r in rows if not r["pass_all"]]
    print(f"  failing clips: {fails if fails else 'none'}")
    print(f"  coast overshoot after release > 5 deg: {sum(r['coast_overshoot_deg'] > 5 for r in rows)}/{n}, "
          f"> 15 deg: {sum(r['coast_overshoot_deg'] > 15 for r in rows)}/{n}")
    print(f"  release later than human finger contact end: "
          f"{sum(r['release_coast_index'] > r['release_human_index'] for r in rows)}/{n}")
    for r in rows:
        if not r["pass_drag"] or not r["pass_skate"]:
            print(f"    feet {r['clip']}: drag {r['drag_cm']} cm, skate {r['skate_cm']} cm")
    print(f"  release before 60 deg: {sum(r['door_deg_at_release'] < 60 for r in rows)}/{n}")
    print(f"  door-overlap failures by phase: "
          f"{ {ph: sum(1 for r in rows if not r['pass_pen'] and r['door_pen_worst'].endswith(f'({ph})')) for ph in ('approach', 'contact', 'after_release')} }")
    for r in rows:
        if not r["pass_pen"]:
            print(f"    {r['clip']} {r['hand']}: {r['door_pen_max_cm']} cm, {r['door_pen_worst']}")
    for r in rows:
        if not r["pass_subpen"]:
            print(f"    inter-frame {r['clip']} {r['hand']}: {r['subframe_pen_max_cm']} cm, {r['subframe_pen_worst']}")
    print(f"  step cap bound frames per clip: median {np.median(col('step_cap_bound_frames')):.0f}, "
          f"max {col('step_cap_bound_frames').max():.0f}, total {col('step_cap_bound_frames').sum():.0f} "
          f"of {sum(r['T'] for r in rows)}")
    if args.render:
        RENDER_DIR.mkdir(parents=True, exist_ok=True)
        names = {r["clip"] for r in rows}
        worst = max(rows, key=lambda r: max(r["door_pen_max_cm"], r["subframe_pen_max_cm"]))["clip"]
        pick = [c for c in RENDER_CLIPS if c in names] + ([worst] if worst not in RENDER_CLIPS else [])
        for c in pick:
            out = RENDER_DIR / f"{c}.mp4"
            render(mdir / f"{c}.npz", m, out)
            print(f"  rendered {out}")
        print(f"  render selection: {RENDER_CLIPS} (M0b v1 picks: first right-hand clip, first left-hand clip, "
              f"largest max hand error) + largest door overlap ({worst})")


if __name__ == "__main__":
    main()
