"""Regression test for DR scope on Boxcarry-G1-Teacher (startup DR, N envs).

Asserts for every actuator that sampled kp and kd multipliers lie in ITS joint's intended
range and cover it, that groups differ, and that PLUTO's reused joint-field terms
(armature, frictionloss, damping) hit exactly their joints with their ranges and leave every
other dof at its default. Also checks box mass/friction ranges and the delay unit.

    python -m boxcarry.scripts.checks.check_dr_scope [--num-envs 1024]
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import re

import torch

import boxcarry.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from pluto.mimic import randomisation as PM
from pluto.mjlab_g1 import randomisation as PL
from pluto.mimic.env_cfgs import _delay_every_actuator

from boxcarry.tasks.dr import ctrl_joint_names, resolve_ranges
from boxcarry.tasks.env_cfg import gain_ranges, task_yaml
from boxcarry.tasks.robot import get_boxcarry_robot_cfg

TASK = "Boxcarry-G1-Teacher"
TOL = 1e-5


def _default(fn, name):
    return tuple(inspect.signature(fn).parameters[name].default)


def _match(names, pats):
    return [any(re.fullmatch(p, n) for p in pats) for n in names]


def check_gains(env) -> None:
    ctrl, names = ctrl_joint_names(env, "robot")
    lohi = resolve_ranges(names, gain_ranges())
    g0 = env.sim.get_default_field("actuator_gainprm")[ctrl, 0]
    b1 = env.sim.get_default_field("actuator_biasprm")[ctrl, 1]
    b2 = env.sim.get_default_field("actuator_biasprm")[ctrl, 2]
    kp = (env.sim.model.actuator_gainprm[:, ctrl, 0] / g0).cpu()
    kp_b = (env.sim.model.actuator_biasprm[:, ctrl, 1] / b1).cpu()
    kd = (env.sim.model.actuator_biasprm[:, ctrl, 2] / b2).cpu()
    assert torch.allclose(kp, kp_b, atol=1e-5), "gainprm and biasprm[1] scaled differently"
    print(f"{'joint':28s} {'intended':>15s} {'kp min..max':>17s} {'kd min..max':>17s}")
    bad = 0
    for i, n in enumerate(names):
        lo, hi = lohi[i].tolist()
        w = hi - lo
        ok = True
        for x in (kp[:, i], kd[:, i]):
            ok &= x.min() >= lo - TOL and x.max() <= hi + TOL
            ok &= x.min() <= lo + 0.05 * w and x.max() >= hi - 0.05 * w  # covers the range
        bad += not ok
        print(f"{n:28s} {lo:7.4f}..{hi:6.4f} {kp[:, i].min():8.4f}..{kp[:, i].max():7.4f} "
              f"{kd[:, i].min():8.4f}..{kd[:, i].max():7.4f} {'ok' if ok else 'FAIL'}")
    widths = {round(float(w), 4) for w in (lohi[:, 1] - lohi[:, 0])}
    assert len(widths) >= 3, f"group ranges do not differ: {widths}"
    print(f"actuators outside or not covering intended kp/kd range: {bad}/{len(names)}")
    assert bad == 0


def check_dof_fields(env) -> None:
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    vadr = robot.indexing.joint_v_adr.cpu()
    leg = _match(names, PL.LEG_JOINTS)
    hip = _match(names, PL.HIP_JOINTS)
    ka = _match(names, PL.KNEE_ANKLE_JOINTS)
    arm = _match(names, PM.ARM_JOINTS)
    sr = _match(names, PM.SHOULDER_ROLL)
    waist = _match(names, PM.WAIST_JOINTS)
    assert all(sum(x) == 1 for x in zip(leg, arm, sr, waist)), "joint groups not a partition"
    f = PL.add_identified_randomisation
    g = PM.add_arm_randomisation
    # (field, group mask, op, range)
    spec = [
        ("dof_armature", leg, "scale", _default(f, "armature_rel")),
        ("dof_armature", [a or s for a, s in zip(arm, sr)], "scale", _default(g, "arm_armature_rel")),
        ("dof_armature", waist, "scale", _default(g, "waist_armature_rel")),
        ("dof_frictionloss", leg, "abs", _default(f, "frictionloss_abs")),
        ("dof_frictionloss", arm, "abs", _default(g, "arm_friction_abs")),
        ("dof_frictionloss", sr, "abs", _default(g, "shoulder_roll_friction_abs")),
        ("dof_frictionloss", waist, "abs", _default(g, "waist_friction_abs")),
        ("dof_damping", hip, "scale", _default(f, "damping_hips_rel")),
        ("dof_damping", ka, "abs", _default(f, "damping_other_abs")),
    ]
    covered = {k: torch.zeros(len(names), dtype=torch.bool) for k in ("dof_armature", "dof_frictionloss", "dof_damping")}
    for field, mask, op, (lo, hi) in spec:
        cur = getattr(env.sim.model, field)[:, vadr].cpu()
        d0 = env.sim.get_default_field(field)[vadr].cpu()
        for j, n in enumerate(names):
            if not mask[j]:
                continue
            x = cur[:, j] / d0[j] if op == "scale" else cur[:, j]
            assert x.min() >= lo - TOL and x.max() <= hi + TOL, (field, n, x.min(), x.max(), lo, hi)
            assert x.min() <= lo + 0.05 * (hi - lo) and x.max() >= hi - 0.05 * (hi - lo), (field, n)
            covered[field][j] = True
        print(f"[ok] {field:16s} {op:5s} {lo}..{hi} on {sum(mask)} joints")
    for field, cov in covered.items():
        cur = getattr(env.sim.model, field)[:, vadr].cpu()
        d0 = env.sim.get_default_field(field)[vadr].cpu()
        for j in torch.nonzero(~cov).flatten().tolist():
            assert torch.allclose(cur[:, j], d0[j].expand_as(cur[:, j])), (field, names[j])
        print(f"[ok] {field:16s} untouched on {int((~cov).sum())} joints (== default)")


def check_box(env) -> None:
    y = task_yaml()["box"]
    box = env.scene["box"]
    bid = box.indexing.body_ids[0]
    if env.event_manager.get_term_cfg("box_mass").mode == "reset":
        print("[skip] box mass: sampled per reset by the mass curriculum (check_mass_curriculum.py)")
    else:
        m = env.sim.model.body_mass[:, bid].cpu()
        lo, hi = y["mass_range_kg"]
        assert m.min() >= lo - 1e-4 and m.max() <= hi + 1e-4, (m.min(), m.max())
        print(f"[ok] box mass {m.min():.3f}..{m.max():.3f} kg (intended {lo}..{hi})")
    gid = box.indexing.geom_ids[0]
    fr = env.sim.model.geom_friction[:, gid, 0].cpu()
    lo, hi = y["friction_range"]
    assert fr.min() >= lo - TOL and fr.max() <= hi + TOL
    print(f"[ok] box friction {fr.min():.3f}..{fr.max():.3f} (intended {lo}..{hi})")


def check_delay_unit() -> None:
    """Fixed lag 4: decide whether the lag counts physics steps or policy steps."""
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 2
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode != "interval"}
    cfg.terminations = {}  # a reset re-initialises the delay buffer
    del cfg.rewards["fall"]  # reads termination terms
    cfg.episode_length_s = 1e6
    cfg.scene.entities["robot"] = _delay_every_actuator(get_boxcarry_robot_cfg(), 4, 4)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    term = env.action_manager.get_term("joint_pos")
    ctrl, cnames = ctrl_joint_names(env, "robot")
    perm = [list(env.scene["robot"].joint_names).index(n) for n in cnames]  # joint -> ctrl order
    a0 = torch.zeros(2, 29, device=env.device)
    for _ in range(6):
        env.step(a0)
    a1 = torch.full_like(a0, 0.2)
    c0 = env.sim.data.ctrl[:, ctrl].clone()
    hist = []
    for _ in range(8):
        env.step(a1)
        hist.append(env.sim.data.ctrl[:, ctrl].clone())
    steady = hist[-1]
    first = None
    for k, c in enumerate(hist, start=1):
        err = (c - steady).abs().max().item()
        frac = ((c - c0).abs().sum() / (steady - c0).abs().sum()).item()
        print(f"[delay] policy step {k} after step change: max |ctrl - steady| = {err:.2e}, "
              f"fraction of change arrived {frac:.3f}")
        if first is None and err < 1e-6:
            first = k
    dec = cfg.decimation
    print(f"[delay] lag=4, decimation={dec}: ctrl reaches new target after policy step {first}")
    unit = {2: "physics", 5: "policy"}.get(first, "unknown")
    assert unit != "unknown", first
    ms = 4 * (1000 * cfg.sim.mujoco.timestep if unit == "physics" else 1000 * cfg.sim.mujoco.timestep * dec)
    print(f"[delay] lag unit = {unit} steps -> configured 0..4 lag = 0..{ms:.0f} ms")
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=1024)
    args = ap.parse_args()
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    check_gains(env)
    check_dof_fields(env)
    check_box(env)
    env.close()
    check_delay_unit()
    print("DR SCOPE CHECK PASSED")


if __name__ == "__main__":
    main()
