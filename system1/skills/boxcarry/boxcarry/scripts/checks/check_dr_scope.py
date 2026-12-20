"""Regression test for DR scope on Boxcarry-G1-Teacher (startup DR, N envs).

Asserts for every actuator that the sampled kp and kd multipliers lie in its
own joint's intended range and cover it, that the group ranges differ, and that
PLUTO's reused joint-field terms (armature, frictionloss, damping) hit exactly
their joints with their ranges and leave every other dof at its default. Also
checks the box mass/friction ranges and the actuator-delay unit.

    python -m boxcarry.scripts.checks.check_dr_scope [--num-envs 1024]
"""

from __future__ import annotations

import argparse
import inspect
import re

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pluto.mimic import randomisation as pluto_mimic_dr
from pluto.mimic.env_cfgs import _delay_every_actuator
from pluto.mjlab_g1 import randomisation as pluto_leg_dr
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks.dr import ctrl_joint_names, resolve_ranges
from boxcarry.tasks.env_cfg import gain_ranges, task_yaml
from boxcarry.tasks.robot import get_boxcarry_robot_cfg

TASK = "Boxcarry-G1-Teacher"
TOL = 1e-5
COVER = 0.05  # Samples must reach within this fraction of each range end.
DOF_FIELDS = ("dof_armature", "dof_frictionloss", "dof_damping")


def _default(fn, name: str) -> tuple:
    return tuple(inspect.signature(fn).parameters[name].default)


def _match(names: list[str], patterns) -> list[bool]:
    return [any(re.fullmatch(p, n) for p in patterns) for n in names]


def _in_and_covers(x: torch.Tensor, lo: float, hi: float) -> bool:
    width = hi - lo
    inside = x.min() >= lo - TOL and x.max() <= hi + TOL
    covers = x.min() <= lo + COVER * width and x.max() >= hi - COVER * width
    return bool(inside and covers)


def check_gains(env: ManagerBasedRlEnv) -> None:
    """Per-actuator kp/kd multipliers lie in and cover their joint's range."""
    ctrl, names = ctrl_joint_names(env, "robot")
    lohi = resolve_ranges(names, gain_ranges())
    gain0 = env.sim.get_default_field("actuator_gainprm")[ctrl, 0]
    bias0 = env.sim.get_default_field("actuator_biasprm")
    model = env.sim.model
    kp = (model.actuator_gainprm[:, ctrl, 0] / gain0).cpu()
    kp_bias = (model.actuator_biasprm[:, ctrl, 1] / bias0[ctrl, 1]).cpu()
    kd = (model.actuator_biasprm[:, ctrl, 2] / bias0[ctrl, 2]).cpu()
    assert torch.allclose(kp, kp_bias, atol=1e-5), (
        "gainprm and biasprm[1] scaled differently")
    print(f"{'joint':28s} {'intended':>15s} {'kp min..max':>17s} "
          f"{'kd min..max':>17s}")
    bad = 0
    for i, name in enumerate(names):
        lo, hi = lohi[i].tolist()
        good = (_in_and_covers(kp[:, i], lo, hi)
                and _in_and_covers(kd[:, i], lo, hi))
        bad += not good
        print(f"{name:28s} {lo:7.4f}..{hi:6.4f} "
              f"{kp[:, i].min():8.4f}..{kp[:, i].max():7.4f} "
              f"{kd[:, i].min():8.4f}..{kd[:, i].max():7.4f} "
              f"{'ok' if good else 'FAIL'}")
    widths = {round(float(w), 4) for w in (lohi[:, 1] - lohi[:, 0])}
    assert len(widths) >= 3, f"group ranges do not differ: {widths}"
    print("actuators outside or not covering intended kp/kd range: "
          f"{bad}/{len(names)}")
    assert bad == 0


def check_dof_fields(env: ManagerBasedRlEnv) -> None:
    """PLUTO's dof-field terms hit exactly their joints; others stay default."""
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    vadr = robot.indexing.joint_v_adr.cpu()
    leg = _match(names, pluto_leg_dr.LEG_JOINTS)
    hip = _match(names, pluto_leg_dr.HIP_JOINTS)
    knee_ankle = _match(names, pluto_leg_dr.KNEE_ANKLE_JOINTS)
    arm = _match(names, pluto_mimic_dr.ARM_JOINTS)
    shoulder_roll = _match(names, pluto_mimic_dr.SHOULDER_ROLL)
    waist = _match(names, pluto_mimic_dr.WAIST_JOINTS)
    assert all(sum(x) == 1 for x in zip(leg, arm, shoulder_roll, waist)), (
        "joint groups not a partition")
    legs_fn = pluto_leg_dr.add_identified_randomisation
    arms_fn = pluto_mimic_dr.add_arm_randomisation
    arm_or_sr = [a or s for a, s in zip(arm, shoulder_roll)]
    # (field, group mask, op, range)
    spec = [
        ("dof_armature", leg, "scale", _default(legs_fn, "armature_rel")),
        ("dof_armature", arm_or_sr, "scale",
         _default(arms_fn, "arm_armature_rel")),
        ("dof_armature", waist, "scale",
         _default(arms_fn, "waist_armature_rel")),
        ("dof_frictionloss", leg, "abs",
         _default(legs_fn, "frictionloss_abs")),
        ("dof_frictionloss", arm, "abs", _default(arms_fn, "arm_friction_abs")),
        ("dof_frictionloss", shoulder_roll, "abs",
         _default(arms_fn, "shoulder_roll_friction_abs")),
        ("dof_frictionloss", waist, "abs",
         _default(arms_fn, "waist_friction_abs")),
        ("dof_damping", hip, "scale", _default(legs_fn, "damping_hips_rel")),
        ("dof_damping", knee_ankle, "abs",
         _default(legs_fn, "damping_other_abs")),
    ]
    covered = {k: torch.zeros(len(names), dtype=torch.bool) for k in DOF_FIELDS}
    for field, mask, op, (lo, hi) in spec:
        cur = getattr(env.sim.model, field)[:, vadr].cpu()
        default = env.sim.get_default_field(field)[vadr].cpu()
        for j, name in enumerate(names):
            if not mask[j]:
                continue
            x = cur[:, j] / default[j] if op == "scale" else cur[:, j]
            assert x.min() >= lo - TOL and x.max() <= hi + TOL, (
                field, name, x.min(), x.max(), lo, hi)
            assert (x.min() <= lo + COVER * (hi - lo)
                    and x.max() >= hi - COVER * (hi - lo)), (field, name)
            covered[field][j] = True
        print(f"[ok] {field:16s} {op:5s} {lo}..{hi} on {sum(mask)} joints")
    for field, cov in covered.items():
        cur = getattr(env.sim.model, field)[:, vadr].cpu()
        default = env.sim.get_default_field(field)[vadr].cpu()
        for j in torch.nonzero(~cov).flatten().tolist():
            assert torch.allclose(
                cur[:, j], default[j].expand_as(cur[:, j])), (field, names[j])
        print(f"[ok] {field:16s} untouched on {int((~cov).sum())} joints "
              "(== default)")


def check_box(env: ManagerBasedRlEnv) -> None:
    """Box mass (if sampled at startup) and friction within their ranges."""
    y = task_yaml()["box"]
    box = env.scene["box"]
    body = box.indexing.body_ids[0]
    if env.event_manager.get_term_cfg("box_mass").mode == "reset":
        print("[skip] box mass: sampled per reset by the mass curriculum "
              "(check_mass_curriculum.py)")
    else:
        m = env.sim.model.body_mass[:, body].cpu()
        lo, hi = y["mass_range_kg"]
        assert m.min() >= lo - 1e-4 and m.max() <= hi + 1e-4, (m.min(), m.max())
        print(f"[ok] box mass {m.min():.3f}..{m.max():.3f} kg "
              f"(intended {lo}..{hi})")
    geom = box.indexing.geom_ids[0]
    friction = env.sim.model.geom_friction[:, geom, 0].cpu()
    lo, hi = y["friction_range"]
    assert friction.min() >= lo - TOL and friction.max() <= hi + TOL
    print(f"[ok] box friction {friction.min():.3f}..{friction.max():.3f} "
          f"(intended {lo}..{hi})")


def check_delay_unit() -> None:
    """Infers from a fixed lag of 4 whether the lag counts physics steps."""
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 2
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode != "interval"}
    cfg.terminations = {}  # A reset re-initialises the delay buffer.
    del cfg.rewards["fall"]  # Reads termination terms.
    cfg.episode_length_s = 1e6
    cfg.scene.entities["robot"] = _delay_every_actuator(
        get_boxcarry_robot_cfg(), 4, 4)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    ctrl, _ = ctrl_joint_names(env, "robot")
    a0 = torch.zeros(2, 29, device=env.device)
    for _ in range(6):
        env.step(a0)
    a1 = torch.full_like(a0, 0.2)
    c0 = env.sim.data.ctrl[:, ctrl].clone()
    history = []
    for _ in range(8):
        env.step(a1)
        history.append(env.sim.data.ctrl[:, ctrl].clone())
    steady = history[-1]
    first = None
    for k, c in enumerate(history, start=1):
        err = (c - steady).abs().max().item()
        frac = ((c - c0).abs().sum() / (steady - c0).abs().sum()).item()
        print(f"[delay] policy step {k} after step change: "
              f"max |ctrl - steady| = {err:.2e}, "
              f"fraction of change arrived {frac:.3f}")
        if first is None and err < 1e-6:
            first = k
    dec = cfg.decimation
    print(f"[delay] lag=4, decimation={dec}: ctrl reaches new target after "
          f"policy step {first}")
    unit = {2: "physics", 5: "policy"}.get(first, "unknown")
    assert unit != "unknown", first
    step_ms = 1000 * cfg.sim.mujoco.timestep
    ms = 4 * (step_ms if unit == "physics" else step_ms * dec)
    print(f"[delay] lag unit = {unit} steps -> configured 0..4 lag = "
          f"0..{ms:.0f} ms")
    env.close()


def main() -> None:
    """Entry point; see the module docstring."""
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
