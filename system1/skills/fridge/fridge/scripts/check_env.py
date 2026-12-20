"""Env checks: dims, wiring, seal sign, _pg masking, mid-task starts, rollouts.

    PYTHONPATH=.:<dir containing pluto> python -m fridge.scripts.check_env \
        [--num-envs 64] [--steps 300]

Prints PASS/FAIL and the measured value per check.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.assets.fridge import DOOR_JOINT, FridgeParams
from fridge.assets.seal import Q0, Q1, TAU_MAX, seal_torque
from fridge.tasks import TEACHER_EVAL_TASK, TEACHER_TASK
from fridge.tasks import mdp
from fridge.tasks.cfg.common import task_yaml
from fridge.tasks.links import check_links

DEV = "cuda:0"
NUM_ACTIONS = 29
DOOR_INERTIA = 0.4308  # kg*m^2 about the hinge, as fridge.data.retarget.
RESULTS: list[tuple[str, bool]] = []
ROLLOUT_KEYS = ("precontact_start", "success", "success_pg", "end_door",
                "end_upright", "end_retreat", "touched", "hooked",
                "seal_broken", "door_max_open", "door_max_deg", "ends_pg",
                "ends_mid")


def report(name: str, ok: bool, info: str = "") -> None:
    """Records and prints one check result."""
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


def make(task: str, num_envs: int,
         midtask: float | None = None) -> ManagerBasedRlEnv:
    """Builds a task env, optionally overriding midtask_start_prob."""
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = num_envs
    if midtask is not None:
        cfg.commands["motion"].midtask_start_prob = midtask
    return ManagerBasedRlEnv(cfg=cfg, device=DEV)


def ref_action(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Action whose joint target is the reference joint position."""
    term = env.action_manager.get_term("joint_pos")
    return (mdp.cmd(env).joint_pos - term._offset) / term._scale


def obs_layout(env: ManagerBasedRlEnv) -> None:
    """Prints the actor and critic term layout."""
    manager = env.observation_manager
    for group in ("actor", "critic"):
        names = manager.active_terms[group]
        dims = manager.group_obs_term_dim[group]
        total = sum(int(np.prod(d)) for d in dims)
        terms = " + ".join(f"{k}({int(np.prod(d))})"
                           for k, d in zip(names, dims))
        print(f"obs {group}: {total} = {terms}")


def check_wiring(env: ManagerBasedRlEnv) -> None:
    """Door joint, link groups, contact sensors."""
    model = env.sim.mj_model
    joint = f"fridge/{DOOR_JOINT}"
    joints = [model.joint(i).name for i in range(model.njnt)]
    report("door joint", joint in joints, joint)
    robot_bodies = {f"robot/{b}" for b in env.scene["robot"].body_names}
    check_links(model, robot_bodies, prefix="robot/")
    report("link groups == robot collision bodies", True)
    for name in (mdp.HAND_BAR_SENSOR, mdp.DOOR_SENSOR):
        sensor = env.scene[name]
        report(f"sensor {name}", len(sensor.primary_names) > 0,
               f"primaries={len(sensor.primary_names)}")
    print("actions:", env.action_manager.active_terms,
          env.action_manager.action_term_dim)


def coast(q0: float, qd0: float, duration: float = 2.0,
          dt: float = 0.001) -> float:
    """Free door angle after duration from (q0, qd0).

    I qdd = -b qd - f sign(qd) + seal(q), stopped at 110 deg (retarget model).
    """
    params = FridgeParams()
    damping, friction = params.hinge_damping, params.hinge_frictionloss
    q, qd = q0, qd0
    for _ in range(int(duration / dt)):
        tau = -damping * qd + seal_torque(q)
        if abs(qd) < 1e-4 and abs(tau) <= friction:
            qd = 0.0
        else:
            tau -= friction * math.copysign(1.0, qd if qd != 0 else tau)
            qd += tau / DOOR_INERTIA * dt
        q += qd * dt
        if q > math.radians(110):
            q, qd = math.radians(110), 0.0
    return q


def check_reference_end_angles(env: ManagerBasedRlEnv) -> None:
    """Prints the modelled door angle after a free coast from each clip end."""
    command = mdp.cmd(env)
    ends = []
    for i in range(command.num_clips):
        last = int(command.clip_off[i] + command.clip_len[i] - 1)
        q_end = coast(float(command.m_door[last]),
                      float(command.m_door_vel[last]))
        ends.append(math.degrees(q_end))
    ends = np.array(ends)
    bad = [(n, round(e, 1)) for n, e in zip(command.clip_names, ends)
           if e < 60.0]
    print(f"reference door after 2 s free coast from the clip end (model): "
          f"min {ends.min():.1f} median {np.median(ends):.1f} deg; "
          f"< 60 deg in {len(bad)}/{len(ends)}: {bad}")


def check_seal(env: ManagerBasedRlEnv) -> None:
    """Seal torque sign and value per env, and the tau_scale DR range."""
    command = mdp.cmd(env)
    seal = env.action_manager.get_term("seal")
    lo, hi = (float(x) for x in task_yaml()["dr"]["seal_tau_scale"])
    env.reset()
    env.step(torch.zeros(env.num_envs, NUM_ACTIONS, device=DEV))
    seal.apply_actions()  # What the next physics step receives.
    q = command.door_q
    applied = env.sim.data.qfrc_applied[:, seal.dof]
    expected = seal_torque(q, TAU_MAX * seal.tau_scale)
    closed = q < Q0
    ok = (bool(torch.all(applied[closed] < 0))
          and bool(torch.allclose(applied, expected, atol=1e-4)))
    ok &= (bool(torch.all(seal.tau_scale >= lo - 1e-6))
           and bool(torch.all(seal.tau_scale <= hi + 1e-6)))
    report("seal torque sign/value (closing < 0 below q0, = seal_torque(q) "
           "per env)", ok,
           f"closed envs {int(closed.sum())}, qfrc range "
           f"[{applied.min():.2f}, {applied.max():.2f}] N*m, tau_scale "
           f"[{seal.tau_scale.min():.3f}, {seal.tau_scale.max():.3f}] "
           f"(DR [{lo}, {hi}])")
    print(f"seal: q0={math.degrees(Q0):.1f} deg q1={math.degrees(Q1):.1f} deg "
          f"tau_max={TAU_MAX} N*m")


def _rollout_action(env: ManagerBasedRlEnv, policy: str) -> torch.Tensor:
    if policy == "zero":
        return torch.zeros(env.num_envs, NUM_ACTIONS, device=DEV)
    if policy == "random":
        return torch.randn(env.num_envs, NUM_ACTIONS, device=DEV)
    return ref_action(env)


def check_pg_and_starts(env: ManagerBasedRlEnv, steps: int,
                        policy: str) -> dict:
    """Rolls out a fixed policy; checks _pg masking and NaNs.

    Args:
        env: Teacher task env.
        steps: Env steps.
        policy: zero | random | reference.

    Returns:
        Episode-end mean of every reduce="last" metric, plus the number of
        pre-contact (ends_pg) and mid-task (ends_mid) episode ends.
    """
    command = mdp.cmd(env)
    metrics = env.metrics_manager
    names = metrics.active_terms
    pg_idx = [i for i, n in enumerate(names) if n.endswith("_pg")]
    violations = 0
    ends = {"pg": 0, "mid": 0}
    acc = {n: [0.0, 0.0] for n in names
           if metrics._term_cfgs[names.index(n)].reduce == "last"}
    env.reset()
    nan = False
    for _ in range(steps):
        action = _rollout_action(env, policy)
        mid_before = command.midtask.clone()
        obs, reward, terminated, truncated, _ = env.step(action)
        nan |= bool(torch.isnan(obs["actor"]).any()
                    or torch.isnan(obs["critic"]).any()
                    or torch.isnan(reward).any())
        done = terminated | truncated
        values = metrics._step_values
        violations += int((values[mid_before][:, pg_idx] != 0).sum())
        ends["pg"] += int((done & ~mid_before).sum())
        ends["mid"] += int((done & mid_before).sum())
        for name in acc:
            i = names.index(name)
            acc[name][0] += float(values[done, i].sum())
            acc[name][1] += float(done.sum())
    report(f"_pg metrics are 0 in every mid-task-start env step ({policy})",
           violations == 0,
           f"violations={violations}, episode ends: pre-contact {ends['pg']}, "
           f"mid-task {ends['mid']}")
    report(f"no NaN in obs/reward ({policy})", not nan)
    means = {n: v[0] / max(v[1], 1) for n, v in acc.items()}
    return means | {"ends_pg": ends["pg"], "ends_mid": ends["mid"]}


def check_midtask(env: ManagerBasedRlEnv) -> None:
    """Mid-task starts: door at the reference angle, hand at the handle."""
    command = mdp.cmd(env)
    env.reset()
    # Reset state before any step (reset() already ran forward()).
    hand = command.active_hand_w
    # The command already advanced one frame.
    frame = command.clip_off[command.clip] + command.time_steps - 1
    ref_q = command.m_door[frame]
    dq = torch.rad2deg((command.door_q - ref_q).abs())
    dist_cm = torch.norm(hand - command.hook_point_w, dim=-1) * 100
    in_gap = command.active_hand_in_gap.float().mean()
    beyond = ref_q > Q1
    seal_ok = bool(torch.all((command.door_q > Q1) == beyond))
    report("mid-task starts: door at the reference angle",
           float(dq.max()) < 1e-3,
           f"max |q - q_ref(t0)| {float(dq.max()):.2e} deg; door > q1 in "
           f"{int(beyond.sum())}/{env.num_envs}")
    report("mid-task starts: seal state consistent with reference "
           "(q > q1 iff q_ref > q1)", seal_ok)
    print(f"mid-task starts: active hand centre -> hook point (cm): median "
          f"{dist_cm.median():.2f}, p90 {dist_cm.quantile(0.9):.2f}, max "
          f"{dist_cm.max():.2f}; hand in gap box {in_gap:.3f}; "
          f"all midtask {bool(command.midtask.all())}")
    env.step(ref_action(env))
    force = torch.norm(mdp.active_hand_bar_force(env), dim=-1)
    print(f"mid-task starts after 1 reference-action step: active hand-bar "
          f"contact > 1 N in {float((force > 1).float().mean()):.3f}, force "
          f"median {force.median():.1f} N p90 {force.quantile(0.9):.1f} N "
          f"max {force.max():.1f} N")
    report("mid-task starts: hand at the handle (median hand-hook < 3 cm)",
           float(dist_cm.median()) < 3.0)


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    env = make(TEACHER_TASK, args.num_envs)
    obs_layout(env)
    check_wiring(env)
    check_reference_end_angles(env)
    check_seal(env)
    for policy in ("zero", "random", "reference"):
        res = check_pg_and_starts(env, args.steps, policy)
        summary = ", ".join(
            f"{k}={res[k]:.3f}" if isinstance(res[k], float)
            else f"{k}={res[k]}" for k in ROLLOUT_KEYS)
        print(f"rollout {policy} ({args.steps} steps, ended episodes): "
              f"{summary}")
        taxonomy = {k: round(v, 3) for k, v in res.items()
                    if k.startswith("fail_")}
        print(f"  taxonomy (episode-end mean, pg): {taxonomy}")
    print("reward terms:", env.reward_manager.active_terms)
    env.close()

    env = make(TEACHER_TASK, args.num_envs, midtask=1.0)
    check_midtask(env)
    env.close()

    env = make(TEACHER_EVAL_TASK, min(64, args.num_envs))
    command = mdp.cmd(env)
    env.reset()
    report("Eval task: no events, no mid-task starts",
           len(env.cfg.events) == 0 and not bool(command.midtask.any()),
           f"clips={command.num_clips}")
    env.close()

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    print("CHECK ENV PASSED" if n_fail == 0 else "CHECK ENV FAILED")


if __name__ == "__main__":
    main()
