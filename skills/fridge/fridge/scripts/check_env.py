"""M1 env checks: dims, wiring, seal sign, _pg masking, mid-task starts, rollouts.

  PYTHONPATH=.:<dir containing pluto> python -m fridge.scripts.check_env [--num-envs 64] [--steps 300]

Prints PASS/FAIL per check and the measured numbers quoted in docs/walkthrough.md (M1).
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import fridge.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from fridge.assets.fridge import DOOR_JOINT, FridgeParams
from fridge.assets.seal import Q0, Q1, TAU_MAX, seal_torque
from fridge.tasks import mdp as M
from fridge.tasks.links import check_links

DEV = "cuda:0"
RESULTS: list[tuple[str, bool]] = []


def report(name: str, ok: bool, info: str = "") -> None:
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


def make(task: str, n: int, midtask: float | None = None) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = n
    if midtask is not None:
        cfg.commands["motion"].midtask_start_prob = midtask
    return ManagerBasedRlEnv(cfg=cfg, device=DEV)


def ref_action(env: ManagerBasedRlEnv) -> torch.Tensor:
    t = env.action_manager.get_term("joint_pos")
    return (M.cmd(env).joint_pos - t._offset) / t._scale


def obs_layout(env: ManagerBasedRlEnv) -> None:
    om = env.observation_manager
    for g in ("actor", "critic"):
        names = om.active_terms[g]
        dims = om.group_obs_term_dim[g]
        total = sum(int(np.prod(d)) for d in dims)
        print(f"obs {g}: {total} = " + " + ".join(f"{k}({int(np.prod(d))})" for k, d in zip(names, dims)))


def check_wiring(env: ManagerBasedRlEnv) -> None:
    m = env.sim.mj_model
    jn = f"fridge/{DOOR_JOINT}"
    report("door joint", jn in [m.joint(i).name for i in range(m.njnt)], jn)
    check_links(m, {f"robot/{b}" for b in env.scene["robot"].body_names}, prefix="robot/")
    report("link groups == robot collision bodies", True)
    for s in (M.HAND_BAR_SENSOR, M.DOOR_SENSOR):
        sen = env.scene[s]
        report(f"sensor {s}", len(sen.primary_names) > 0, f"primaries={len(sen.primary_names)}")
    print("actions:", env.action_manager.active_terms, env.action_manager.action_term_dim)


def coast(q0: float, qd0: float, T: float = 2.0, dt: float = 0.001) -> float:
    """Free door from (q0, qd0): I qdd = -b qd - f sign(qd) + seal(q), stop at 110 deg (retarget model)."""
    p = FridgeParams()
    inertia, b, f = 0.4308, p.hinge_damping, p.hinge_frictionloss
    q, qd = q0, qd0
    for _ in range(int(T / dt)):
        tau = -b * qd + seal_torque(q)
        if abs(qd) < 1e-4 and abs(tau) <= f:
            qd = 0.0
        else:
            tau -= f * math.copysign(1.0, qd if qd != 0 else tau)
            qd += tau / inertia * dt
        q += qd * dt
        if q > math.radians(110):
            q, qd = math.radians(110), 0.0
    return q


def check_reference_end_angles(env: ManagerBasedRlEnv) -> None:
    c = M.cmd(env)
    ends = []
    for i in range(c.num_clips):
        g = int(c.clip_off[i] + c.clip_len[i] - 1)
        ends.append(math.degrees(coast(float(c.m_door[g]), float(c.m_door_vel[g]))))
    ends = np.array(ends)
    bad = [(n, round(e, 1)) for n, e in zip(c.clip_names, ends) if e < 60.0]
    print(f"reference door after 2 s free coast from the clip end (model): min {ends.min():.1f} "
          f"median {np.median(ends):.1f} deg; < 60 deg in {len(bad)}/{len(ends)}: {bad}")


def check_seal(env: ManagerBasedRlEnv) -> None:
    c = M.cmd(env)
    seal = env.action_manager.get_term("seal")
    env.reset()
    env.step(torch.zeros(env.num_envs, 29, device=DEV))
    seal.apply_actions()   # what the next physics step receives, from the current qpos
    q = c.door_q
    qf = env.sim.data.qfrc_applied[:, seal.dof]
    exp = seal_torque(q, TAU_MAX * seal.tau_scale)
    closed = q < Q0
    ok = bool(torch.all(qf[closed] < 0)) and bool(torch.allclose(qf, exp, atol=1e-4))
    ok &= bool(torch.all(seal.tau_scale >= 0.7 - 1e-6)) and bool(torch.all(seal.tau_scale <= 1.3 + 1e-6))
    report("seal torque sign/value (closing < 0 below q0, = seal_torque(q) per env)", ok,
           f"closed envs {int(closed.sum())}, qfrc range [{qf.min():.2f}, {qf.max():.2f}] N*m, "
           f"tau_scale [{seal.tau_scale.min():.3f}, {seal.tau_scale.max():.3f}]")
    print(f"seal: q0={math.degrees(Q0):.1f} deg q1={math.degrees(Q1):.1f} deg tau_max={TAU_MAX} N*m")


def check_pg_and_starts(env: ManagerBasedRlEnv, steps: int, policy: str) -> dict:
    c = M.cmd(env)
    mm = env.metrics_manager
    names = mm.active_terms
    pg_idx = [i for i, n in enumerate(names) if n.endswith("_pg")]
    viol = 0
    ends = {"pg": 0, "mid": 0}
    acc = {n: [0.0, 0.0] for n in names if mm._term_cfgs[names.index(n)].reduce == "last"}
    env.reset()
    nan = False
    for _ in range(steps):
        if policy == "zero":
            a = torch.zeros(env.num_envs, 29, device=DEV)
        elif policy == "random":
            a = torch.randn(env.num_envs, 29, device=DEV)
        else:
            a = ref_action(env)
        mid_before = c.midtask.clone()
        obs, r, te, to, ex = env.step(a)
        nan |= bool(torch.isnan(obs["actor"]).any() or torch.isnan(obs["critic"]).any() or torch.isnan(r).any())
        done = te | to
        sv = mm._step_values
        viol += int((sv[mid_before][:, pg_idx] != 0).sum())
        ends["pg"] += int((done & ~mid_before).sum())
        ends["mid"] += int((done & mid_before).sum())
        for n in acc:
            i = names.index(n)
            acc[n][0] += float(sv[done, i].sum())
            acc[n][1] += float(done.sum())
    report(f"_pg metrics are 0 in every mid-task-start env step ({policy})", viol == 0,
           f"violations={viol}, episode ends: pre-contact {ends['pg']}, mid-task {ends['mid']}")
    report(f"no NaN in obs/reward ({policy})", not nan)
    return {n: v[0] / max(v[1], 1) for n, v in acc.items()} | {"ends_pg": ends["pg"], "ends_mid": ends["mid"]}


def check_midtask(env: ManagerBasedRlEnv) -> None:
    c = M.cmd(env)
    env.reset()
    # Reset state, before any step (forward() was called by reset()).
    hand = c.active_hand_w
    gidx = c.clip_off[c.clip] + c.time_steps - 1     # command already advanced one frame
    ref_q = c.m_door[gidx]
    dq = torch.rad2deg((c.door_q - ref_q).abs())
    d = torch.norm(hand - c.hook_point_w, dim=-1) * 100
    in_gap = c.active_hand_in_gap.float().mean()
    beyond = ref_q > Q1
    seal_ok = bool(torch.all((c.door_q > Q1) == beyond))
    report("mid-task starts: door at the reference angle", float(dq.max()) < 1e-3,
           f"max |q - q_ref(t0)| {float(dq.max()):.2e} deg; door > q1 in {int(beyond.sum())}/{env.num_envs}")
    report("mid-task starts: seal state consistent with reference (q > q1 iff q_ref > q1)", seal_ok)
    print(f"mid-task starts: active hand centre -> hook point (cm): median {d.median():.2f}, "
          f"p90 {d.quantile(0.9):.2f}, max {d.max():.2f}; hand in gap box {in_gap:.3f}; "
          f"all midtask {bool(c.midtask.all())}")
    env.step(ref_action(env))
    f = torch.norm(M.active_hand_bar_force(env), dim=-1)
    print(f"mid-task starts after 1 reference-action step: active hand-bar contact > 1 N in "
          f"{float((f > 1).float().mean()):.3f}, force median {f.median():.1f} N p90 {f.quantile(0.9):.1f} N "
          f"max {f.max():.1f} N")
    report("mid-task starts: hand at the handle (median hand-hook < 3 cm)", float(d.median()) < 3.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()

    env = make("Fridge-G1-Teacher", a.num_envs)
    obs_layout(env)
    check_wiring(env)
    check_reference_end_angles(env)
    check_seal(env)
    for pol in ("zero", "random", "reference"):
        res = check_pg_and_starts(env, a.steps, pol)
        keys = ["precontact_start", "success", "success_pg", "end_door", "end_upright", "end_retreat",
                "touched", "hooked", "seal_broken", "door_max_open", "door_max_deg", "ends_pg", "ends_mid"]
        print(f"rollout {pol} ({a.steps} steps, ended episodes): " +
              ", ".join(f"{k}={res[k]:.3f}" if isinstance(res[k], float) else f"{k}={res[k]}" for k in keys))
        tax = {k: round(v, 3) for k, v in res.items() if k.startswith("fail_")}
        print(f"  taxonomy (episode-end mean, pg): {tax}")
    rm = env.reward_manager
    print("reward terms:", rm.active_terms)
    env.close()

    env = make("Fridge-G1-Teacher", a.num_envs, midtask=1.0)
    check_midtask(env)
    env.close()

    env = make("Fridge-G1-Teacher-Eval", min(64, a.num_envs))
    c = M.cmd(env)
    env.reset()
    report("Eval task: no events, no mid-task starts", len(env.cfg.events) == 0 and not bool(c.midtask.any()),
           f"clips={c.num_clips}")
    env.close()

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    print("CHECK ENV PASSED" if n_fail == 0 else "CHECK ENV FAILED")


if __name__ == "__main__":
    main()
