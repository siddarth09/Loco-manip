"""Reference replay at fixed playback rates on the train clips (play cfg).

    python -m boxcarry.scripts.checks.replay_rate [--rates 0.8 1.0 1.25]
        [--num-envs 512] [--policy model.pt]

The play cfg has no DR, no reset noise and only pre-grasp starts.
Teleport (default): every step the robot root and joints are written to the
reference at the current frame (velocities = r x reference) and the PD target
is the next reference frame; the box is simulated. Box offsets are zeroed so
the robot reference and the box agree exactly.
--policy: the checkpoint drives the robot instead (play cfg box offsets kept,
as in the nominal eval).
One episode per env (the first). Per rate: termination cause, box off the floor
(lowest corner > lifted_m) at any step, a 1 s hold (the success_bonus rule) and
clip end reached with a hold (the eval success rule).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp
from boxcarry.tasks.cfg.common import task_yaml

TASK = "Boxcarry-G1-Teacher"
DEV = "cuda:0"
TERMS = ("motion_end", "box_lost", "box_dropped", "fall_height",
         "fall_orientation", "anchor_pos", "anchor_ori", "ee_body_pos",
         "time_out")


def _mean_or_nan(x: torch.Tensor, mask: torch.Tensor) -> float:
    return float(x[mask].mean()) if bool(mask.any()) else float("nan")


def run(rate: float, n: int, policy_path: str | None, seed: int) -> dict:
    """Replays n envs at a fixed rate and returns the per-rate summary."""
    y = task_yaml()
    lifted = float(y["box"]["lifted_m"])
    bonus = y["rewards"]["success_bonus"]
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = n
    cfg.seed = seed
    motion = cfg.commands["motion"]
    if policy_path is None:
        zero = (0.0, 0.0)
        motion.box_offset_x = motion.box_offset_y = zero
        motion.box_offset_yaw = motion.box_offset_away = zero
    env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    command = mdp.cmd(env)
    command._sample_rate = lambda k: torch.full((k,), rate, device=env.device)
    policy = None
    if policy_path is not None:
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

        agent = load_rl_cfg(TASK)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), None, DEV)
        runner.load(policy_path)
        policy = runner.get_inference_policy(DEV)
        obs = wrapped.get_observations()
    else:
        env.reset()
    action_term = env.action_manager.get_term("joint_pos")
    ids = torch.arange(n, device=env.device)
    dev = env.device
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    cause = np.array(["survived"] * n, dtype=object)
    off = torch.zeros(n, dtype=torch.bool, device=dev)
    held = torch.zeros(n, dtype=torch.bool, device=dev)
    hold_count = torch.zeros(n, dtype=torch.long, device=dev)
    max_z = torch.full((n,), -1.0, device=dev)
    ep_len = torch.zeros(n, device=dev)
    hold_steps = max(1, round(float(bonus["hold_s"]) / env.step_dt))
    steps = int(((command.clip_len.max() + 10) / min(rate, 1.0)).item())
    tm = env.termination_manager
    for k in range(steps):
        if policy is None:
            rows = command.gidx
            n_frames = command.clip_len[command.clip]
            next_frame = torch.minimum(
                torch.floor(command.phase + command.rate + 0.5).long(),
                n_frames - 1)
            next_rows = command.clip_off[command.clip] + next_frame
            command._write_reference_state_to_sim(
                ids, command.body_pos_w[:, 0], command.body_quat_w[:, 0],
                command.body_lin_vel_w[:, 0], command.body_ang_vel_w[:, 0],
                command.m_joint_pos[rows], command.joint_vel)
            target = command.m_joint_pos[next_rows]
            env.step((target - action_term.offset) / action_term.scale)
        else:
            with torch.no_grad():
                obs, *_ = wrapped.step(policy(obs))
        live = ~done
        fired = {t: tm.get_term(t) & live for t in TERMS
                 if t in tm.active_terms}
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        for t, f in fired.items():
            new = f & ~ended
            cause[new.cpu().numpy()] = t
            ended |= f
        # After a terminated step the box state is post-reset, so latches are
        # updated on surviving envs only.
        update = live & ~ended
        ep_len = torch.where(live & ended, float(k + 1), ep_len)
        z = mdp.box_low_z(env)
        off |= mdp.box_off_floor(env, lifted) & update
        max_z = torch.where(update, torch.maximum(max_z, z), max_z)
        err = torch.norm(
            command.box.data.root_link_pos_w - command.box_ref_pos_w, dim=-1)
        holding = mdp.box_lifted(env, lifted) & (err < float(bonus["tol_m"]))
        hold_count = torch.where(
            update & holding, hold_count + 1,
            torch.where(update, torch.zeros_like(hold_count), hold_count))
        held |= update & (hold_count >= hold_steps)
        done |= ended
        if bool(done.all()):
            break
    end_ok = torch.tensor(cause == "motion_end", device=dev)
    out = {
        "rate": rate, "n": n,
        "causes": {k: int((cause == k).sum()) for k in sorted(set(cause))},
        "off_floor": float(off.float().mean()),
        "held_1s": float(held.float().mean()),
        "held_and_clip_end": float((held & end_ok).float().mean()),
        "max_low_z_median_m": float(max_z.median()),
        "episode_steps_mean": _mean_or_nan(ep_len, done),
        "motion_end_steps_mean": _mean_or_nan(ep_len, end_ok & done),
    }
    env.close()
    return out


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[0.8, 1.0, 1.25])
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for rate in a.rates:
        print("RESULT", run(rate, a.num_envs, a.policy, a.seed), flush=True)


if __name__ == "__main__":
    main()
