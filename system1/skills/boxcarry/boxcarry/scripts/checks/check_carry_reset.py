"""Reset test for carry-phase starts: box speed and off-floor over 100 steps.

All resets start in the carry window.

    python -m boxcarry.scripts.checks.check_carry_reset <model_N.pt> policy|zero
"""

from dataclasses import asdict
import sys

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp

DEV = "cuda:0"
REPORT_STEPS = (1, 2, 5, 10, 25, 50, 100)


def main() -> None:
    """Entry point; see the module docstring."""
    ckpt, mode = sys.argv[1], sys.argv[2]  # mode: policy | zero
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    agent = load_rl_cfg("Boxcarry-G1-Teacher")
    cfg.scene.num_envs = 1024
    cfg.commands["motion"].carry_start_prob = 1.0
    env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=DEV)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=DEV)
    policy = runner.get_inference_policy(device=DEV)
    obs = wrapped.get_observations()
    command = mdp.cmd(env)
    print("carry_start frac", command.carry_start.float().mean().item(),
          "ref clearance at t0: median", command.ref_clearance.median().item(),
          "min", command.ref_clearance.min().item())
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=DEV)
    zero = torch.zeros(
        env.num_envs, env.action_manager.total_action_dim, device=DEV)
    with torch.inference_mode():
        for t in range(1, 101):
            action = policy(obs) if mode == "policy" else zero
            obs, _, done, _ = wrapped.step(action)
            alive &= ~done.bool()
            if t not in REPORT_STEPS:
                continue
            if not alive.any():
                break
            box = command.box.data
            speed = torch.norm(box.root_link_lin_vel_w, dim=-1)[alive]
            off = mdp.box_off_floor(env, 0.10)[alive].float().mean().item()
            err = torch.norm(
                box.root_link_pos_w - command.box_ref_pos_w, dim=-1)[alive]
            print(f"t={t:3d} n={int(alive.sum())} box speed med "
                  f"{speed.median():.2f} p99 {speed.quantile(.99):.2f} "
                  f"max {speed.max():.2f} m/s | off_floor {off:.3f} | "
                  f"box-ref err med {err.median():.3f}")


if __name__ == "__main__":
    main()
