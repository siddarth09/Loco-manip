"""Reset test for carry-phase starts: all resets in the carry window, box speed / off-floor over 100 steps.

  python -m boxcarry.scripts.checks.check_carry_reset <model_N.pt> policy|zero
"""
import sys
from dataclasses import asdict
import torch
import boxcarry.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from boxcarry.tasks import mdp as M

ckpt = sys.argv[1]; mode = sys.argv[2]  # policy | zero
cfg = load_env_cfg("Boxcarry-G1-Teacher"); agent = load_rl_cfg("Boxcarry-G1-Teacher")
cfg.scene.num_envs = 1024
cfg.commands["motion"].carry_start_prob = 1.0
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
r = MjlabOnPolicyRunner(w, asdict(agent), device="cuda:0")
r.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
obs = w.get_observations()
c = M.cmd(env)
print("carry_start frac", c.carry_start.float().mean().item(), "ref clearance at t0: median",
      c.ref_clearance.median().item(), "min", c.ref_clearance.min().item())
alive = torch.ones(env.num_envs, dtype=torch.bool, device="cuda:0")
with torch.inference_mode():
    for t in range(1, 101):
        a = pol(obs) if mode == "policy" else torch.zeros(env.num_envs, env.action_manager.total_action_dim, device="cuda:0")
        obs, _, done, _ = w.step(a)
        alive &= ~done.bool()
        if t in (1, 2, 5, 10, 25, 50, 100):
            if not alive.any():
                break
            v = torch.norm(c.box.data.root_link_lin_vel_w, dim=-1)[alive]
            off = M.box_off_floor(env, 0.10)[alive].float().mean().item()
            err = torch.norm(c.box.data.root_link_pos_w - c.box_ref_pos_w, dim=-1)[alive]
            print(f"t={t:3d} n={int(alive.sum())} box speed med {v.median():.2f} p99 {v.quantile(.99):.2f} max {v.max():.2f} m/s | off_floor {off:.3f} | box-ref err med {err.median():.3f}")
