"""Real-contact sign check of the squeeze axis: drive the robot with reference joint targets; when both arms
push the box horizontally (> 5 N), report f_L.u and -f_R.u (u = pelvis_lateral_axis). Both > 0 = inward.

    python -m boxcarry.scripts.checks.check_squeeze_axis_real
"""
import torch
import boxcarry.tasks  # noqa
from boxcarry.tasks import mdp as M
from boxcarry.tasks.links import LEFT_ARM_GRIP_BODIES, RIGHT_ARM_GRIP_BODIES
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
N = 256
cfg = load_env_cfg("Boxcarry-G1-Teacher"); cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
term = env.action_manager.get_term("joint_pos"); c = M.cmd(env)
rows = []
for t in range(200):
    env.step((c.joint_pos - term._offset) / term._scale)
    fl = M.side_force_w(env, "box_contact", LEFT_ARM_GRIP_BODIES); fr = M.side_force_w(env, "box_contact", RIGHT_ARM_GRIP_BODIES)
    u = M.pelvis_lateral_axis(env)
    both = (fl[:, :2].norm(dim=-1) > 5) & (fr[:, :2].norm(dim=-1) > 5)
    rows.append(torch.stack([(fl[:, :2] * u).sum(-1), -(fr[:, :2] * u).sum(-1)], -1)[both].cpu())
x = torch.cat(rows)
print(f"steps with both sides |F_h| > 5 N: {len(x)}; f_L.u median {x[:,0].median():.2f} N, frac>0 {(x[:,0]>0).float().mean():.3f}; "
      f"-f_R.u median {x[:,1].median():.2f} N, frac>0 {(x[:,1]>0).float().mean():.3f}")
