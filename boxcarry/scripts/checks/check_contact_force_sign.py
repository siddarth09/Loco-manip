"""Contact-sensor sign check: drive the robot with reference joint targets, report cos(netforce, link->box).

    python -m boxcarry.scripts.checks.check_contact_force_sign

cos > 0 => sensor force = force the robot link applies to the box.
"""
import torch
import boxcarry.tasks  # noqa
from boxcarry.tasks import mdp as M
from boxcarry.tasks.links import CONTACT_OBS_BODIES
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
N = 256
cfg = load_env_cfg("Boxcarry-G1-Teacher"); cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
term = env.action_manager.get_term("joint_pos")
c = M.cmd(env); s = env.scene["box_contact"]
names = [n.split("/")[-1] for n in s.primary_names]
bidx = [c.robot.body_names.index(n) for n in names]
cos_all = []
for t in range(200):
    a = (c.joint_pos - term._offset) / term._scale
    env.step(a)
    f = s.data.force  # [B,P,3]
    lp = c.robot.data.body_link_pos_w[:, bidx]
    d = c.box.data.root_link_pos_w[:, None, :] - lp
    mag = f.norm(dim=-1)
    m = mag > 5.0
    cos = (f * d).sum(-1) / (mag * d.norm(dim=-1)).clamp(min=1e-6)
    cos_all.append(cos[m].cpu())
x = torch.cat(cos_all)
print("contacts > 5 N:", x.numel(), "cos(f, link->box) median %.3f p10 %.3f p90 %.3f frac>0 %.3f" % (x.median(), x.quantile(.1), x.quantile(.9), (x > 0).float().mean()))
