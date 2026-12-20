"""Contact-sensor sign check: cos(netforce, link->box) under reference targets.

cos > 0 means the sensor force is the force the robot link applies to the box.

    python -m boxcarry.scripts.checks.check_contact_force_sign
"""

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp

NUM_ENVS = 256
MIN_FORCE_N = 5.0


def main() -> None:
    """Entry point; see the module docstring."""
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    cfg.scene.num_envs = NUM_ENVS
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    action_term = env.action_manager.get_term("joint_pos")
    command = mdp.cmd(env)
    sensor = env.scene["box_contact"]
    names = [n.split("/")[-1] for n in sensor.primary_names]
    body_idx = [command.robot.body_names.index(n) for n in names]
    cos_all = []
    for _ in range(200):
        env.step((command.joint_pos - action_term._offset) / action_term._scale)
        force = sensor.data.force  # [B, P, 3]
        link_pos = command.robot.data.body_link_pos_w[:, body_idx]
        to_box = command.box.data.root_link_pos_w[:, None, :] - link_pos
        mag = force.norm(dim=-1)
        cos = (force * to_box).sum(-1) / (
            mag * to_box.norm(dim=-1)).clamp(min=1e-6)
        cos_all.append(cos[mag > MIN_FORCE_N].cpu())
    x = torch.cat(cos_all)
    print(f"contacts > 5 N: {x.numel()} cos(f, link->box) "
          f"median {x.median():.3f} p10 {x.quantile(.1):.3f} "
          f"p90 {x.quantile(.9):.3f} frac>0 {(x > 0).float().mean():.3f}")


if __name__ == "__main__":
    main()
