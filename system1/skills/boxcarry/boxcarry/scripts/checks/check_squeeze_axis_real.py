"""Sign check of the squeeze axis under real contact.

Drives the robot with reference joint targets; when both arms push the box
horizontally (> 5 N), reports f_L.u and -f_R.u with u = pelvis_lateral_axis.
Both > 0 means inward.

    python -m boxcarry.scripts.checks.check_squeeze_axis_real
"""

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp
from boxcarry.tasks.links import LEFT_ARM_GRIP_BODIES, RIGHT_ARM_GRIP_BODIES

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
    rows = []
    for _ in range(200):
        env.step((command.joint_pos - action_term._offset) / action_term._scale)
        f_left = mdp.side_force_w(env, "box_contact", LEFT_ARM_GRIP_BODIES)
        f_right = mdp.side_force_w(env, "box_contact", RIGHT_ARM_GRIP_BODIES)
        u = mdp.pelvis_lateral_axis(env)
        both = ((f_left[:, :2].norm(dim=-1) > MIN_FORCE_N)
                & (f_right[:, :2].norm(dim=-1) > MIN_FORCE_N))
        inward = torch.stack([(f_left[:, :2] * u).sum(-1),
                              -(f_right[:, :2] * u).sum(-1)], -1)
        rows.append(inward[both].cpu())
    x = torch.cat(rows)
    print(
        f"steps with both sides |F_h| > 5 N: {len(x)}; "
        f"f_L.u median {x[:, 0].median():.2f} N, "
        f"frac>0 {(x[:, 0] > 0).float().mean():.3f}; "
        f"-f_R.u median {x[:, 1].median():.2f} N, "
        f"frac>0 {(x[:, 1] > 0).float().mean():.3f}")


if __name__ == "__main__":
    main()
