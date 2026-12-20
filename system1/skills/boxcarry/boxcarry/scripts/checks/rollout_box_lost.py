"""Rolls out a checkpoint (DR on) and records the box state when box_lost fires.

    python -m boxcarry.scripts.checks.rollout_box_lost
        <model.pt> <num_envs> <steps>
"""

from dataclasses import asdict
import sys

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import matrix_from_quat
import numpy as np
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp

TASK = "Boxcarry-G1-Teacher"
DEV = "cuda:0"
COLUMNS = ("episode step", "ref box z above rest", "box z above rest",
           "box-ref xy err", "box tilt rad", "lowest corner z")


def _tilt(command, ids: torch.Tensor) -> torch.Tensor:
    rot = matrix_from_quat(command.box.data.root_link_quat_w[ids])
    return torch.acos(rot[:, 2, 2].clamp(-1, 1))


def _lowest_corner(command, ids: torch.Tensor) -> torch.Tensor:
    half = torch.tensor(command.cfg.box_half_extents, device=command.device)
    signs = torch.tensor(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
        device=command.device, dtype=torch.float32)
    rot = matrix_from_quat(command.box.data.root_link_quat_w[ids])
    corner_z = (torch.einsum("nj,kj->nk", rot[:, 2, :], signs * half)
                + command.box.data.root_link_pos_w[ids, 2:3])
    return corner_z.min(-1).values - command._env.scene.env_origins[ids, 2]


def main() -> None:
    """Entry point; see the module docstring."""
    ckpt, n_envs, n_steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = n_envs
    events = []
    box_lost = mdp.box_lost

    def box_lost_recorded(env, distance_m, command_name="motion"):
        out = box_lost(env, distance_m, command_name)
        command = mdp.cmd(env)
        rest_z = mdp.box_rest_z(env)
        if out.any():
            ids = out.nonzero().squeeze(-1)
            box = command.box.data.root_link_pos_w[ids]
            ref = command.box_ref_pos_w[ids]
            events.append(torch.stack([
                env.episode_length_buf[ids].float(),
                ref[:, 2] - rest_z,
                box[:, 2] - rest_z,
                torch.norm(box[:, :2] - ref[:, :2], dim=-1),
                _tilt(command, ids),
                _lowest_corner(command, ids),
            ], -1).cpu())
        return out

    cfg.terminations["box_lost"].func = box_lost_recorded
    env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    agent = load_rl_cfg(TASK)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), None, DEV)
    runner.load(ckpt)
    policy = runner.get_inference_policy(DEV)
    obs = wrapped.get_observations()
    done_count = {}
    for _ in range(n_steps):
        with torch.no_grad():
            obs, *_ = wrapped.step(policy(obs))
        for k in env.termination_manager.active_terms:
            fired = int(env.termination_manager.get_term(k).sum())
            done_count[k] = done_count.get(k, 0) + fired
    a = torch.cat(events).numpy() if events else np.zeros((0, 6))
    print("terminations over", n_steps, "steps x", n_envs, "envs:", done_count)
    print("box_lost events", len(a))
    if not len(a):
        return
    for j, name in enumerate(COLUMNS):
        print(f"{name}: p10 {np.percentile(a[:, j], 10):.3f} "
              f"median {np.median(a[:, j]):.3f} "
              f"p90 {np.percentile(a[:, j], 90):.3f}")
    print("frac box_lost with box z > 0.05 above rest:",
          float((a[:, 2] > 0.05).mean()))
    print("frac box_lost with ref box z > 0.40:",
          float((a[:, 1] > 0.40).mean()),
          " xy err > 0.3:", float((a[:, 3] > 0.3).mean()))
    print("frac box_lost with lowest corner > 0.02 m (off floor):",
          float((a[:, 5] > 0.02).mean()))
    print("frac box_lost with tilt > 0.3 rad:", float((a[:, 4] > 0.3).mean()))


if __name__ == "__main__":
    main()
