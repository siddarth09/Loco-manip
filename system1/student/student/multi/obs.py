"""Observation terms of the two-skill student (fridge + box carry).

Box-carry reference placement: the box and the whole reference are moved by
the per-env transform E; the robot spawns at ref(t0) + env origin. E is the
identity plus the env origin whenever the robot starts coupled to the box
(touching or carrying), so the start frame S is the env origin for every
episode and terms placed by S carry no information about E.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import subtract_frame_transforms

from boxcarry.tasks.mdp import cmd as box_cmd
from fridge.tasks.mdp import rot6

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ObsFunc = Callable[["ManagerBasedRlEnv"], torch.Tensor]


def box_motion_anchor_ori_odom(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference anchor orientation (placed by S) in the robot anchor frame.

    Box-carry counterpart of student.obs.motion_anchor_ori_odom.

    Args:
        env: Box-carry env.

    Returns:
        rot6 [n, 6].
    """
    command = box_cmd(env)
    frame = command.gidx
    anchor = command.motion_anchor_body_index
    ref_pos = command.m_body_pos[frame, anchor] + env.scene.env_origins
    ref_quat = command.m_body_quat[frame, anchor]
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, ref_pos,
        ref_quat)
    return rot6(ori)


def skill_onehot(env: ManagerBasedRlEnv, index: int,
                 num_skills: int) -> torch.Tensor:
    """Constant skill one-hot.

    Args:
        env: Env.
        index: Skill index of this env.
        num_skills: One-hot width.

    Returns:
        [n, num_skills].
    """
    out = torch.zeros(env.num_envs, num_skills, device=env.device)
    out[:, index] = 1.0
    return out


def padded_concat(env: ManagerBasedRlEnv, terms: dict[str, ObsFunc],
                  dim: int) -> torch.Tensor:
    """Concatenates stateless obs terms and zero-pads to dim.

    Args:
        env: Env.
        terms: Name -> obs function taking only env, in output order.
        dim: Output width.

    Returns:
        [n, dim].

    Raises:
        ValueError: If the concatenated terms exceed dim.
    """
    x = torch.cat([f(env).reshape(env.num_envs, -1) for f in terms.values()],
                  -1)
    if x.shape[-1] > dim:
        raise ValueError(f"slot terms {list(terms)} are {x.shape[-1]} > {dim}")
    return torch.nn.functional.pad(x, (0, dim - x.shape[-1]))
