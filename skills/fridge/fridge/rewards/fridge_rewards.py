"""Fridge reward terms. Each is a separate RewardTermCfg -> Episode_Reward/<name>.

Clip terms are 0 in the free phase; free-phase terms are 0 during the clip. Free-phase positive
terms are also 0 unless the episode's max door angle reached the open target (penalties ungated).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.tracking import mdp as tmdp
from mjlab.utils.lab_api.math import quat_apply_inverse

from fridge.tasks.mdp import active_hand_bar_contact, cmd, door_contact_any, success_components

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _clip(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).in_clip.float()


def _free(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).free.float()


def _free_opened(env: ManagerBasedRlEnv, open_target_deg: float) -> torch.Tensor:
    c = cmd(env)
    c.track()
    return (c.free & (c.door_max >= math.radians(open_target_deg))).float()


# Tracking, clip only (mjlab tracking terms x in_clip).

def clip_root_pos(env, command_name: str, std: float):
    return tmdp.motion_global_anchor_position_error_exp(env, command_name, std) * _clip(env)


def clip_root_ori(env, command_name: str, std: float):
    return tmdp.motion_global_anchor_orientation_error_exp(env, command_name, std) * _clip(env)


def clip_body_pos(env, command_name: str, std: float):
    return tmdp.motion_relative_body_position_error_exp(env, command_name, std) * _clip(env)


def clip_body_ori(env, command_name: str, std: float):
    return tmdp.motion_relative_body_orientation_error_exp(env, command_name, std) * _clip(env)


def clip_body_lin_vel(env, command_name: str, std: float):
    return tmdp.motion_global_body_linear_velocity_error_exp(env, command_name, std) * _clip(env)


def clip_body_ang_vel(env, command_name: str, std: float):
    return tmdp.motion_global_body_angular_velocity_error_exp(env, command_name, std) * _clip(env)


def door_angle_tracking(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    c = cmd(env)
    return torch.exp(-torch.square((c.door_q - c.ref_door_angle) / std)) * _clip(env)


def hook_progress(env: ManagerBasedRlEnv, max_rate: float, force_n: float) -> torch.Tensor:
    """[ref contact window] x [active hand-bar contact] x clip(d(episode max door angle)/dt, 0, max_rate).

    Only new maxima pay, so the episode sum is bounded by (max angle - start angle) / step_dt.
    """
    c = cmd(env)
    c.track()
    rate = ((c.door_max - c.door_max_prev) / env.step_dt).clamp(0.0, max_rate)
    gate = c.ref_contact_window & active_hand_bar_contact(env, force_n)
    return rate * gate.float()


def hand_out_of_gap(env: ManagerBasedRlEnv, open_target_deg: float) -> torch.Tensor:
    return (~cmd(env).active_hand_in_gap).float() * _free_opened(env, open_target_deg)


def free_door_contact(env: ManagerBasedRlEnv, force_n: float) -> torch.Tensor:
    return door_contact_any(env, force_n).float() * _free(env)


def free_posture(env: ManagerBasedRlEnv, std: float, open_target_deg: float) -> torch.Tensor:
    """exp(-mean_j (q_j - q_default_j)^2 / std^2), q_default = robot init_state joint pose."""
    d = cmd(env).robot.data
    e = torch.mean(torch.square(d.joint_pos - d.default_joint_pos), -1)
    return torch.exp(-e / std**2) * _free_opened(env, open_target_deg)


def free_upright(env: ManagerBasedRlEnv, std: float, open_target_deg: float) -> torch.Tensor:
    g = cmd(env).robot.data.projected_gravity_b
    return torch.exp(-torch.sum(torch.square(g[:, :2]), -1) / std**2) * _free_opened(env, open_target_deg)


def door_below_target(env: ManagerBasedRlEnv, open_target_deg: float) -> torch.Tensor:
    t = math.radians(open_target_deg)
    return ((t - cmd(env).door_q) / t).clamp(0.0, 1.0) * _free(env)


def door_pushed_closed(env: ManagerBasedRlEnv, max_rate: float, force_n: float) -> torch.Tensor:
    """[robot-door contact] x clip(-qdot, 0, max_rate); 0 while the reference door is closing."""
    c = cmd(env)
    closing_ref = c.ref_door_vel < 0.0
    v = (-c.door_qd).clamp(0.0, max_rate)
    return v * (door_contact_any(env, force_n) & ~closing_ref).float()


def base_stability(env: ManagerBasedRlEnv) -> torch.Tensor:
    """|pelvis w_xy|^2 + |g_xy - g_ref_xy|^2; g_ref = reference pelvis (clip) or upright (free)."""
    c = cmd(env)
    d = c.robot.data
    g_ref = quat_apply_inverse(c.body_quat_w[:, 0], d.gravity_vec_w)
    g_ref = torch.where(c.free[:, None], torch.zeros_like(g_ref), g_ref)
    w = torch.sum(torch.square(d.root_link_ang_vel_b[:, :2]), -1)
    tilt = torch.sum(torch.square(d.projected_gravity_b[:, :2] - g_ref[:, :2]), -1)
    return w + tilt


def energy(env: ManagerBasedRlEnv) -> torch.Tensor:
    d = cmd(env).robot.data
    return torch.sum(torch.abs(d.qfrc_actuator * d.joint_vel), -1)


def success_bonus(env: ManagerBasedRlEnv, open_target_deg: float, min_pelvis_z_m: float,
                  max_tilt_deg: float) -> torch.Tensor:
    """1 on the last step of the episode if door >= target, upright, active hand out of the gap."""
    return success_components(env, open_target_deg, min_pelvis_z_m, max_tilt_deg)["success"].float()


def fall(env: ManagerBasedRlEnv, term_names: tuple[str, ...]) -> torch.Tensor:
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for t in term_names:
        out |= env.termination_manager.get_term(t)
    return out.float()
