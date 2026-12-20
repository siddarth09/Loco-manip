"""Fridge reward terms; each is its own RewardTermCfg (Episode_Reward/<name>).

Clip terms are 0 in the free phase; free-phase terms are 0 during the clip.
Free-phase positive terms are also 0 unless the episode's max door angle
reached the open target (penalties are ungated).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.utils.lab_api.math import quat_apply_inverse

from fridge.tasks.mdp import (
    active_hand_bar_contact,
    cmd,
    door_contact_any,
    success_components,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _clip(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).in_clip.float()


def _free(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).free.float()


def _free_opened(env: ManagerBasedRlEnv,
                 open_target_deg: float) -> torch.Tensor:
    command = cmd(env)
    command.track()
    opened = command.door_max >= math.radians(open_target_deg)
    return (command.free & opened).float()


# Tracking, clip only: mjlab tracking terms x in_clip.

def clip_root_pos(env: ManagerBasedRlEnv, command_name: str,
                  std: float) -> torch.Tensor:
    """mjlab motion_global_anchor_position_error_exp x in_clip."""
    return tmdp.motion_global_anchor_position_error_exp(
        env, command_name, std) * _clip(env)


def clip_root_ori(env: ManagerBasedRlEnv, command_name: str,
                  std: float) -> torch.Tensor:
    """mjlab motion_global_anchor_orientation_error_exp x in_clip."""
    return tmdp.motion_global_anchor_orientation_error_exp(
        env, command_name, std) * _clip(env)


def clip_body_pos(env: ManagerBasedRlEnv, command_name: str,
                  std: float) -> torch.Tensor:
    """mjlab motion_relative_body_position_error_exp x in_clip."""
    return tmdp.motion_relative_body_position_error_exp(
        env, command_name, std) * _clip(env)


def clip_body_ori(env: ManagerBasedRlEnv, command_name: str,
                  std: float) -> torch.Tensor:
    """mjlab motion_relative_body_orientation_error_exp x in_clip."""
    return tmdp.motion_relative_body_orientation_error_exp(
        env, command_name, std) * _clip(env)


def clip_body_lin_vel(env: ManagerBasedRlEnv, command_name: str,
                      std: float) -> torch.Tensor:
    """mjlab motion_global_body_linear_velocity_error_exp x in_clip."""
    return tmdp.motion_global_body_linear_velocity_error_exp(
        env, command_name, std) * _clip(env)


def clip_body_ang_vel(env: ManagerBasedRlEnv, command_name: str,
                      std: float) -> torch.Tensor:
    """mjlab motion_global_body_angular_velocity_error_exp x in_clip."""
    return tmdp.motion_global_body_angular_velocity_error_exp(
        env, command_name, std) * _clip(env)


def door_angle_tracking(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    """exp(-((q - q_ref) / std)^2) during the clip."""
    command = cmd(env)
    error = (command.door_q - command.ref_door_angle) / std
    return torch.exp(-torch.square(error)) * _clip(env)


def hook_progress(env: ManagerBasedRlEnv, max_rate: float,
                  force_n: float) -> torch.Tensor:
    """Increase rate of the episode's max door angle, gated on hooking.

    [ref contact window] x [active hand-bar contact] x
    clip(d(door_max)/dt, 0, max_rate). Only new maxima pay, so the episode
    sum is bounded by (max angle - start angle) / step_dt.
    """
    command = cmd(env)
    command.track()
    rate = (command.door_max - command.door_max_prev) / env.step_dt
    gate = (command.ref_contact_window
            & active_hand_bar_contact(env, force_n))
    return rate.clamp(0.0, max_rate) * gate.float()


def hand_out_of_gap(env: ManagerBasedRlEnv,
                    open_target_deg: float) -> torch.Tensor:
    """Active hand outside the handle gap box (free phase, door opened)."""
    out_of_gap = (~cmd(env).active_hand_in_gap).float()
    return out_of_gap * _free_opened(env, open_target_deg)


def free_door_contact(env: ManagerBasedRlEnv,
                      force_n: float) -> torch.Tensor:
    """Any robot-door contact in the free phase."""
    return door_contact_any(env, force_n).float() * _free(env)


def free_posture(env: ManagerBasedRlEnv, std: float,
                 open_target_deg: float) -> torch.Tensor:
    """exp(-mean_j (q_j - q_default_j)^2 / std^2), free phase, door opened.

    q_default is the robot's init_state joint pose.
    """
    robot = cmd(env).robot.data
    error = torch.mean(
        torch.square(robot.joint_pos - robot.default_joint_pos), -1)
    return torch.exp(-error / std**2) * _free_opened(env, open_target_deg)


def free_upright(env: ManagerBasedRlEnv, std: float,
                 open_target_deg: float) -> torch.Tensor:
    """exp(-|g_xy|^2 / std^2), free phase, door opened."""
    gravity = cmd(env).robot.data.projected_gravity_b
    tilt = torch.sum(torch.square(gravity[:, :2]), -1)
    return torch.exp(-tilt / std**2) * _free_opened(env, open_target_deg)


def door_below_target(env: ManagerBasedRlEnv,
                      open_target_deg: float) -> torch.Tensor:
    """clip((target - q) / target, 0, 1) in the free phase."""
    target = math.radians(open_target_deg)
    shortfall = (target - cmd(env).door_q) / target
    return shortfall.clamp(0.0, 1.0) * _free(env)


def door_pushed_closed(env: ManagerBasedRlEnv, max_rate: float,
                       force_n: float) -> torch.Tensor:
    """[robot-door contact] x clip(-qdot, 0, max_rate).

    0 while the reference door is closing.
    """
    command = cmd(env)
    closing_ref = command.ref_door_vel < 0.0
    closing_vel = (-command.door_qd).clamp(0.0, max_rate)
    gate = door_contact_any(env, force_n) & ~closing_ref
    return closing_vel * gate.float()


def base_stability(env: ManagerBasedRlEnv) -> torch.Tensor:
    """|pelvis w_xy|^2 + |g_xy - g_ref_xy|^2.

    g_ref is the reference pelvis's gravity direction during the clip and
    upright in the free phase.
    """
    command = cmd(env)
    robot = command.robot.data
    gravity_ref = quat_apply_inverse(
        command.body_quat_w[:, 0], robot.gravity_vec_w)
    gravity_ref = torch.where(
        command.free[:, None], torch.zeros_like(gravity_ref), gravity_ref)
    ang_vel = torch.sum(torch.square(robot.root_link_ang_vel_b[:, :2]), -1)
    tilt = torch.sum(
        torch.square(robot.projected_gravity_b[:, :2] - gravity_ref[:, :2]),
        -1)
    return ang_vel + tilt


def energy(env: ManagerBasedRlEnv) -> torch.Tensor:
    """sum_j |tau_j * qdot_j|."""
    robot = cmd(env).robot.data
    return torch.sum(torch.abs(robot.qfrc_actuator * robot.joint_vel), -1)


def success_bonus(env: ManagerBasedRlEnv, open_target_deg: float,
                  min_pelvis_z_m: float, max_tilt_deg: float) -> torch.Tensor:
    """1 on the episode's last step if success_components() succeeds."""
    return success_components(
        env, open_target_deg, min_pelvis_z_m, max_tilt_deg)["success"].float()


def fall(env: ManagerBasedRlEnv, term_names: tuple[str, ...]) -> torch.Tensor:
    """1 if any of the named termination terms fired this step."""
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in term_names:
        out |= env.termination_manager.get_term(name)
    return out.float()
