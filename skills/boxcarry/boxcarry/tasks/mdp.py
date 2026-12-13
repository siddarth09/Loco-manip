"""Box-carry state helpers, observation and termination terms.

Metrics: boxcarry/tasks/metrics.py. Rewards: boxcarry/rewards/box_rewards.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)

from boxcarry.tasks.links import LEFT_ARM_GRIP_BODIES, NONHAND_BODIES, RIGHT_ARM_GRIP_BODIES
from boxcarry.tasks.motion import MultiClipMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def cmd(env: ManagerBasedRlEnv, name: str = "motion") -> MultiClipMotionCommand:
    return cast(MultiClipMotionCommand, env.command_manager.get_term(name))


def _rot6(q: torch.Tensor) -> torch.Tensor:
    return matrix_from_quat(q)[..., :2].reshape(q.shape[0], -1)


# Box state helpers.

def box_rest_z(env: ManagerBasedRlEnv, command_name: str = "motion") -> float:
    return float(cmd(env, command_name).cfg.box_half_extents[2])


def box_lifted(env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return c.box.data.root_link_pos_w[:, 2] > box_rest_z(env, command_name) + lifted_m


def ref_box_lifted(env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return c.box_ref_pos_w[:, 2] > box_rest_z(env, command_name) + lifted_m


_CORNER_SIGNS = torch.tensor(
    [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])


def lowest_corner_z(env: ManagerBasedRlEnv, pos_w: torch.Tensor, quat_w: torch.Tensor,
                    command_name: str = "motion") -> torch.Tensor:
    """Height of the lowest box corner above the env origin, m (0 = box on the floor)."""
    c = cmd(env, command_name)
    h = torch.tensor(c.cfg.box_half_extents, device=pos_w.device)
    corners = _CORNER_SIGNS.to(pos_w.device) * h
    rz = matrix_from_quat(quat_w)[:, 2, :]
    z = (rz @ corners.T).min(-1).values + pos_w[:, 2]
    return z - env.scene.env_origins[:, 2]


def box_low_z(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return lowest_corner_z(env, c.box.data.root_link_pos_w, c.box.data.root_link_quat_w, command_name)


def ref_box_low_z(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return lowest_corner_z(env, c.box_ref_pos_w, c.box_ref_quat_w, command_name)


def box_off_floor(env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion") -> torch.Tensor:
    """Lowest box corner above lifted_m (box_lifted is also true for a box tipped onto a corner)."""
    return box_low_z(env, command_name) > lifted_m


def ref_grasp_phase(env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion") -> torch.Tensor:
    """Reference robot-box contact (clearance <= pre-grasp margin) or reference box lifted."""
    c = cmd(env, command_name)
    return (c.ref_clearance <= c.cfg.offset_clearance_margin) | ref_box_lifted(env, lifted_m, command_name)


def box_tilt_to_ref(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Angle between box local z axis and reference box local z axis, rad."""
    c = cmd(env, command_name)
    a = matrix_from_quat(c.box.data.root_link_quat_w)[:, :, 2]
    b = matrix_from_quat(c.box_ref_quat_w)[:, :, 2]
    return torch.acos((a * b).sum(-1).clamp(-1.0, 1.0))


def box_xy_error(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return torch.norm(c.box.data.root_link_pos_w[:, :2] - c.box_ref_pos_w[:, :2], dim=-1)


def side_force_w(env: ManagerBasedRlEnv, sensor_name: str, body_names: tuple[str, ...]) -> torch.Tensor:
    """Sum over body_names of the net contact force the robot applies to the box, world frame, N.

    Sensor netforce = force of the primary (robot link) on the secondary (box); measured by
    scripts/checks/check_contact_force_sign.py (logs/check_contact_force_sign.log).
    """
    s: ContactSensor = env.scene[sensor_name]
    names = [n.split("/")[-1] for n in s.primary_names]
    idx = [names.index(b) for b in body_names]
    f = s.data.force
    assert f is not None
    return f[:, idx].sum(1)


def pelvis_lateral_axis(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Unit horizontal left->right axis of the robot: normalized xy of pelvis -y, world frame [B, 2]."""
    q = cmd(env, command_name).robot.data.root_link_quat_w
    u = -matrix_from_quat(q)[:, :2, 1]
    return u / torch.norm(u, dim=-1, keepdim=True).clamp(min=1e-6)


def bilateral_compression(
    f_left_w: torch.Tensor, f_right_w: torch.Tensor, u_lr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inward horizontal force of each side on the box along the robot's lateral axis, N (>= 0).

    Forces are on the box, world frame; u_lr = unit horizontal left->right axis (pelvis -y).
    c_L = max(f_L,h . u, 0) (left arm pushing right), c_R = max(-f_R,h . u, 0) (right arm
    pushing left). Vertical force and forces without an inward lateral part give 0.
    """
    fl, fr = f_left_w[:, :2], f_right_w[:, :2]
    return (fl * u_lr).sum(-1).clamp(min=0.0), (-(fr * u_lr).sum(-1)).clamp(min=0.0)


def box_squeeze_forces(env: ManagerBasedRlEnv, sensor_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    return bilateral_compression(
        side_force_w(env, sensor_name, LEFT_ARM_GRIP_BODIES),
        side_force_w(env, sensor_name, RIGHT_ARM_GRIP_BODIES),
        pelvis_lateral_axis(env))


def nonhand_contact_count(env: ManagerBasedRlEnv, sensor_name: str, force_n: float) -> torch.Tensor:
    """Number of NONHAND_BODIES with net box contact force above force_n."""
    s: ContactSensor = env.scene[sensor_name]
    names = [n.split("/")[-1] for n in s.primary_names]
    idx = [names.index(b) for b in NONHAND_BODIES]
    f = s.data.force
    assert f is not None
    return (torch.norm(f[:, idx], dim=-1) > force_n).sum(-1)


# Observations.

def box_pose_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Box position (3) + orientation 6D (6) in the robot pelvis frame. Privileged."""
    c = cmd(env, command_name)
    r = c.robot.data
    pos, ori = subtract_frame_transforms(
        r.root_link_pos_w, r.root_link_quat_w,
        c.box.data.root_link_pos_w, c.box.data.root_link_quat_w,
    )
    return torch.cat([pos, _rot6(ori)], -1)


def box_vel_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Box linear and angular velocity in the robot pelvis frame (critic only)."""
    c = cmd(env, command_name)
    q = c.robot.data.root_link_quat_w
    return torch.cat([
        quat_apply_inverse(q, c.box.data.root_link_lin_vel_w),
        quat_apply_inverse(q, c.box.data.root_link_ang_vel_w),
    ], -1)


def motion_box_pose_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Reference box pose in the reference anchor frame (3 + 6). Reference data only."""
    c = cmd(env, command_name)
    pos, ori = subtract_frame_transforms(
        c.anchor_pos_w, c.anchor_quat_w, c.box_ref_pos_w, c.box_ref_quat_w
    )
    return torch.cat([pos, _rot6(ori)], -1)


def box_contact_forces_b(
    env: ManagerBasedRlEnv, sensor_name: str, body_names: tuple[str, ...], scale_n: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Net box contact force on body_names (in that order), pelvis frame, / scale_n, clipped."""
    s: ContactSensor = env.scene[sensor_name]
    names = [n.split("/")[-1] for n in s.primary_names]
    idx = [names.index(b) for b in body_names]
    f = s.data.force
    assert f is not None
    f = f[:, idx]
    q = cmd(env, command_name).robot.data.root_link_quat_w
    qb = q[:, None, :].expand(-1, f.shape[1], -1)
    fb = quat_apply_inverse(qb, f) / scale_n
    return fb.clamp(-5.0, 5.0).reshape(f.shape[0], -1)


# Terminations.

def motion_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    return cmd(env, command_name).at_clip_end


def fall_height(env: ManagerBasedRlEnv, minimum_height: float, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    z = c.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return z < minimum_height


def fall_orientation(
    env: ManagerBasedRlEnv, max_rel_tilt_rad: float, abs_proj_grav_z: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Pelvis gravity direction > max_rel_tilt_rad from the reference pelvis's, or absolute
    projected gravity z > abs_proj_grav_z (backstop above anything in the reference)."""
    c = cmd(env, command_name)
    assert c.cfg.body_names[0] == "pelvis"
    g = c.robot.data.projected_gravity_b
    g_ref = quat_apply_inverse(c.body_quat_w[:, 0], torch.tensor([0.0, 0.0, -1.0], device=g.device).expand_as(g))
    ang = torch.acos((g * g_ref).sum(-1).clamp(-1.0, 1.0))
    return (ang > max_rel_tilt_rad) | (g[:, 2] > abs_proj_grav_z)


def box_lost(env: ManagerBasedRlEnv, distance_m: float, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    return torch.norm(c.box.data.root_link_pos_w - c.box_ref_pos_w, dim=-1) > distance_m


class box_dropped(ManagerTermBase):
    """Box lifted earlier this episode, reference box lifted, z_ref - z_box > drop_m."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.ever_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.ever_lifted[env_ids if env_ids is not None else slice(None)] = False

    def __call__(
        self, env: ManagerBasedRlEnv, drop_m: float, lifted_m: float, command_name: str = "motion"
    ) -> torch.Tensor:
        c = cmd(env, command_name)
        self.ever_lifted |= box_lifted(env, lifted_m, command_name)
        dz = c.box_ref_pos_w[:, 2] - c.box.data.root_link_pos_w[:, 2]
        return self.ever_lifted & ref_box_lifted(env, lifted_m, command_name) & (dz > drop_m)
