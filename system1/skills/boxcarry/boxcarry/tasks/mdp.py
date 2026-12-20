"""Box-carry state helpers, observation terms and termination terms.

Metrics: boxcarry/tasks/metrics.py. Rewards: boxcarry/rewards/box_rewards.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)
import torch

from boxcarry.tasks.links import (
    LEFT_ARM_GRIP_BODIES,
    NONHAND_BODIES,
    RIGHT_ARM_GRIP_BODIES,
)
from boxcarry.tasks.motion import MultiClipMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_CORNER_SIGNS = torch.tensor(
    [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
)


def cmd(env: ManagerBasedRlEnv, name: str = "motion") -> MultiClipMotionCommand:
    """Returns the multi-clip motion command term."""
    return cast(MultiClipMotionCommand, env.command_manager.get_term(name))


def _rot6(quat: torch.Tensor) -> torch.Tensor:
    return matrix_from_quat(quat)[..., :2].reshape(quat.shape[0], -1)


# Box state helpers.


def box_rest_z(env: ManagerBasedRlEnv, command_name: str = "motion") -> float:
    """Box center height when resting on the floor, m."""
    return float(cmd(env, command_name).cfg.box_half_extents[2])


def box_lifted(
    env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion"
) -> torch.Tensor:
    """Box center more than lifted_m above its rest height."""
    command = cmd(env, command_name)
    rest_z = box_rest_z(env, command_name)
    return command.box.data.root_link_pos_w[:, 2] > rest_z + lifted_m


def ref_box_lifted(
    env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion"
) -> torch.Tensor:
    """Reference box center more than lifted_m above its rest height."""
    command = cmd(env, command_name)
    rest_z = box_rest_z(env, command_name)
    return command.box_ref_pos_w[:, 2] > rest_z + lifted_m


def lowest_corner_z(
    env: ManagerBasedRlEnv,
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    command_name: str = "motion",
) -> torch.Tensor:
    """Lowest box corner height above the env origin, m (0 = on the floor)."""
    command = cmd(env, command_name)
    half = torch.tensor(command.cfg.box_half_extents, device=pos_w.device)
    corners = _CORNER_SIGNS.to(pos_w.device) * half
    rot_z = matrix_from_quat(quat_w)[:, 2, :]
    z = (rot_z @ corners.T).min(-1).values + pos_w[:, 2]
    return z - env.scene.env_origins[:, 2]


def box_low_z(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Lowest corner height of the simulated box, m."""
    data = cmd(env, command_name).box.data
    return lowest_corner_z(
        env, data.root_link_pos_w, data.root_link_quat_w, command_name
    )


def ref_box_low_z(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Lowest corner height of the reference box, m."""
    command = cmd(env, command_name)
    return lowest_corner_z(
        env, command.box_ref_pos_w, command.box_ref_quat_w, command_name
    )


def box_off_floor(
    env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion"
) -> torch.Tensor:
    """Lowest box corner above lifted_m.

    Stricter than box_lifted, which is also true for a box tipped onto a corner.
    """
    return box_low_z(env, command_name) > lifted_m


def ref_grasp_phase(
    env: ManagerBasedRlEnv, lifted_m: float, command_name: str = "motion"
) -> torch.Tensor:
    """Reference robot-box contact (clearance <= margin) or reference lifted."""
    command = cmd(env, command_name)
    contact = command.ref_clearance <= command.cfg.offset_clearance_margin
    return contact | ref_box_lifted(env, lifted_m, command_name)


def box_tilt_to_ref(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Angle between the box and reference box local z axes, rad."""
    command = cmd(env, command_name)
    a = matrix_from_quat(command.box.data.root_link_quat_w)[:, :, 2]
    b = matrix_from_quat(command.box_ref_quat_w)[:, :, 2]
    return torch.acos((a * b).sum(-1).clamp(-1.0, 1.0))


def box_pos_error(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """|p_box - p_ref|, m."""
    command = cmd(env, command_name)
    return torch.norm(
        command.box.data.root_link_pos_w - command.box_ref_pos_w, dim=-1
    )


def box_xy_error(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Horizontal |p_box - p_ref|, m."""
    command = cmd(env, command_name)
    return torch.norm(
        command.box.data.root_link_pos_w[:, :2] - command.box_ref_pos_w[:, :2],
        dim=-1,
    )


def box_placed_at_ref(
    env: ManagerBasedRlEnv,
    low_z_max_m: float,
    xy_tol_m: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Box lowest corner below low_z_max_m and within xy_tol_m of the ref (xy)."""
    return ((box_low_z(env, command_name) < low_z_max_m)
            & (box_xy_error(env, command_name) <= xy_tol_m))


def success_placed(
    env: ManagerBasedRlEnv,
    low_z_max_m: float,
    xy_tol_m: float,
    success_reward_term: str,
    failure_terms: tuple[str, ...],
) -> torch.Tensor:
    """Success with put-down, valid on the terminal step (before the reset).

    success_bonus latch, motion_end fired with none of failure_terms, and
    box_placed_at_ref. The reference is at its last frame at motion_end.
    """
    tm = env.termination_manager
    latch = env.reward_manager.get_term_cfg(success_reward_term).func.succeeded
    failed = torch.zeros_like(latch)
    for name in failure_terms:
        failed |= tm.get_term(name)
    return (latch & tm.get_term("motion_end") & ~failed
            & box_placed_at_ref(env, low_z_max_m, xy_tol_m))


def _link_forces(
    env: ManagerBasedRlEnv, sensor_name: str, body_names: tuple[str, ...]
) -> torch.Tensor:
    """Net box contact force per body, world frame [B, n_bodies, 3], N."""
    sensor: ContactSensor = env.scene[sensor_name]
    names = [n.split("/")[-1] for n in sensor.primary_names]
    idx = [names.index(b) for b in body_names]
    force = sensor.data.force
    assert force is not None
    return force[:, idx]


def side_force_w(
    env: ManagerBasedRlEnv, sensor_name: str, body_names: tuple[str, ...]
) -> torch.Tensor:
    """Summed net force that body_names apply to the box, world frame, N.

    The sensor's netforce is the force of the primary (robot link) on the
    secondary (box); see scripts/checks/check_contact_force_sign.py.
    """
    return _link_forces(env, sensor_name, body_names).sum(1)


def pelvis_lateral_axis(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Unit horizontal left-to-right axis (pelvis -y), world frame [B, 2]."""
    quat = cmd(env, command_name).robot.data.root_link_quat_w
    u = -matrix_from_quat(quat)[:, :2, 1]
    return u / torch.norm(u, dim=-1, keepdim=True).clamp(min=1e-6)


def bilateral_compression(
    f_left_w: torch.Tensor, f_right_w: torch.Tensor, u_lr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inward horizontal force of each arm on the box along the lateral axis.

    c_L = max(f_L,h . u, 0) (left arm pushing right) and
    c_R = max(-f_R,h . u, 0) (right arm pushing left). Vertical force and forces
    without an inward lateral part contribute 0.

    Args:
        f_left_w: Left-arm force on the box, world frame [B, 3], N.
        f_right_w: Right-arm force on the box, world frame [B, 3], N.
        u_lr: Unit horizontal left-to-right axis [B, 2].

    Returns:
        (c_L, c_R), each [B], N, >= 0.
    """
    fl, fr = f_left_w[:, :2], f_right_w[:, :2]
    c_left = (fl * u_lr).sum(-1).clamp(min=0.0)
    c_right = (-(fr * u_lr).sum(-1)).clamp(min=0.0)
    return c_left, c_right


def box_squeeze_forces(
    env: ManagerBasedRlEnv, sensor_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """bilateral_compression of the two arms' grip-link forces, N."""
    return bilateral_compression(
        side_force_w(env, sensor_name, LEFT_ARM_GRIP_BODIES),
        side_force_w(env, sensor_name, RIGHT_ARM_GRIP_BODIES),
        pelvis_lateral_axis(env),
    )


def nonhand_contact_count(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float
) -> torch.Tensor:
    """Number of NONHAND_BODIES with net box contact force above force_n."""
    force = _link_forces(env, sensor_name, NONHAND_BODIES)
    return (torch.norm(force, dim=-1) > force_n).sum(-1)


# Observations.


def box_pose_b(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Privileged box position (3) and 6D orientation (6), pelvis frame."""
    command = cmd(env, command_name)
    robot = command.robot.data
    box = command.box.data
    pos, ori = subtract_frame_transforms(
        robot.root_link_pos_w, robot.root_link_quat_w,
        box.root_link_pos_w, box.root_link_quat_w,
    )
    return torch.cat([pos, _rot6(ori)], -1)


def box_pose_b_noisy(
    env: ManagerBasedRlEnv,
    pos_std_m: float,
    rot6_std: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """box_pose_b + N(0, (L * std)^2) per element, L = robust_level.

    At L = 0 the clean value is returned without drawing random numbers, so
    the RNG stream matches a cfg without noise.
    """
    x = box_pose_b(env, command_name)
    level = cmd(env, command_name).robust_level
    if level <= 0.0:
        return x
    std = torch.tensor([pos_std_m] * 3 + [rot6_std] * 6, device=x.device)
    std = std * level
    return x + std * torch.randn_like(x)


class BoxPoseDelayed(ManagerTermBase):
    """box_pose_b_noisy as seen through a perception pipeline with latency.

    Each episode draws a delay d ~ U{0, ..., floor(L * max_delay_steps)},
    L = robust_level at reset, and the term returns the noisy box pose from d
    policy steps ago. Models a box-pose estimator whose output arrives late.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.max_delay_steps = int(cfg.params["max_delay_steps"])
        self.command_name = cfg.params.get("command_name", "motion")
        self.buf_len = self.max_delay_steps + 1
        self.buf: torch.Tensor | None = None  # [buf_len, num_envs, 9]
        self.head = 0
        self.stamp: int | None = None
        self.delay = torch.zeros(env.num_envs, dtype=torch.long,
                                 device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool,
                                device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.fresh[ids] = True
        level = cmd(self._env, self.command_name).robust_level
        hi = int(level * self.max_delay_steps)
        n = int(self.fresh[ids].numel())
        self.delay[ids] = torch.randint(0, hi + 1, (n,),
                                        device=self.delay.device)

    def __call__(self, env: ManagerBasedRlEnv, pos_std_m: float,
                 rot6_std: float, max_delay_steps: int,
                 command_name: str = "motion") -> torch.Tensor:
        del max_delay_steps  # Read once in __init__.
        x = box_pose_b_noisy(env, pos_std_m, rot6_std, command_name)
        step = env.common_step_counter
        if self.buf is None:
            self.buf = x[None].repeat(self.buf_len, 1, 1)
        elif step != self.stamp:
            # Push once per env step; observations can be computed twice.
            self.head = (self.head + 1) % self.buf_len
            self.buf[self.head] = x
        self.stamp = step
        if self.fresh.any():
            self.buf[:, self.fresh] = x[self.fresh]
            self.fresh[:] = False
        idx = (self.head - self.delay) % self.buf_len
        return self.buf[idx, torch.arange(x.shape[0], device=x.device)]


def box_vel_b(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Box linear and angular velocity in the pelvis frame (critic only)."""
    command = cmd(env, command_name)
    quat = command.robot.data.root_link_quat_w
    box = command.box.data
    return torch.cat([
        quat_apply_inverse(quat, box.root_link_lin_vel_w),
        quat_apply_inverse(quat, box.root_link_ang_vel_w),
    ], -1)


def motion_box_pose_b(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Reference box pose in the reference anchor frame (3 + 6)."""
    command = cmd(env, command_name)
    pos, ori = subtract_frame_transforms(
        command.anchor_pos_w, command.anchor_quat_w,
        command.box_ref_pos_w, command.box_ref_quat_w,
    )
    return torch.cat([pos, _rot6(ori)], -1)


def box_contact_forces_b(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    body_names: tuple[str, ...],
    scale_n: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Net box contact force per body, pelvis frame, / scale_n, clipped to 5."""
    force = _link_forces(env, sensor_name, body_names)
    quat = cmd(env, command_name).robot.data.root_link_quat_w
    quat_b = quat[:, None, :].expand(-1, force.shape[1], -1)
    force_b = quat_apply_inverse(quat_b, force) / scale_n
    return force_b.clamp(-5.0, 5.0).reshape(force.shape[0], -1)


# Terminations.


def motion_end(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Reference clip reached its last frame."""
    return cmd(env, command_name).at_clip_end


def fall_height(
    env: ManagerBasedRlEnv, minimum_height: float, command_name: str = "motion"
) -> torch.Tensor:
    """Pelvis below minimum_height above the env origin."""
    command = cmd(env, command_name)
    z = command.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return z < minimum_height


def fall_orientation(
    env: ManagerBasedRlEnv,
    max_rel_tilt_rad: float,
    abs_proj_grav_z: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Pelvis tilted too far from the reference pelvis, or too far absolutely.

    Fires when the angle between the robot and reference pelvis gravity
    directions exceeds max_rel_tilt_rad, or when projected gravity z exceeds
    abs_proj_grav_z (a backstop above anything in the reference).
    """
    command = cmd(env, command_name)
    assert command.cfg.body_names[0] == "pelvis"
    grav = command.robot.data.projected_gravity_b
    down = torch.tensor([0.0, 0.0, -1.0], device=grav.device).expand_as(grav)
    grav_ref = quat_apply_inverse(command.body_quat_w[:, 0], down)
    angle = torch.acos((grav * grav_ref).sum(-1).clamp(-1.0, 1.0))
    return (angle > max_rel_tilt_rad) | (grav[:, 2] > abs_proj_grav_z)


def box_lost(
    env: ManagerBasedRlEnv, distance_m: float, command_name: str = "motion"
) -> torch.Tensor:
    """Box more than distance_m from the reference box."""
    return box_pos_error(env, command_name) > distance_m


class BoxDropped(ManagerTermBase):
    """Box lifted earlier, reference lifted now, and z_ref - z_box > drop_m."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.ever_lifted = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        ids = env_ids if env_ids is not None else slice(None)
        self.ever_lifted[ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        drop_m: float,
        lifted_m: float,
        command_name: str = "motion",
    ) -> torch.Tensor:
        command = cmd(env, command_name)
        self.ever_lifted |= box_lifted(env, lifted_m, command_name)
        box_z = command.box.data.root_link_pos_w[:, 2]
        dz = command.box_ref_pos_w[:, 2] - box_z
        ref_lifted = ref_box_lifted(env, lifted_m, command_name)
        return self.ever_lifted & ref_lifted & (dz > drop_m)
