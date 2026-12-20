"""Fridge state helpers, observation and termination terms.

Metrics live in fridge/tasks/metrics.py, rewards in
fridge/rewards/fridge_rewards.py.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)

from fridge.assets.fridge import DOOR_BODY
from fridge.tasks.motion import FridgeMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

HAND_BAR_SENSOR = "hand_bar_contact"
DOOR_SENSOR = "door_contact"
# Contact force and hinge torque observations are clipped to this, after
# scaling.
OBS_CLIP = 5.0


def cmd(env: ManagerBasedRlEnv, name: str = "motion") -> FridgeMotionCommand:
    """Returns the fridge motion command term."""
    return cast(FridgeMotionCommand, env.command_manager.get_term(name))


def rot6(quat: torch.Tensor) -> torch.Tensor:
    """First two rotation-matrix columns of quat [n, 4], flattened [n, 6]."""
    return matrix_from_quat(quat)[..., :2].reshape(quat.shape[0], -1)


# Contacts. Sensor netforce = force of the primary on the secondary.

def sensor_forces(env: ManagerBasedRlEnv, sensor_name: str,
                  body_names: tuple[str, ...] | None = None) -> torch.Tensor:
    """Net contact force per primary [n, P, 3], world frame.

    Args:
        env: The environment.
        sensor_name: Contact sensor name.
        body_names: Subset and order of primary bodies; None = all.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force
    assert force is not None
    if body_names is None:
        return force
    names = [n.split("/")[-1] for n in sensor.primary_names]
    return force[:, [names.index(b) for b in body_names]]


def active_hand_bar_force(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Net force of the active hand body on the handle bar [n, 3], world."""
    # Primaries in HAND_LINKS order (left, right).
    force = sensor_forces(env, HAND_BAR_SENSOR)
    envs = torch.arange(env.num_envs, device=env.device)
    return force[envs, cmd(env).active_hand]


def active_hand_bar_contact(env: ManagerBasedRlEnv,
                            force_n: float = 1.0) -> torch.Tensor:
    """Active hand-bar net force above force_n [n] (bool)."""
    return torch.norm(active_hand_bar_force(env), dim=-1) > force_n


def door_contact_any(env: ManagerBasedRlEnv,
                     force_n: float = 1.0) -> torch.Tensor:
    """Any robot collision body with net door force above force_n [n]."""
    force = sensor_forces(env, DOOR_SENSOR)
    return (torch.norm(force, dim=-1) > force_n).any(-1)


# Success.

def upright(env: ManagerBasedRlEnv, min_pelvis_z_m: float,
            max_tilt_deg: float) -> torch.Tensor:
    """Pelvis above min_pelvis_z_m and tilted less than max_tilt_deg [n]."""
    robot = cmd(env).robot.data
    z = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    gravity_z = robot.projected_gravity_b[:, 2]
    return ((z > min_pelvis_z_m)
            & (gravity_z < -math.cos(math.radians(max_tilt_deg))))


def success_components(
    env: ManagerBasedRlEnv, open_target_deg: float, min_pelvis_z_m: float,
    max_tilt_deg: float,
) -> dict[str, torch.Tensor]:
    """Success and its parts, each true only on the episode's last step.

    Returns:
        Dict of [n] bool tensors: end (last step), door (door >= target),
        upright, retreat (active hand out of the handle gap) and
        success = door & upright & retreat.
    """
    command = cmd(env)
    end = command.at_episode_end
    door = end & (command.door_q >= math.radians(open_target_deg))
    up = end & upright(env, min_pelvis_z_m, max_tilt_deg)
    out = end & ~command.active_hand_in_gap
    return {"end": end, "door": door, "upright": up, "retreat": out,
            "success": door & up & out}


# Observations.

def motion_handle_pose_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference handle pose in the reference anchor frame (3 + 6).

    The door is at the reference angle.
    """
    command = cmd(env)
    pos, ori = subtract_frame_transforms(
        command.anchor_pos_w, command.anchor_quat_w,
        command.ref_handle_pos_w, command.ref_handle_quat_w)
    return torch.cat([pos, rot6(ori)], -1)


def motion_door_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference hinge angle [n, 1], rad."""
    return cmd(env).ref_door_angle[:, None]


def active_hand_onehot(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Active hand (left, right) one-hot [n, 2]."""
    return torch.nn.functional.one_hot(cmd(env).active_hand, 2).float()


def door_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hinge angle [n, 1], rad. Privileged."""
    return cmd(env).door_q[:, None]


def door_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hinge velocity [n, 1], rad/s. Privileged."""
    return cmd(env).door_qd[:, None]


def door_constraint_torque(env: ManagerBasedRlEnv, scale_nm: float,
                           action_name: str = "seal") -> torch.Tensor:
    """Door-dof qfrc_constraint / scale_nm, clipped to [-5, 5]. Critic only.

    Robot contacts are the only contacts on the door (the fridge-door pair is
    excluded), so this is the robot's hinge torque plus the hinge's joint-limit
    and frictionloss constraint torques.
    """
    dof = env.action_manager.get_term(action_name).dof
    torque = env.sim.data.qfrc_constraint[:, dof] / scale_nm
    return torque.clamp(-OBS_CLIP, OBS_CLIP)[:, None]


def handle_pose_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    """handle_grasp site pose in the robot pelvis frame (3 + 6). Privileged."""
    command = cmd(env)
    robot = command.robot.data
    pos, ori = subtract_frame_transforms(
        robot.root_link_pos_w, robot.root_link_quat_w,
        command.handle_pos_w, command.handle_quat_w)
    return torch.cat([pos, rot6(ori)], -1)


def phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    """(clip progress in [0, 1], free-phase flag) [n, 2]."""
    command = cmd(env)
    return torch.stack([command.clip_progress, command.free.float()], -1)


def free_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Free-phase progress in [0, 1] [n, 1]."""
    return cmd(env).free_progress[:, None]


def contact_forces_b(env: ManagerBasedRlEnv, sensor_name: str,
                     body_names: tuple[str, ...] | None,
                     scale_n: float) -> torch.Tensor:
    """Net contact force per primary in the pelvis frame, flattened.

    Divided by scale_n and clipped to [-5, 5].
    """
    force = sensor_forces(env, sensor_name, body_names)
    quat = cmd(env).robot.data.root_link_quat_w
    quat = quat[:, None, :].expand(-1, force.shape[1], -1)
    force_b = quat_apply_inverse(quat, force) / scale_n
    return force_b.clamp(-OBS_CLIP, OBS_CLIP).reshape(force.shape[0], -1)


def fridge_dr_params(env: ManagerBasedRlEnv,
                     action_name: str = "seal") -> torch.Tensor:
    """Fridge DR state [n, 7]. Critic only.

    Columns: seal tau scale, hinge damping scale, door mass scale,
    handle dz [m], placement dx [m], dy [m], dyaw [rad].
    """
    command = cmd(env)
    n = env.num_envs
    seal = env.action_manager.get_term(action_name)
    dof = seal.dof
    fridge = command.fridge
    door = int(fridge.indexing.body_ids[fridge.body_names.index(DOOR_BODY)])
    model = env.sim.model
    damping = (model.dof_damping[:, dof]
               / env.sim.get_default_field("dof_damping")[dof])
    mass = (model.body_mass[:, door]
            / env.sim.get_default_field("body_mass")[door])
    return torch.cat([
        seal.tau_scale[:, None], damping.expand(n)[:, None],
        mass.expand(n)[:, None], command.handle_dz[:, None], command.place,
    ], -1)


# Terminations.

def motion_end(env: ManagerBasedRlEnv,
               command_name: str = "motion") -> torch.Tensor:
    """Last step of clip + free phase."""
    command = cmd(env, command_name)
    command.track()
    return command.at_episode_end


def fall_height(env: ManagerBasedRlEnv, minimum_height: float,
                command_name: str = "motion") -> torch.Tensor:
    """Pelvis height above the env origin below minimum_height."""
    command = cmd(env, command_name)
    command.track()
    z = command.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return z < minimum_height


def fall_orientation(env: ManagerBasedRlEnv, max_rel_tilt_rad: float,
                     abs_proj_grav_z: float,
                     command_name: str = "motion") -> torch.Tensor:
    """Pelvis gravity direction off the reference pelvis's, or a |g_z| backstop.

    Fires if the angle between the robot's and the reference pelvis's gravity
    direction exceeds max_rel_tilt_rad, or projected gravity z exceeds
    abs_proj_grav_z.
    """
    command = cmd(env, command_name)
    assert command.cfg.body_names[0] == "pelvis"
    gravity = command.robot.data.projected_gravity_b
    down = torch.tensor([0.0, 0.0, -1.0], device=gravity.device)
    gravity_ref = quat_apply_inverse(
        command.body_quat_w[:, 0], down.expand_as(gravity))
    angle = torch.acos((gravity * gravity_ref).sum(-1).clamp(-1.0, 1.0))
    return (angle > max_rel_tilt_rad) | (gravity[:, 2] > abs_proj_grav_z)


def clip_bad_anchor_pos_z(env: ManagerBasedRlEnv, command_name: str,
                          threshold: float) -> torch.Tensor:
    """mjlab bad_anchor_pos_z_only, active only while the clip runs."""
    bad = tmdp.bad_anchor_pos_z_only(env, command_name, threshold)
    return bad & cmd(env, command_name).in_clip


def clip_bad_anchor_ori(env: ManagerBasedRlEnv, asset_cfg, command_name: str,
                        threshold: float) -> torch.Tensor:
    """mjlab bad_anchor_ori, active only while the clip runs."""
    bad = tmdp.bad_anchor_ori(env, asset_cfg, command_name, threshold)
    return bad & cmd(env, command_name).in_clip


def clip_bad_body_pos_z(env: ManagerBasedRlEnv, command_name: str,
                        threshold: float,
                        body_names: tuple[str, ...] | None = None,
                        off_after_open_deg: float | None = None
                        ) -> torch.Tensor:
    """mjlab bad_motion_body_pos_z_only while the clip runs.

    Args:
        env: The environment.
        command_name: Motion command name.
        threshold: Body z deviation threshold [m].
        body_names: Bodies checked; None = all command bodies.
        off_after_open_deg: If set, inactive once the episode's max door
            angle reaches this.
    """
    command = cmd(env, command_name)
    active = command.in_clip
    if off_after_open_deg is not None:
        command.track()
        active = active & (command.door_max < math.radians(off_after_open_deg))
    bad = tmdp.bad_motion_body_pos_z_only(
        env, command_name, threshold, body_names)
    return bad & active
