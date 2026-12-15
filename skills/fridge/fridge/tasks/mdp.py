"""Fridge state helpers, observation and termination terms.

Metrics: fridge/tasks/metrics.py. Rewards: fridge/rewards/fridge_rewards.py.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms

from fridge.tasks.motion import FridgeMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

HAND_BAR_SENSOR = "hand_bar_contact"
DOOR_SENSOR = "door_contact"


def cmd(env: ManagerBasedRlEnv, name: str = "motion") -> FridgeMotionCommand:
    return cast(FridgeMotionCommand, env.command_manager.get_term(name))


def _rot6(q: torch.Tensor) -> torch.Tensor:
    return matrix_from_quat(q)[..., :2].reshape(q.shape[0], -1)


# Contacts. Sensor netforce = force of the primary on the secondary (box-carry convention).

def sensor_forces(env: ManagerBasedRlEnv, sensor_name: str,
                  body_names: tuple[str, ...] | None = None) -> torch.Tensor:
    s: ContactSensor = env.scene[sensor_name]
    f = s.data.force
    assert f is not None
    if body_names is None:
        return f
    names = [n.split("/")[-1] for n in s.primary_names]
    return f[:, [names.index(b) for b in body_names]]


def active_hand_bar_force(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Net force of the active hand capsule body on the handle bar [n, 3], world frame."""
    f = sensor_forces(env, HAND_BAR_SENSOR)   # primaries: HAND_LINKS order (left, right)
    c = cmd(env)
    return f[torch.arange(env.num_envs, device=env.device), c.active_hand]


def active_hand_bar_contact(env: ManagerBasedRlEnv, force_n: float = 1.0) -> torch.Tensor:
    return torch.norm(active_hand_bar_force(env), dim=-1) > force_n


def door_contact_any(env: ManagerBasedRlEnv, force_n: float = 1.0) -> torch.Tensor:
    """Any robot collision body with net door (panel + handle) force above force_n."""
    return (torch.norm(sensor_forces(env, DOOR_SENSOR), dim=-1) > force_n).any(-1)


# Success.

def upright(env: ManagerBasedRlEnv, min_pelvis_z_m: float, max_tilt_deg: float) -> torch.Tensor:
    c = cmd(env)
    z = c.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    gz = c.robot.data.projected_gravity_b[:, 2]
    return (z > min_pelvis_z_m) & (gz < -math.cos(math.radians(max_tilt_deg)))


def success_components(
    env: ManagerBasedRlEnv, open_target_deg: float, min_pelvis_z_m: float, max_tilt_deg: float,
) -> dict[str, torch.Tensor]:
    """At the last step of the episode: door >= target, upright, active hand out of the gap."""
    c = cmd(env)
    end = c.at_episode_end
    door = end & (c.door_q >= math.radians(open_target_deg))
    up = end & upright(env, min_pelvis_z_m, max_tilt_deg)
    out = end & ~c.active_hand_in_gap
    return {"end": end, "door": door, "upright": up, "retreat": out, "success": door & up & out}


# Observations.

def motion_handle_pose_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference handle pose (door at the reference angle) in the reference anchor frame (3 + 6)."""
    c = cmd(env)
    pos, ori = subtract_frame_transforms(
        c.anchor_pos_w, c.anchor_quat_w, c.ref_handle_pos_w, c.ref_handle_quat_w)
    return torch.cat([pos, _rot6(ori)], -1)


def motion_door_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).ref_door_angle[:, None]


def active_hand_onehot(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.nn.functional.one_hot(cmd(env).active_hand, 2).float()


def door_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hinge angle, rad. Privileged."""
    return cmd(env).door_q[:, None]


def door_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).door_qd[:, None]


def door_constraint_torque(env: ManagerBasedRlEnv, scale_nm: float, action_name: str = "seal") -> torch.Tensor:
    """qfrc_constraint on the door dof / scale_nm, clipped to [-5, 5] (critic only).

    Robot contacts are the only contacts on the door (fridge-door pair excluded), so this is the
    robot's hinge torque plus the hinge's joint-limit and frictionloss constraint torques.
    """
    dof = env.action_manager.get_term(action_name).dof
    return (env.sim.data.qfrc_constraint[:, dof] / scale_nm).clamp(-5.0, 5.0)[:, None]


def handle_pose_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    """handle_grasp site pose in the robot pelvis frame (3 + 6). Privileged."""
    c = cmd(env)
    r = c.robot.data
    pos, ori = subtract_frame_transforms(
        r.root_link_pos_w, r.root_link_quat_w, c.handle_pos_w, c.handle_quat_w)
    return torch.cat([pos, _rot6(ori)], -1)


def phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    """(clip progress in [0, 1], free-phase flag)."""
    c = cmd(env)
    return torch.stack([c.clip_progress, c.free.float()], -1)


def free_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).free_progress[:, None]


def contact_forces_b(env: ManagerBasedRlEnv, sensor_name: str, body_names: tuple[str, ...] | None,
                     scale_n: float) -> torch.Tensor:
    """Net contact forces per primary, pelvis frame, / scale_n, clipped to [-5, 5]."""
    f = sensor_forces(env, sensor_name, body_names)
    q = cmd(env).robot.data.root_link_quat_w
    qb = q[:, None, :].expand(-1, f.shape[1], -1)
    return (quat_apply_inverse(qb, f) / scale_n).clamp(-5.0, 5.0).reshape(f.shape[0], -1)


def fridge_dr_params(env: ManagerBasedRlEnv, action_name: str = "seal") -> torch.Tensor:
    """(seal tau scale, hinge damping scale, door mass scale, handle dz [m], dx, dy, dyaw)."""
    c = cmd(env)
    n = env.num_envs
    seal = env.action_manager.get_term(action_name)
    dof = seal.dof
    bid = int(c.fridge.indexing.body_ids[c.fridge.body_names.index("door")])
    damp = env.sim.model.dof_damping[:, dof] / env.sim.get_default_field("dof_damping")[dof]
    mass = env.sim.model.body_mass[:, bid] / env.sim.get_default_field("body_mass")[bid]
    return torch.cat([
        seal.tau_scale[:, None], damp.expand(n)[:, None], mass.expand(n)[:, None],
        c.handle_dz[:, None], c.place,
    ], -1)


# Terminations.

def motion_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    c.track()
    return c.at_episode_end


def fall_height(env: ManagerBasedRlEnv, minimum_height: float, command_name: str = "motion") -> torch.Tensor:
    c = cmd(env, command_name)
    c.track()
    z = c.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return z < minimum_height


def fall_orientation(env: ManagerBasedRlEnv, max_rel_tilt_rad: float, abs_proj_grav_z: float,
                     command_name: str = "motion") -> torch.Tensor:
    """Pelvis gravity direction > max_rel_tilt_rad from the reference pelvis's, or |g_z| backstop."""
    c = cmd(env, command_name)
    assert c.cfg.body_names[0] == "pelvis"
    g = c.robot.data.projected_gravity_b
    down = torch.tensor([0.0, 0.0, -1.0], device=g.device).expand_as(g)
    g_ref = quat_apply_inverse(c.body_quat_w[:, 0], down)
    ang = torch.acos((g * g_ref).sum(-1).clamp(-1.0, 1.0))
    return (ang > max_rel_tilt_rad) | (g[:, 2] > abs_proj_grav_z)


def clip_bad_anchor_pos_z(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
    return tmdp.bad_anchor_pos_z_only(env, command_name, threshold) & cmd(env, command_name).in_clip


def clip_bad_anchor_ori(env: ManagerBasedRlEnv, asset_cfg, command_name: str, threshold: float) -> torch.Tensor:
    return tmdp.bad_anchor_ori(env, asset_cfg, command_name, threshold) & cmd(env, command_name).in_clip


def clip_bad_body_pos_z(env: ManagerBasedRlEnv, command_name: str, threshold: float,
                        body_names: tuple[str, ...] | None = None,
                        off_after_open_deg: float | None = None) -> torch.Tensor:
    c = cmd(env, command_name)
    active = c.in_clip
    if off_after_open_deg is not None:
        c.track()
        active = active & (c.door_max < math.radians(off_after_open_deg))
    return tmdp.bad_motion_body_pos_z_only(env, command_name, threshold, body_names) & active
