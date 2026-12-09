"""Box-carry reward terms (CLAUDE.md §6). Each is a separate RewardTermCfg -> Episode_Reward/<name>.

Target ("carry target") = the reference box pose at the current frame, anchored to the box
by the motion command; DiPLO clips pick up, carry and put down, so the target moves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse

from boxcarry.tasks.mdp import (
    box_lifted,
    box_low_z,
    box_tilt_to_ref,
    box_xy_error,
    cmd,
    nonhand_contact_count,
    ref_box_lifted,
    ref_box_low_z,
    ref_grasp_phase,
    box_off_floor,
    box_squeeze_forces,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


class box_height_progress(ManagerTermBase):
    """d/dt of phi = -|z_box - z_ref|, clipped to +-max_rate. 0 on the first step of an episode."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.fresh[env_ids if env_ids is not None else slice(None)] = True

    def __call__(self, env: ManagerBasedRlEnv, max_rate: float) -> torch.Tensor:
        c = cmd(env)
        phi = -(c.box.data.root_link_pos_w[:, 2] - c.box_ref_pos_w[:, 2]).abs()
        r = ((phi - self.prev) / env.step_dt).clamp(-max_rate, max_rate)
        r = torch.where(self.fresh, torch.zeros_like(r), r)
        self.prev = phi
        self.fresh[:] = False
        return r


def box_target_distance(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    c = cmd(env)
    e = torch.sum(torch.square(c.box.data.root_link_pos_w - c.box_ref_pos_w), -1)
    return torch.exp(-e / std**2)


def multi_link_contact(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float, lifted_m: float, min_links: int
) -> torch.Tensor:
    n = nonhand_contact_count(env, sensor_name, force_n)
    return ((n >= min_links) & box_lifted(env, lifted_m)).float()


def grip(env: ManagerBasedRlEnv, sensor_name: str, lifted_m: float, force_scale_n: float) -> torch.Tensor:
    """Box off the floor * tanh(c_L / s) * tanh(c_R / s); c = bilateral_compression of the arm-link forces."""
    cl, cr = box_squeeze_forces(env, sensor_name)
    g = torch.tanh(cl / force_scale_n) * torch.tanh(cr / force_scale_n)
    return g * box_off_floor(env, lifted_m).float()


def squeeze(
    env: ManagerBasedRlEnv, sensor_name: str, lifted_m: float, force_scale_n: float,
    xy_std_m: float, tilt_std_rad: float,
) -> torch.Tensor:
    """Reference grasp phase * tanh(c_L/s) * tanh(c_R/s) * exp(-(e_xy/xy_std)^2) * exp(-(tilt/tilt_std)^2).

    Not gated on the box being lifted. Grasp phase = reference robot-box contact or reference box
    lifted (0 in the pre-grasp window). c_L, c_R = bilateral_compression of the two arms' box
    forces (horizontal, opposing). e_xy = horizontal box - reference box error; tilt = angle
    between box and reference box z axes.
    """
    cl, cr = box_squeeze_forces(env, sensor_name)
    g = torch.tanh(cl / force_scale_n) * torch.tanh(cr / force_scale_n)
    k_xy = torch.exp(-torch.square(box_xy_error(env) / xy_std_m))
    k_tilt = torch.exp(-torch.square(box_tilt_to_ref(env) / tilt_std_rad))
    return g * k_xy * k_tilt * ref_grasp_phase(env, lifted_m).float()


def box_height(env: ManagerBasedRlEnv, full_m: float, lifted_m: float) -> torch.Tensor:
    """[z_low_ref > lifted_m] * clip(z_low / full_m, 0, 1); z_low = lowest box corner height."""
    on = ref_box_low_z(env) > lifted_m
    return (box_low_z(env) / full_m).clamp(0.0, 1.0) * on.float()


def box_not_lifted(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    """[z_low_ref > lifted_m] * clip((z_low_ref - z_low) / z_low_ref, 0, 1); 1 = box on the floor."""
    zr = ref_box_low_z(env)
    on = zr > lifted_m
    d = ((zr - box_low_z(env)) / zr.clamp_min(lifted_m)).clamp(0.0, 1.0)
    return d * on.float()


def base_stability(env: ManagerBasedRlEnv) -> torch.Tensor:
    """|pelvis ang vel xy|^2 + |pelvis projected gravity xy - reference's|^2."""
    c = cmd(env)
    d = c.robot.data
    g_ref = quat_apply_inverse(c.body_quat_w[:, 0], d.gravity_vec_w)
    w = torch.sum(torch.square(d.root_link_ang_vel_b[:, :2]), -1)
    tilt = torch.sum(torch.square(d.projected_gravity_b[:, :2] - g_ref[:, :2]), -1)
    return w + tilt


def energy(env: ManagerBasedRlEnv) -> torch.Tensor:
    """sum_j |tau_j * qdot_j| over robot joints, actuator torque."""
    d = cmd(env).robot.data
    return torch.sum(torch.abs(d.qfrc_actuator * d.joint_vel), -1)


class success_bonus(ManagerTermBase):
    """1 once per episode: first step the box has been lifted and within tol_m of the reference for hold_s."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        ids = env_ids if env_ids is not None else slice(None)
        self.count[ids] = 0
        self.succeeded[ids] = False

    def __call__(
        self, env: ManagerBasedRlEnv, hold_s: float, tol_m: float, lifted_m: float
    ) -> torch.Tensor:
        c = cmd(env)
        err = torch.norm(c.box.data.root_link_pos_w - c.box_ref_pos_w, dim=-1)
        held = box_lifted(env, lifted_m) & (err < tol_m)
        self.count = torch.where(held, self.count + 1, torch.zeros_like(self.count))
        n = max(1, round(hold_s / env.step_dt))
        fire = (self.count == n) & ~self.succeeded
        self.succeeded |= fire
        return fire.float()


def fall(env: ManagerBasedRlEnv, term_names: tuple[str, ...]) -> torch.Tensor:
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for t in term_names:
        out |= env.termination_manager.get_term(t)
    return out.float()
