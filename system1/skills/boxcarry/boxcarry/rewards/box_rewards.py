"""Box-carry reward terms, each logged as Episode_Reward/<term key>.

The carry target is the reference box pose at the current frame, anchored to
the box by the motion command. DiPLO clips pick up, carry and put down, so the
target moves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse
import torch

from boxcarry.tasks.mdp import (
    box_lifted,
    box_low_z,
    box_off_floor,
    box_pos_error,
    box_squeeze_forces,
    box_tilt_to_ref,
    box_xy_error,
    cmd,
    nonhand_contact_count,
    ref_box_low_z,
    ref_grasp_phase,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


class BoxHeightProgress(ManagerTermBase):
    """d/dt of -|z_box - z_ref|, clipped to +-max_rate; 0 on the first step."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(
            env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.fresh[env_ids if env_ids is not None else slice(None)] = True

    def __call__(self, env: ManagerBasedRlEnv, max_rate: float) -> torch.Tensor:
        command = cmd(env)
        box_z = command.box.data.root_link_pos_w[:, 2]
        phi = -(box_z - command.box_ref_pos_w[:, 2]).abs()
        rate = ((phi - self.prev) / env.step_dt).clamp(-max_rate, max_rate)
        rate = torch.where(self.fresh, torch.zeros_like(rate), rate)
        self.prev = phi
        self.fresh[:] = False
        return rate


def box_target_distance(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    """exp(-|p_box - p_ref|^2 / std^2)."""
    command = cmd(env)
    err = command.box.data.root_link_pos_w - command.box_ref_pos_w
    err_sq = torch.sum(torch.square(err), -1)
    return torch.exp(-err_sq / std**2)


def _ref_gate(
    env: ManagerBasedRlEnv, lifted_m: float, ref_gated: bool
) -> torch.Tensor:
    """[z_low_ref > lifted_m] if ref_gated, else 1."""
    if not ref_gated:
        return torch.ones(env.num_envs, device=env.device)
    return (ref_box_low_z(env) > lifted_m).float()


def multi_link_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_n: float,
    lifted_m: float,
    min_links: int,
    ref_gated: bool = False,
) -> torch.Tensor:
    """1 while at least min_links non-hand links touch a lifted box.

    ref_gated: only while the reference box lowest corner is above lifted_m.
    """
    count = nonhand_contact_count(env, sensor_name, force_n)
    held = ((count >= min_links) & box_lifted(env, lifted_m)).float()
    return held * _ref_gate(env, lifted_m, ref_gated)


def _squeeze_gain(
    env: ManagerBasedRlEnv, sensor_name: str, force_scale_n: float
) -> torch.Tensor:
    """tanh(c_L / s) * tanh(c_R / s) of the arms' inward box forces."""
    c_left, c_right = box_squeeze_forces(env, sensor_name)
    scale = force_scale_n
    return torch.tanh(c_left / scale) * torch.tanh(c_right / scale)


def grip(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    lifted_m: float,
    force_scale_n: float,
    ref_gated: bool = False,
) -> torch.Tensor:
    """Box off the floor * tanh(c_L / s) * tanh(c_R / s).

    ref_gated: only while the reference box lowest corner is above lifted_m.
    """
    gain = _squeeze_gain(env, sensor_name, force_scale_n)
    off = box_off_floor(env, lifted_m).float()
    return gain * off * _ref_gate(env, lifted_m, ref_gated)


def squeeze(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    lifted_m: float,
    force_scale_n: float,
    xy_std_m: float,
    tilt_std_rad: float,
) -> torch.Tensor:
    """Grasp-phase squeeze shaped by box pose error; not gated on lifting.

    gate * tanh(c_L/s) * tanh(c_R/s) * exp(-(e_xy/xy_std)^2)
        * exp(-(tilt/tilt_std)^2)

    gate: reference robot-box contact or reference box lifted (0 in the
    pre-grasp window). c_L, c_R: bilateral_compression of the two arms' box
    forces. e_xy: horizontal box error. tilt: angle between the box and
    reference box z axes.
    """
    gain = _squeeze_gain(env, sensor_name, force_scale_n)
    k_xy = torch.exp(-torch.square(box_xy_error(env) / xy_std_m))
    k_tilt = torch.exp(-torch.square(box_tilt_to_ref(env) / tilt_std_rad))
    return gain * k_xy * k_tilt * ref_grasp_phase(env, lifted_m).float()


def box_height(
    env: ManagerBasedRlEnv, full_m: float, lifted_m: float
) -> torch.Tensor:
    """[z_low_ref > lifted_m] * clip(z_low / full_m, 0, 1).

    z_low is the lowest box corner height.
    """
    ref_lifted = ref_box_low_z(env) > lifted_m
    return (box_low_z(env) / full_m).clamp(0.0, 1.0) * ref_lifted.float()


def box_not_lifted(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    """[z_low_ref > lifted_m] * clip((z_low_ref - z_low) / z_low_ref, 0, 1).

    1 means the box is still on the floor while the reference has lifted it.
    """
    z_ref = ref_box_low_z(env)
    ref_lifted = z_ref > lifted_m
    deficit = (z_ref - box_low_z(env)) / z_ref.clamp_min(lifted_m)
    deficit = deficit.clamp(0.0, 1.0)
    return deficit * ref_lifted.float()


def base_stability(env: ManagerBasedRlEnv) -> torch.Tensor:
    """|pelvis ang vel xy|^2 + |pelvis projected gravity xy - reference's|^2."""
    command = cmd(env)
    data = command.robot.data
    grav_ref = quat_apply_inverse(command.body_quat_w[:, 0], data.gravity_vec_w)
    ang_vel = torch.sum(torch.square(data.root_link_ang_vel_b[:, :2]), -1)
    tilt = torch.sum(
        torch.square(data.projected_gravity_b[:, :2] - grav_ref[:, :2]), -1
    )
    return ang_vel + tilt


def energy(env: ManagerBasedRlEnv) -> torch.Tensor:
    """sum_j |tau_j * qdot_j| over robot joints (actuator torque), W."""
    data = cmd(env).robot.data
    return torch.sum(torch.abs(data.qfrc_actuator * data.joint_vel), -1)


class SuccessBonus(ManagerTermBase):
    """1 once the box is lifted and within tol_m of the reference for hold_s.

    Fires at most once per episode. `succeeded` latches it; the success
    metrics, the robustness curriculum and the evals read it.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.count = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device)
        self.succeeded = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        ids = env_ids if env_ids is not None else slice(None)
        self.count[ids] = 0
        self.succeeded[ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        hold_s: float,
        tol_m: float,
        lifted_m: float,
    ) -> torch.Tensor:
        held = box_lifted(env, lifted_m) & (box_pos_error(env) < tol_m)
        self.count = torch.where(
            held, self.count + 1, torch.zeros_like(self.count))
        hold_steps = max(1, round(hold_s / env.step_dt))
        fire = (self.count == hold_steps) & ~self.succeeded
        self.succeeded |= fire
        return fire.float()


class BoxPlaced(ManagerTermBase):
    """Box resting near the reference box in the reference put-down phase.

    put-down phase: the reference box lowest corner was above lifted_m
    earlier this episode and is below it now. Paid only if the simulated box
    lowest corner was above lifted_m earlier this episode, so an episode that
    never lifts the box earns nothing.

    [phase] * [box lifted before] * [z_low < low_z_max_m]
        * exp(-|p_box,xy - p_ref,xy|^2 / xy_std_m^2)
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.ref_was_lifted = torch.zeros(n, dtype=torch.bool, device=dev)
        self.box_was_lifted = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        ids = env_ids if env_ids is not None else slice(None)
        self.ref_was_lifted[ids] = False
        self.box_was_lifted[ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        lifted_m: float,
        low_z_max_m: float,
        xy_std_m: float,
    ) -> torch.Tensor:
        ref_up = ref_box_low_z(env) > lifted_m
        phase = self.ref_was_lifted & ~ref_up
        earned = phase & self.box_was_lifted & (box_low_z(env) < low_z_max_m)
        self.ref_was_lifted |= ref_up
        self.box_was_lifted |= box_off_floor(env, lifted_m)
        k_xy = torch.exp(-torch.square(box_xy_error(env) / xy_std_m))
        return earned.float() * k_xy


def fall(env: ManagerBasedRlEnv, term_names: tuple[str, ...]) -> torch.Tensor:
    """1 if any of the termination terms term_names fired this step."""
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in term_names:
        out |= env.termination_manager.get_term(name)
    return out.float()
