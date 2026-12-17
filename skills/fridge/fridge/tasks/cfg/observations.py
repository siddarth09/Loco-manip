"""Actor and critic groups: tracking terms + projected gravity + fridge terms.

Terms are appended after the tracking task's; the order defines the
concatenated obs layout and must not change for existing checkpoints.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.utils.noise.noise_cfg import GaussianNoiseCfg

from fridge.tasks import mdp
from fridge.tasks.links import CONTACT_OBS_BODIES


def _fridge_actor_terms(
    noise: dict | None = None,
) -> dict[str, ObservationTermCfg]:
    """Fridge actor terms; noise (yaml observations.noise) applies only when
    the group has enable_corruption."""
    handle_noise = angle_noise = None
    if noise:
        p, r = float(noise["handle_pos_m"]), float(noise["handle_rot6"])
        handle_noise = GaussianNoiseCfg(std=(p, p, p, r, r, r, r, r, r))
        angle_noise = GaussianNoiseCfg(std=float(noise["door_angle_rad"]))
    return {
        "projected_gravity": ObservationTermCfg(func=tmdp.projected_gravity),
        "motion_handle_pose_b": ObservationTermCfg(
            func=mdp.motion_handle_pose_b),
        "motion_door_angle": ObservationTermCfg(func=mdp.motion_door_angle),
        "active_hand": ObservationTermCfg(func=mdp.active_hand_onehot),
        "door_angle": ObservationTermCfg(func=mdp.door_angle,
                                         noise=angle_noise),
        "handle_pose_b": ObservationTermCfg(func=mdp.handle_pose_b,
                                            noise=handle_noise),
        "phase": ObservationTermCfg(func=mdp.phase),
    }


def set_observations(cfg: ManagerBasedRlEnvCfg, task_cfg: dict) -> None:
    """Extends the tracking task's actor and critic groups in place."""
    fridge = task_cfg["fridge"]
    scale = float(fridge["contact_obs_scale_n"])
    contact = {
        "hand_bar_forces": ObservationTermCfg(
            func=mdp.contact_forces_b,
            params={"sensor_name": mdp.HAND_BAR_SENSOR, "body_names": None,
                    "scale_n": scale}),
        "door_contact_forces": ObservationTermCfg(
            func=mdp.contact_forces_b,
            params={"sensor_name": mdp.DOOR_SENSOR,
                    "body_names": CONTACT_OBS_BODIES, "scale_n": scale}),
    }

    actor = dict(cfg.observations["actor"].terms)
    actor.update(_fridge_actor_terms(task_cfg["observations"].get("noise")))
    if bool(task_cfg["observations"]["actor_contact_forces"]):
        actor.update(contact)
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=actor, concatenate_terms=True,
        enable_corruption=cfg.observations["actor"].enable_corruption,
    )

    critic = dict(cfg.observations["critic"].terms)
    critic.update(_fridge_actor_terms())
    critic["free_progress"] = ObservationTermCfg(func=mdp.free_progress)
    critic["door_vel"] = ObservationTermCfg(func=mdp.door_vel)
    critic["door_constraint_torque"] = ObservationTermCfg(
        func=mdp.door_constraint_torque,
        params={"scale_nm": float(fridge["hinge_torque_obs_scale_nm"])})
    critic.update(contact)
    critic["fridge_dr_params"] = ObservationTermCfg(func=mdp.fridge_dr_params)
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=True, enable_corruption=False
    )
