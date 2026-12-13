"""Actor and critic observation groups: tracking terms + projected gravity + fridge terms.

Terms are appended after the tracking task's; the order defines the concatenated obs layout
and must not change for existing checkpoints.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.tracking import mdp as tmdp

from fridge.tasks import mdp as M
from fridge.tasks.links import CONTACT_OBS_BODIES


def _fridge_actor_terms() -> dict[str, ObservationTermCfg]:
    return {
        "projected_gravity": ObservationTermCfg(func=tmdp.projected_gravity),
        "motion_handle_pose_b": ObservationTermCfg(func=M.motion_handle_pose_b),
        "motion_door_angle": ObservationTermCfg(func=M.motion_door_angle),
        "active_hand": ObservationTermCfg(func=M.active_hand_onehot),
        "door_angle": ObservationTermCfg(func=M.door_angle),
        "handle_pose_b": ObservationTermCfg(func=M.handle_pose_b),
        "phase": ObservationTermCfg(func=M.phase),
    }


def set_observations(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    scale = float(y["fridge"]["contact_obs_scale_n"])
    contact = {
        "hand_bar_forces": ObservationTermCfg(
            func=M.contact_forces_b,
            params={"sensor_name": M.HAND_BAR_SENSOR, "body_names": None, "scale_n": scale}),
        "door_contact_forces": ObservationTermCfg(
            func=M.contact_forces_b,
            params={"sensor_name": M.DOOR_SENSOR, "body_names": CONTACT_OBS_BODIES, "scale_n": scale}),
    }

    actor = dict(cfg.observations["actor"].terms)
    actor.update(_fridge_actor_terms())
    if bool(y["observations"]["actor_contact_forces"]):
        actor.update(contact)
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=actor, concatenate_terms=True,
        enable_corruption=cfg.observations["actor"].enable_corruption,
    )

    critic = dict(cfg.observations["critic"].terms)
    critic.update(_fridge_actor_terms())
    critic["free_progress"] = ObservationTermCfg(func=M.free_progress)
    critic["door_vel"] = ObservationTermCfg(func=M.door_vel)
    critic["door_constraint_torque"] = ObservationTermCfg(
        func=M.door_constraint_torque,
        params={"scale_nm": float(y["fridge"]["hinge_torque_obs_scale_nm"])})
    critic.update(contact)
    critic["fridge_dr_params"] = ObservationTermCfg(func=M.fridge_dr_params)
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=True, enable_corruption=False
    )
