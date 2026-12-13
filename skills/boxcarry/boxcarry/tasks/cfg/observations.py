"""Actor and critic observation groups: tracking terms + projected gravity + box terms.

Terms are appended after the tracking task's; the order defines the concatenated obs layout
and must not change for existing checkpoints.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.tracking import mdp as tmdp

from boxcarry.tasks import mdp as M
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR
from boxcarry.tasks.links import CONTACT_OBS_BODIES


def set_observations(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    contact_obs = ObservationTermCfg(
        func=M.box_contact_forces_b,
        params={"sensor_name": BOX_CONTACT_SENSOR, "body_names": CONTACT_OBS_BODIES,
                "scale_n": float(y["box"]["contact_obs_scale_n"])},
    )

    actor = dict(cfg.observations["actor"].terms)
    actor["projected_gravity"] = ObservationTermCfg(func=tmdp.projected_gravity)
    actor["motion_box_pose_b"] = ObservationTermCfg(func=M.motion_box_pose_b)
    actor["box_pose_b"] = ObservationTermCfg(func=M.box_pose_b)
    if bool(y["observations"]["actor_contact_forces"]):
        actor["box_contact_forces"] = contact_obs
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=actor, concatenate_terms=True,
        enable_corruption=cfg.observations["actor"].enable_corruption,
    )

    critic = dict(cfg.observations["critic"].terms)
    critic["projected_gravity"] = ObservationTermCfg(func=tmdp.projected_gravity)
    critic["motion_box_pose_b"] = ObservationTermCfg(func=M.motion_box_pose_b)
    critic["box_pose_b"] = ObservationTermCfg(func=M.box_pose_b)
    critic["box_vel_b"] = ObservationTermCfg(func=M.box_vel_b)
    critic["box_contact_forces"] = contact_obs
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=True, enable_corruption=False
    )
