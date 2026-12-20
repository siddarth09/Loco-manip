"""Actor and critic observation groups: tracking terms plus box terms.

Terms are appended after the tracking task's; the order defines the
concatenated observation layout and must not change for existing checkpoints.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.tasks.tracking import mdp as tracking_mdp

from boxcarry.tasks import mdp
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR, robustness_enabled
from boxcarry.tasks.links import CONTACT_OBS_BODIES


def set_observations(
    cfg: ManagerBasedRlEnvCfg, y: dict, play: bool = False
) -> None:
    """Appends projected gravity and the box terms to the actor and critic.

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).
        play: Use the clean box_pose_b for the actor (evals add corruption in
            evals/core/corruption.py). In training the actor gets
            box_pose_b_noisy with std robustness.box_pose_noise * L, delayed
            by up to L * robustness.box_pose_delay_max_s when that is > 0.
            With robustness.enabled false the actor gets the clean box_pose_b.
    """
    contact_obs = ObservationTermCfg(
        func=mdp.box_contact_forces_b,
        params={"sensor_name": BOX_CONTACT_SENSOR,
                "body_names": CONTACT_OBS_BODIES,
                "scale_n": float(y["box"]["contact_obs_scale_n"])},
    )

    actor = dict(cfg.observations["actor"].terms)
    actor["projected_gravity"] = ObservationTermCfg(
        func=tracking_mdp.projected_gravity)
    actor["motion_box_pose_b"] = ObservationTermCfg(func=mdp.motion_box_pose_b)
    noise = y["robustness"]["box_pose_noise"]
    if play or not robustness_enabled(y):
        actor["box_pose_b"] = ObservationTermCfg(func=mdp.box_pose_b)
    else:
        noise_params = {"pos_std_m": float(noise["pos_m"]),
                        "rot6_std": float(noise["rot6"])}
        delay_steps = round(float(y["robustness"].get("box_pose_delay_max_s", 0.0))
                            / (cfg.sim.mujoco.timestep * cfg.decimation))
        if delay_steps > 0:
            actor["box_pose_b"] = ObservationTermCfg(
                func=mdp.BoxPoseDelayed,
                params={**noise_params, "max_delay_steps": delay_steps})
        else:
            actor["box_pose_b"] = ObservationTermCfg(
                func=mdp.box_pose_b_noisy, params=noise_params)
    if bool(y["observations"]["actor_contact_forces"]):
        actor["box_contact_forces"] = contact_obs
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=actor, concatenate_terms=True,
        enable_corruption=cfg.observations["actor"].enable_corruption,
    )

    critic = dict(cfg.observations["critic"].terms)
    critic["projected_gravity"] = ObservationTermCfg(
        func=tracking_mdp.projected_gravity)
    critic["motion_box_pose_b"] = ObservationTermCfg(func=mdp.motion_box_pose_b)
    critic["box_pose_b"] = ObservationTermCfg(func=mdp.box_pose_b)
    critic["box_vel_b"] = ObservationTermCfg(func=mdp.box_vel_b)
    critic["box_contact_forces"] = contact_obs
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=True, enable_corruption=False
    )
