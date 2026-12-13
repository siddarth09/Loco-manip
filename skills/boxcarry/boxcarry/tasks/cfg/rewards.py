"""Rewards: tracking weights/stds from YAML, then the box-interaction terms."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from boxcarry.rewards import box_rewards as R
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR

TRACKING_TERMS = ("motion_global_root_pos", "motion_global_root_ori", "motion_body_pos",
                  "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel")


def set_tracking_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    rw = y["rewards"]
    for k in TRACKING_TERMS:
        cfg.rewards[k].weight = float(rw[k]["weight"])
        cfg.rewards[k].params["std"] = float(rw[k]["std"])
    cfg.rewards["action_rate_l2"].weight = float(rw["action_rate_l2"]["weight"])
    cfg.rewards["joint_limit"].weight = float(rw["joint_limit"]["weight"])
    cfg.rewards["self_collisions"].weight = float(rw["self_collisions"]["weight"])
    cfg.rewards["self_collisions"].params["force_threshold"] = float(
        rw["self_collisions"]["force_threshold"])


def add_box_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    rw = y["rewards"]
    lifted = float(y["box"]["lifted_m"])
    sensor = {"sensor_name": BOX_CONTACT_SENSOR, "force_n": float(y["box"]["contact_force_n"])}
    cfg.rewards["box_height_progress"] = RewardTermCfg(
        func=R.box_height_progress, weight=float(rw["box_height_progress"]["weight"]),
        params={"max_rate": float(rw["box_height_progress"]["max_rate"])})
    cfg.rewards["box_target_distance"] = RewardTermCfg(
        func=R.box_target_distance, weight=float(rw["box_target_distance"]["weight"]),
        params={"std": float(rw["box_target_distance"]["std"])})
    cfg.rewards["multi_link_contact"] = RewardTermCfg(
        func=R.multi_link_contact, weight=float(rw["multi_link_contact"]["weight"]),
        params={**sensor, "lifted_m": lifted,
                "min_links": int(rw["multi_link_contact"]["min_links"])})
    cfg.rewards["grip"] = RewardTermCfg(
        func=R.grip, weight=float(rw["grip"]["weight"]),
        params={"sensor_name": BOX_CONTACT_SENSOR, "lifted_m": lifted,
                "force_scale_n": float(rw["grip"]["force_scale_n"])})
    sq = rw["squeeze"]
    cfg.rewards["squeeze"] = RewardTermCfg(
        func=R.squeeze, weight=float(sq["weight"]),
        params={"sensor_name": BOX_CONTACT_SENSOR, "lifted_m": lifted,
                "force_scale_n": float(sq["force_scale_n"]), "xy_std_m": float(sq["xy_std_m"]),
                "tilt_std_rad": float(sq["tilt_std_rad"])})
    cfg.rewards["box_height"] = RewardTermCfg(
        func=R.box_height, weight=float(rw["box_height"]["weight"]),
        params={"full_m": float(rw["box_height"]["full_m"]), "lifted_m": lifted})
    cfg.rewards["box_not_lifted"] = RewardTermCfg(
        func=R.box_not_lifted, weight=float(rw["box_not_lifted"]["weight"]),
        params={"lifted_m": lifted})
    cfg.rewards["base_stability"] = RewardTermCfg(
        func=R.base_stability, weight=float(rw["base_stability"]["weight"]))
    cfg.rewards["energy"] = RewardTermCfg(func=R.energy, weight=float(rw["energy"]["weight"]))
    cfg.rewards["success_bonus"] = RewardTermCfg(
        func=R.success_bonus, weight=float(rw["success_bonus"]["weight"]),
        params={"hold_s": float(rw["success_bonus"]["hold_s"]),
                "tol_m": float(rw["success_bonus"]["tol_m"]), "lifted_m": lifted})
    # Reads termination terms: requires fall_height / fall_orientation in cfg.terminations.
    cfg.rewards["fall"] = RewardTermCfg(
        func=R.fall, weight=float(rw["fall"]["weight"]),
        params={"term_names": ("fall_height", "fall_orientation")})


def set_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    set_tracking_rewards(cfg, y)
    add_box_rewards(cfg, y)
