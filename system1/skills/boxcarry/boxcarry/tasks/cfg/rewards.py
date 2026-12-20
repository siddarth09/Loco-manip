"""Rewards: tracking weights and stds from the task YAML, then box terms."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.reward_manager import RewardTermCfg

from boxcarry.rewards import box_rewards
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR

TRACKING_TERMS = (
    "motion_global_root_pos", "motion_global_root_ori", "motion_body_pos",
    "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel",
)


def set_tracking_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Sets the tracking and regularization terms' weights from the YAML."""
    rw = y["rewards"]
    for k in TRACKING_TERMS:
        cfg.rewards[k].weight = float(rw[k]["weight"])
        cfg.rewards[k].params["std"] = float(rw[k]["std"])
    cfg.rewards["action_rate_l2"].weight = float(rw["action_rate_l2"]["weight"])
    joint_acc = float(rw.get("joint_acc_l2", {}).get("weight", 0.0))
    if joint_acc != 0.0:
        cfg.rewards["joint_acc_l2"] = RewardTermCfg(
            func=mdp.joint_acc_l2, weight=joint_acc)
    cfg.rewards["joint_limit"].weight = float(rw["joint_limit"]["weight"])
    self_coll = cfg.rewards["self_collisions"]
    self_coll.weight = float(rw["self_collisions"]["weight"])
    self_coll.params["force_threshold"] = float(
        rw["self_collisions"]["force_threshold"])


def add_box_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Adds the box-interaction reward terms."""
    rw = y["rewards"]
    lifted = float(y["box"]["lifted_m"])
    force_n = float(y["box"]["contact_force_n"])

    def weight(term: str) -> float:
        return float(rw[term]["weight"])

    cfg.rewards["box_height_progress"] = RewardTermCfg(
        func=box_rewards.BoxHeightProgress,
        weight=weight("box_height_progress"),
        params={"max_rate": float(rw["box_height_progress"]["max_rate"])})
    cfg.rewards["box_target_distance"] = RewardTermCfg(
        func=box_rewards.box_target_distance,
        weight=weight("box_target_distance"),
        params={"std": float(rw["box_target_distance"]["std"])})
    cfg.rewards["multi_link_contact"] = RewardTermCfg(
        func=box_rewards.multi_link_contact,
        weight=weight("multi_link_contact"),
        params={"sensor_name": BOX_CONTACT_SENSOR, "force_n": force_n,
                "lifted_m": lifted,
                "min_links": int(rw["multi_link_contact"]["min_links"]),
                "ref_gated": bool(
                    rw["multi_link_contact"].get("ref_gated", False))})
    cfg.rewards["grip"] = RewardTermCfg(
        func=box_rewards.grip, weight=weight("grip"),
        params={"sensor_name": BOX_CONTACT_SENSOR, "lifted_m": lifted,
                "force_scale_n": float(rw["grip"]["force_scale_n"]),
                "ref_gated": bool(rw["grip"].get("ref_gated", False))})
    sq = rw["squeeze"]
    cfg.rewards["squeeze"] = RewardTermCfg(
        func=box_rewards.squeeze, weight=weight("squeeze"),
        params={"sensor_name": BOX_CONTACT_SENSOR, "lifted_m": lifted,
                "force_scale_n": float(sq["force_scale_n"]),
                "xy_std_m": float(sq["xy_std_m"]),
                "tilt_std_rad": float(sq["tilt_std_rad"])})
    cfg.rewards["box_height"] = RewardTermCfg(
        func=box_rewards.box_height, weight=weight("box_height"),
        params={"full_m": float(rw["box_height"]["full_m"]),
                "lifted_m": lifted})
    cfg.rewards["box_not_lifted"] = RewardTermCfg(
        func=box_rewards.box_not_lifted, weight=weight("box_not_lifted"),
        params={"lifted_m": lifted})
    cfg.rewards["base_stability"] = RewardTermCfg(
        func=box_rewards.base_stability, weight=weight("base_stability"))
    cfg.rewards["energy"] = RewardTermCfg(
        func=box_rewards.energy, weight=weight("energy"))
    sb = rw["success_bonus"]
    cfg.rewards["success_bonus"] = RewardTermCfg(
        func=box_rewards.SuccessBonus, weight=weight("success_bonus"),
        params={"hold_s": float(sb["hold_s"]), "tol_m": float(sb["tol_m"]),
                "lifted_m": lifted})
    if "box_placed" in rw:
        bp = rw["box_placed"]
        cfg.rewards["box_placed"] = RewardTermCfg(
            func=box_rewards.BoxPlaced, weight=weight("box_placed"),
            params={"lifted_m": lifted,
                    "low_z_max_m": float(bp["low_z_max_m"]),
                    "xy_std_m": float(bp["xy_std_m"])})
    # Reads termination terms, so fall_height and fall_orientation must exist.
    cfg.rewards["fall"] = RewardTermCfg(
        func=box_rewards.fall, weight=weight("fall"),
        params={"term_names": ("fall_height", "fall_orientation")})


def set_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Sets the tracking weights and adds the box reward terms."""
    set_tracking_rewards(cfg, y)
    add_box_rewards(cfg, y)
