"""Rewards: clip-gated tracking, door/hook, free-phase terms, regularisers."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from fridge.rewards import fridge_rewards as rw
from fridge.tasks.cfg.common import success_params

TRACKING_TERMS = {
    "motion_global_root_pos": rw.clip_root_pos,
    "motion_global_root_ori": rw.clip_root_ori,
    "motion_body_pos": rw.clip_body_pos,
    "motion_body_ori": rw.clip_body_ori,
    "motion_body_lin_vel": rw.clip_body_lin_vel,
    "motion_body_ang_vel": rw.clip_body_ang_vel,
}


def set_rewards(cfg: ManagerBasedRlEnvCfg, task_cfg: dict) -> None:
    """Sets the reward terms from the yaml rewards section, in place."""
    terms = task_cfg["rewards"]
    force_n = float(task_cfg["fridge"]["contact_force_n"])
    open_target = float(task_cfg["fridge"]["open_target_deg"])

    def weight(name: str) -> float:
        return float(terms[name]["weight"])

    def std(name: str) -> float:
        return float(terms[name]["std"])

    def add(name: str, func, **params) -> None:
        cfg.rewards[name] = RewardTermCfg(
            func=func, weight=weight(name), params=params)

    for name, func in TRACKING_TERMS.items():
        add(name, func, command_name="motion", std=std(name))
    cfg.rewards["action_rate_l2"].weight = weight("action_rate_l2")
    cfg.rewards["joint_limit"].weight = weight("joint_limit")
    cfg.rewards["self_collisions"].weight = weight("self_collisions")
    cfg.rewards["self_collisions"].params["force_threshold"] = float(
        terms["self_collisions"]["force_threshold"])

    add("door_angle_tracking", rw.door_angle_tracking,
        std=std("door_angle_tracking"))
    add("hook_progress", rw.hook_progress,
        max_rate=float(terms["hook_progress"]["max_rate"]), force_n=force_n)
    add("hand_out_of_gap", rw.hand_out_of_gap, open_target_deg=open_target)
    add("free_door_contact", rw.free_door_contact, force_n=force_n)
    add("free_posture", rw.free_posture, std=std("free_posture"),
        open_target_deg=open_target)
    add("free_upright", rw.free_upright, std=std("free_upright"),
        open_target_deg=open_target)
    add("door_below_target", rw.door_below_target,
        open_target_deg=open_target)
    add("door_pushed_closed", rw.door_pushed_closed,
        max_rate=float(terms["door_pushed_closed"]["max_rate"]),
        force_n=force_n)
    add("base_stability", rw.base_stability)
    add("energy", rw.energy)
    add("success_bonus", rw.success_bonus, **success_params(task_cfg))
    # Reads termination terms: fall_height and fall_orientation must exist in
    # cfg.terminations.
    add("fall", rw.fall, term_names=("fall_height", "fall_orientation"))
