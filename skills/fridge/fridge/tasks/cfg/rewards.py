"""Rewards: clip-gated tracking terms, door/hook terms, free-phase terms, regularisers."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from fridge.rewards import fridge_rewards as R
from fridge.tasks.cfg.common import success_params

TRACKING_TERMS = {
    "motion_global_root_pos": R.clip_root_pos,
    "motion_global_root_ori": R.clip_root_ori,
    "motion_body_pos": R.clip_body_pos,
    "motion_body_ori": R.clip_body_ori,
    "motion_body_lin_vel": R.clip_body_lin_vel,
    "motion_body_ang_vel": R.clip_body_ang_vel,
}


def set_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    rw = y["rewards"]
    fn = float(y["fridge"]["contact_force_n"])
    w = lambda k: float(rw[k]["weight"])  # noqa: E731
    for k, f in TRACKING_TERMS.items():
        cfg.rewards[k] = RewardTermCfg(
            func=f, weight=w(k), params={"command_name": "motion", "std": float(rw[k]["std"])})
    cfg.rewards["action_rate_l2"].weight = w("action_rate_l2")
    cfg.rewards["joint_limit"].weight = w("joint_limit")
    cfg.rewards["self_collisions"].weight = w("self_collisions")
    cfg.rewards["self_collisions"].params["force_threshold"] = float(
        rw["self_collisions"]["force_threshold"])

    def add(name, func, **params):
        cfg.rewards[name] = RewardTermCfg(func=func, weight=w(name), params=params)

    add("door_angle_tracking", R.door_angle_tracking, std=float(rw["door_angle_tracking"]["std"]))
    add("hook_progress", R.hook_progress, max_rate=float(rw["hook_progress"]["max_rate"]), force_n=fn)
    ot = float(y["fridge"]["open_target_deg"])
    add("hand_out_of_gap", R.hand_out_of_gap, open_target_deg=ot)
    add("free_door_contact", R.free_door_contact, force_n=fn)
    add("free_posture", R.free_posture, std=float(rw["free_posture"]["std"]), open_target_deg=ot)
    add("free_upright", R.free_upright, std=float(rw["free_upright"]["std"]), open_target_deg=ot)
    add("door_below_target", R.door_below_target,
        open_target_deg=float(y["fridge"]["open_target_deg"]))
    add("door_pushed_closed", R.door_pushed_closed,
        max_rate=float(rw["door_pushed_closed"]["max_rate"]), force_n=fn)
    add("base_stability", R.base_stability)
    add("energy", R.energy)
    add("success_bonus", R.success_bonus, **success_params(y))
    # Reads termination terms: requires fall_height / fall_orientation in cfg.terminations.
    add("fall", R.fall, term_names=("fall_height", "fall_orientation"))
