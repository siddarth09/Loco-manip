"""Terminations: clip-gated tracking deviation, falls, clip + free-phase end."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from fridge.tasks import mdp


def set_terminations(cfg: ManagerBasedRlEnvCfg, task_cfg: dict) -> None:
    """Replaces cfg.terminations; keeps the tracking task's time_out."""
    terms = task_cfg["terminations"]
    tracking = cfg.terminations
    cfg.terminations = {
        "time_out": tracking["time_out"],
        "motion_end": TerminationTermCfg(func=mdp.motion_end, time_out=True),
        "fall_height": TerminationTermCfg(
            func=mdp.fall_height,
            params={"minimum_height": float(terms["fall_height_m"])}),
        "fall_orientation": TerminationTermCfg(
            func=mdp.fall_orientation,
            params={"max_rel_tilt_rad": float(terms["fall_rel_tilt_rad"]),
                    "abs_proj_grav_z": float(terms["fall_abs_proj_grav_z"])}),
        "anchor_pos": TerminationTermCfg(
            func=mdp.clip_bad_anchor_pos_z,
            params={"command_name": "motion",
                    "threshold": float(terms["anchor_pos_z"])}),
        "anchor_ori": TerminationTermCfg(
            func=mdp.clip_bad_anchor_ori,
            params={**tracking["anchor_ori"].params,
                    "threshold": float(terms["anchor_ori"])}),
        "ee_body_pos": TerminationTermCfg(
            func=mdp.clip_bad_body_pos_z,
            params={**tracking["ee_body_pos"].params,
                    "threshold": float(terms["ee_body_pos_z"]),
                    "off_after_open_deg":
                        terms.get("ee_body_pos_off_after_open_deg")}),
    }
