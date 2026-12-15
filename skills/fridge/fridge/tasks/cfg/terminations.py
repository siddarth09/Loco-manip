"""Terminations: clip-gated tracking deviation, falls, episode end after clip + free phase."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from fridge.tasks import mdp as M


def set_terminations(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    tm = y["terminations"]
    old = cfg.terminations
    cfg.terminations = {
        "time_out": old["time_out"],
        "motion_end": TerminationTermCfg(func=M.motion_end, time_out=True),
        "fall_height": TerminationTermCfg(
            func=M.fall_height, params={"minimum_height": float(tm["fall_height_m"])}),
        "fall_orientation": TerminationTermCfg(
            func=M.fall_orientation,
            params={"max_rel_tilt_rad": float(tm["fall_rel_tilt_rad"]),
                    "abs_proj_grav_z": float(tm["fall_abs_proj_grav_z"])}),
        "anchor_pos": TerminationTermCfg(
            func=M.clip_bad_anchor_pos_z,
            params={"command_name": "motion", "threshold": float(tm["anchor_pos_z"])}),
        "anchor_ori": TerminationTermCfg(
            func=M.clip_bad_anchor_ori,
            params={**old["anchor_ori"].params, "threshold": float(tm["anchor_ori"])}),
        "ee_body_pos": TerminationTermCfg(
            func=M.clip_bad_body_pos_z,
            params={**old["ee_body_pos"].params, "threshold": float(tm["ee_body_pos_z"]),
                    "off_after_open_deg": tm.get("ee_body_pos_off_after_open_deg")}),
    }
