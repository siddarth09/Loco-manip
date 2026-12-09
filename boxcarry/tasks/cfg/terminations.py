"""Terminations: tracking thresholds from YAML, then the box-carry terms."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from boxcarry.tasks import mdp as M


def set_terminations(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    tm = y["terminations"]
    lifted = float(y["box"]["lifted_m"])
    cfg.terminations["anchor_pos"].params["threshold"] = float(tm["anchor_pos_z"])
    cfg.terminations["anchor_ori"].params["threshold"] = float(tm["anchor_ori"])
    cfg.terminations["ee_body_pos"].params["threshold"] = float(tm["ee_body_pos_z"])
    cfg.terminations["motion_end"] = TerminationTermCfg(func=M.motion_end, time_out=True)
    cfg.terminations["fall_height"] = TerminationTermCfg(
        func=M.fall_height, params={"minimum_height": float(tm["fall_height_m"])})
    cfg.terminations["fall_orientation"] = TerminationTermCfg(
        func=M.fall_orientation,
        params={"max_rel_tilt_rad": float(tm["fall_rel_tilt_rad"]),
                "abs_proj_grav_z": float(tm["fall_abs_proj_grav_z"])})
    cfg.terminations["box_lost"] = TerminationTermCfg(
        func=M.box_lost, params={"distance_m": float(tm["box_lost_m"])})
    cfg.terminations["box_dropped"] = TerminationTermCfg(
        func=M.box_dropped, params={"drop_m": float(tm["box_dropped_m"]), "lifted_m": lifted})
