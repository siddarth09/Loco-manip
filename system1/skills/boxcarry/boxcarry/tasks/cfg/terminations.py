"""Terminations: tracking thresholds from the task YAML plus box-carry terms."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from boxcarry.tasks import mdp

# Terminations that make an episode a failure (motion_end and time_out do not).
FAILURE_TERMS = ("fall_height", "fall_orientation", "box_dropped", "box_lost",
                 "anchor_pos", "anchor_ori", "ee_body_pos")


def set_terminations(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Sets the tracking thresholds and adds the box-carry termination terms."""
    tm = y["terminations"]
    lifted = float(y["box"]["lifted_m"])
    terms = cfg.terminations
    terms["anchor_pos"].params["threshold"] = float(tm["anchor_pos_z"])
    terms["anchor_ori"].params["threshold"] = float(tm["anchor_ori"])
    terms["ee_body_pos"].params["threshold"] = float(tm["ee_body_pos_z"])
    terms["motion_end"] = TerminationTermCfg(func=mdp.motion_end, time_out=True)
    terms["fall_height"] = TerminationTermCfg(
        func=mdp.fall_height,
        params={"minimum_height": float(tm["fall_height_m"])})
    terms["fall_orientation"] = TerminationTermCfg(
        func=mdp.fall_orientation,
        params={"max_rel_tilt_rad": float(tm["fall_rel_tilt_rad"]),
                "abs_proj_grav_z": float(tm["fall_abs_proj_grav_z"])})
    terms["box_lost"] = TerminationTermCfg(
        func=mdp.box_lost, params={"distance_m": float(tm["box_lost_m"])})
    terms["box_dropped"] = TerminationTermCfg(
        func=mdp.BoxDropped,
        params={"drop_m": float(tm["box_dropped_m"]), "lifted_m": lifted})
