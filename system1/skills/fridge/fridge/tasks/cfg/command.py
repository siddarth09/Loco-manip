"""Multi-clip fridge motion command; replaces the tracking task's command."""

from __future__ import annotations

import math
from pathlib import Path

import yaml
from mjlab.envs import ManagerBasedRlEnvCfg

from fridge.tasks.cfg.common import task_yaml
from fridge.tasks.motion import FridgeMotionCommandCfg
from fridge.tasks.robot import REPO


def motion_files(subset: str) -> tuple[str, ...]:
    """Motion npz paths of a split.yaml subset (train or eval).

    Raises:
        SystemExit: If any motion file is missing.
    """
    split_file = REPO / task_yaml()["clips"]["split_file"]
    split = yaml.safe_load(split_file.read_text())
    motions_dir = REPO / split["motions_dir"]
    files = tuple(str(motions_dir / f"{name}.npz") for name in split[subset])
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} motion files missing (first {missing[0]}); run "
            "fridge.data.retarget + check_retarget (docs/walkthrough.md M0b)")
    return files


def set_motion_command(cfg: ManagerBasedRlEnvCfg, task_cfg: dict,
                       nominal: bool, subset: str) -> None:
    """Installs FridgeMotionCommandCfg as cfg.commands["motion"].

    Args:
        cfg: Env cfg, modified in place.
        task_cfg: Parsed fridge.yaml.
        nominal: Eval/play: pre-contact starts only, no placement offset, no
            velocity noise.
        subset: split.yaml subset of clips.
    """
    motion, fridge = task_cfg["motion"], task_cfg["fridge"]
    tracking = cfg.commands["motion"]
    if nominal:
        velocity_range = {}
    else:
        velocity_range = {k: tuple(v)
                          for k, v in motion["velocity_range"].items()}
    cfg.commands["motion"] = FridgeMotionCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        motion_files=motion_files(subset),
        anchor_body_name=motion["anchor_body"],
        body_names=tracking.body_names,
        free_phase_s=float(motion["free_phase_s"]),
        midtask_start_prob=(
            0.0 if nominal else float(motion["midtask_start_prob"])),
        offset_xy_m=0.0 if nominal else float(fridge["offset_xy_m"]),
        offset_yaw_rad=(
            0.0 if nominal else math.radians(float(fridge["offset_yaw_deg"]))),
        reach_m=float(fridge["reach_m"]),
        contact_force_n=float(fridge["contact_force_n"]),
        gap_y_half_m=float(fridge["gap_y_half_m"]),
        velocity_range=velocity_range,
    )
