"""Multi-clip fridge motion command (replaces the tracking task's single-clip command)."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from mjlab.envs import ManagerBasedRlEnvCfg

from fridge.tasks.cfg.common import task_yaml
from fridge.tasks.motion import FridgeMotionCommandCfg
from fridge.tasks.robot import REPO


def motion_files(subset: str) -> tuple[str, ...]:
    y = task_yaml()
    split = yaml.safe_load((REPO / y["clips"]["split_file"]).read_text())
    d = REPO / split["motions_dir"]
    files = tuple(str(d / f"{n}.npz") for n in split[subset])
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} motion files missing (first {missing[0]}); "
                         "run fridge.data.retarget + check_retarget (docs/walkthrough.md M0b)")
    return files


def set_motion_command(cfg: ManagerBasedRlEnvCfg, y: dict, nominal: bool, subset: str) -> None:
    """nominal (eval/play): pre-contact starts only, no placement offset, no velocity noise."""
    mo, fr = y["motion"], y["fridge"]
    old = cfg.commands["motion"]
    cfg.commands["motion"] = FridgeMotionCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        motion_files=motion_files(subset),
        anchor_body_name=mo["anchor_body"],
        body_names=old.body_names,
        free_phase_s=float(mo["free_phase_s"]),
        midtask_start_prob=0.0 if nominal else float(mo["midtask_start_prob"]),
        offset_xy_m=0.0 if nominal else float(fr["offset_xy_m"]),
        offset_yaw_rad=0.0 if nominal else math.radians(float(fr["offset_yaw_deg"])),
        reach_m=float(fr["reach_m"]),
        contact_force_n=float(fr["contact_force_n"]),
        gap_y_half_m=float(fr["gap_y_half_m"]),
        velocity_range={} if nominal else {k: tuple(v) for k, v in mo["velocity_range"].items()},
    )
