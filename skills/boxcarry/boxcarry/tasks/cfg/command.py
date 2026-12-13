"""Multi-clip, box-anchored motion command (replaces the tracking task's single-clip command)."""

from __future__ import annotations

from pathlib import Path

import yaml

from mjlab.envs import ManagerBasedRlEnvCfg

from boxcarry.data import diplo
from boxcarry.tasks.cfg.common import task_yaml
from boxcarry.tasks.motion import MultiClipMotionCommandCfg, deg2rad
from boxcarry.tasks.robot import REPO


def motion_files(subset: str) -> tuple[str, ...]:
    y = task_yaml()
    split = yaml.safe_load((REPO / y["clips"]["split_file"]).read_text())
    d = REPO / split["motions_dir"]
    files = tuple(str(d / f"{n}.npz") for n in split[subset])
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} motion files missing (first {missing[0]}); "
                         "run python -m boxcarry.data.build_dataset")
    return files


def set_motion_command(cfg: ManagerBasedRlEnvCfg, y: dict, play: bool, subset: str) -> None:
    """Play: start at the pre-grasp window start, no carry starts, no reset noise."""
    mo = y["motion"]
    old = cfg.commands["motion"]
    cfg.commands["motion"] = MultiClipMotionCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        motion_files=motion_files(subset),
        anchor_body_name=mo["anchor_body"],
        body_names=old.body_names,
        box_half_extents=tuple(diplo.box_half_extents()),
        sampling_mode="start" if play else "random",
        start_frame_zero_prob=float(mo["start_frame_zero_prob"]),
        min_remaining_frames=int(mo["min_remaining_frames"]),
        drop_clips_without_pregrasp=bool(mo["drop_clips_without_pregrasp"]),
        carry_start_prob=0.0 if play else float(mo["carry_start_prob"]),
        carry_min_lift_m=float(mo["carry_min_lift_m"]),
        box_offset_x=tuple(mo["box_offset_x_m"]),
        box_offset_y=tuple(mo["box_offset_y_m"]),
        box_offset_yaw=deg2rad(tuple(mo["box_offset_yaw_deg"])),
        offset_clearance_margin=float(mo["offset_clearance_margin_m"]),
        box_offset_away=tuple(mo["box_offset_away_m"]),
        rest_tol_m=float(mo["rest_tol_m"]),
        pose_range={} if play else {k: tuple(v) for k, v in mo["pose_range"].items()},
        velocity_range={} if play else {k: tuple(v) for k, v in mo["velocity_range"].items()},
        joint_position_range=(0.0, 0.0) if play else tuple(mo["joint_position_range"]),
    )
