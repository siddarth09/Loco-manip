"""Multi-clip, box-anchored motion command replacing the single-clip one."""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
import yaml

from boxcarry.data import diplo
from boxcarry.tasks.cfg.common import task_yaml
from boxcarry.tasks.motion import MultiClipMotionCommandCfg, deg2rad
from boxcarry.tasks.robot import REPO


def motion_files(subset: str) -> tuple[str, ...]:
    """Motion .npz paths of a split.yaml subset.

    Args:
        subset: split.yaml key, "train" or "eval".

    Returns:
        Absolute paths, in split.yaml order.

    Raises:
        SystemExit: If any motion file is missing.
    """
    y = task_yaml()
    split = yaml.safe_load((REPO / y["clips"]["split_file"]).read_text())
    motions_dir = REPO / split["motions_dir"]
    files = tuple(str(motions_dir / f"{n}.npz") for n in split[subset])
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} motion files missing (first {missing[0]}); "
            "run python -m boxcarry.data.build_dataset")
    return files


def _ranges(d: dict) -> dict[str, tuple[float, float]]:
    return {k: tuple(v) for k, v in d.items()}


def set_motion_command(
    cfg: ManagerBasedRlEnvCfg, y: dict, play: bool, subset: str
) -> None:
    """Installs the multi-clip motion command.

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).
        play: Start at the pre-grasp window start with no carry starts, no reset
            noise, rate 1 and the robustness ranges off.
        subset: split.yaml key of the clips to load.
    """
    mo = y["motion"]
    rb = y["robustness"]
    tracking = cfg.commands["motion"]
    cfg.commands["motion"] = MultiClipMotionCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        motion_files=motion_files(subset),
        anchor_body_name=mo["anchor_body"],
        body_names=tracking.body_names,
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
        pose_range={} if play else _ranges(mo["pose_range"]),
        velocity_range={} if play else _ranges(mo["velocity_range"]),
        joint_position_range=(
            (0.0, 0.0) if play else tuple(mo["joint_position_range"])),
        rate_dev=(
            (0.0, 0.0) if play else tuple(float(v) for v in rb["rate_dev"])),
        robust_box_offset_x=None if play else tuple(rb["box_offset_x_m"]),
        robust_box_offset_y=None if play else tuple(rb["box_offset_y_m"]),
        robust_box_offset_yaw=(
            None if play else deg2rad(tuple(rb["box_offset_yaw_deg"]))),
        robust_box_offset_away=(
            None if play else tuple(rb["box_offset_away_m"])),
    )
