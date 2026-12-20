"""Fridge-G1-Student env cfg: teacher env cfg + head depth + student groups.

Groups:
  actor: teacher obs, clean (corruption off); DAgger labels come from the
    noise-free teacher.
  student: proprio + reference terms with no fridge state; train-time noise
    as the teacher's actor.
  depth: HeadDepth frame stack [n, K, H, W].
The critic group is dropped (no value function in distillation).
"""

from __future__ import annotations

from functools import cache

import yaml
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)

from fridge.tasks.env_cfg import fridge_env_cfg
from student import obs as student_obs
from student.paths import CONFIG_DIR

STUDENT_YAML = CONFIG_DIR / "student.yaml"

# Teacher actor terms copied unchanged into the student group (proprio +
# clip-only reference). The odom anchor term, if enabled, follows "command".
SHARED_TERMS = ("command", "base_ang_vel", "joint_pos", "joint_vel", "actions",
                "projected_gravity", "motion_door_angle", "active_hand",
                "phase")
# Teacher actor / critic terms the student must never contain.
PRIVILEGED_TERMS = ("handle_pose_b", "door_angle", "door_vel",
                    "door_constraint_torque", "hand_bar_forces",
                    "door_contact_forces", "fridge_dr_params",
                    "free_progress", "motion_anchor_pos_b",
                    "motion_anchor_ori_b", "motion_handle_pose_b",
                    "base_lin_vel", "body_pos", "body_ori")


@cache
def student_yaml() -> dict:
    """Returns student/config/student.yaml, parsed once."""
    return yaml.safe_load(STUDENT_YAML.read_text())


def depth_params(student_cfg: dict, nominal: bool) -> dict:
    """HeadDepth params from the student.yaml depth section.

    Args:
        student_cfg: Parsed student.yaml.
        nominal: Eval/play: no depth noise or dropout.
    """
    depth = student_cfg["depth"]
    return {
        "backend": depth["backend"],
        "width": int(depth["width"]),
        "height": int(depth["height"]),
        "min_m": float(depth["min_m"]),
        "max_m": float(depth["max_m"]),
        "frames": int(depth["frames"]),
        "noise_std_m": 0.0 if nominal else float(depth["noise_std_m"]),
        "dropout_prob": 0.0 if nominal else float(depth["dropout_prob"]),
        "ablation": None,
    }


def _anchor_terms(anchor: str) -> dict[str, ObservationTermCfg]:
    if anchor == "odom":
        return {"motion_anchor_ori_odom": ObservationTermCfg(
            func=student_obs.motion_anchor_ori_odom)}
    if anchor == "none":
        return {}
    raise ValueError(f"reference.anchor {anchor!r}")


def set_student(cfg: ManagerBasedRlEnvCfg, student_cfg: dict,
                nominal: bool) -> None:
    """Adds the depth sensor and the student/depth groups, drops the critic.

    Args:
        cfg: Teacher env cfg, modified in place.
        student_cfg: Parsed student.yaml.
        nominal: Eval/play: no student obs noise, no depth noise/dropout.
    """
    depth = student_cfg["depth"]
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (
        student_obs.head_depth_sensor_cfg(
            depth["backend"], int(depth["width"]), int(depth["height"]),
            float(depth["max_m"])),)

    actor = cfg.observations["actor"]
    terms: dict[str, ObservationTermCfg] = {}
    for name in SHARED_TERMS:
        terms[name] = actor.terms[name]
        if name == "command":
            terms.update(_anchor_terms(student_cfg["reference"]["anchor"]))
    terms["motion_handle_pose_nominal"] = ObservationTermCfg(
        func=student_obs.motion_handle_pose_nominal)
    leak = set(terms) & set(PRIVILEGED_TERMS)
    assert not leak, leak

    cfg.observations["student"] = ObservationGroupCfg(
        terms=terms, concatenate_terms=True,
        enable_corruption=actor.enable_corruption and not nominal)
    cfg.observations["depth"] = ObservationGroupCfg(
        terms={"depth": ObservationTermCfg(
            func=student_obs.HeadDepth,
            params=depth_params(student_cfg, nominal))},
        concatenate_terms=True, concatenate_dim=0, enable_corruption=False)
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=dict(actor.terms), concatenate_terms=True,
        enable_corruption=False)
    cfg.observations.pop("critic", None)


def fridge_student_env_cfg(subset: str | None = None, nominal: bool = False,
                           play: bool = False) -> ManagerBasedRlEnvCfg:
    """Student env cfg; arguments as fridge_env_cfg."""
    cfg = fridge_env_cfg(subset=subset, nominal=nominal, play=play)
    set_student(cfg, student_yaml(), nominal or play)
    return cfg
