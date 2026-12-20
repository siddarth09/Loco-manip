"""Student obs checks + depth frame dump.

Runs the Fridge-G1-Student-Eval play cfg with the teacher acting.

    python -m student.scripts.check [--num-envs 64]
        [--backend raycast|camera] [--steps 60] [--out DIR]

1. Term list: the student group has no PRIVILEGED_TERMS; prints the layout.
2. Placement invariance: fridge placement offset on (train ranges), no
   velocity noise. At step 0, envs on the same clip differ only in placement,
   so the student vector must be identical within a clip; the teacher's
   motion_anchor_ori_b / handle_pose_b and the depth must not be.
3. PNGs of the newest depth frame at step 0 and at --steps (envs 0..3),
   near = bright.
Exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.tasks.cfg.camera import HEAD_DEPTH
from fridge.tasks.cfg.common import task_yaml
from student import STUDENT_EVAL_TASK
from student.env_cfg import PRIVILEGED_TERMS, student_yaml
from fridge.tasks.mdp import cmd
from student.obs import head_depth_sensor_cfg, hfov_deg
from student.paths import LOG_ROOT
from student.policy import build_teacher

DEFAULT_OUT = LOG_ROOT / "check_student"
STUDENT_SPREAD_MAX = 1e-4  # Placement must not reach the student obs.
TEACHER_SPREAD_MIN = 1e-3  # It must reach the teacher's anchor term.


def term_slices(env: ManagerBasedRlEnv, group: str) -> dict[str, slice]:
    """Term name -> slice of the concatenated obs vector of a group."""
    manager = env.observation_manager
    out, offset = {}, 0
    for name, dim in zip(manager.active_terms[group],
                         manager.group_obs_term_dim[group], strict=True):
        size = int(np.prod(dim))
        out[name] = slice(offset, offset + size)
        offset += size
    return out


def within_clip_spread(x: torch.Tensor, clip: torch.Tensor) -> float:
    """Max |x_i - x_j| over envs i, j on the same clip."""
    spread = 0.0
    for c in clip.unique():
        group = x[clip == c]
        if len(group) > 1:
            spread = max(spread, float((group - group[0]).abs().max()))
    return spread


def save_png(path: Path, frames: torch.Tensor, scale: int = 6) -> None:
    """Writes frames [k, H, W] side by side as a grayscale PNG."""
    import imageio.v2 as imageio

    gray = (1.0 - frames.clamp(0, 1)).cpu().numpy()
    row = np.concatenate(
        [np.pad(f, ((1, 1), (1, 1)), constant_values=1.0) for f in gray], 1)
    img = (np.kron(row, np.ones((scale, scale))) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, img)


def _make_env(num_envs: int, backend: str | None) -> ManagerBasedRlEnv:
    student_cfg, task_cfg = student_yaml(), task_yaml()
    cfg = load_env_cfg(STUDENT_EVAL_TASK, play=True)
    cfg.scene.num_envs = num_envs
    cfg.seed = 7
    command = cfg.commands["motion"]
    command.offset_xy_m = float(task_cfg["fridge"]["offset_xy_m"])
    command.offset_yaw_rad = math.radians(
        float(task_cfg["fridge"]["offset_yaw_deg"]))
    if backend:
        depth = student_cfg["depth"]
        sensors = tuple(s for s in cfg.scene.sensors if s.name != HEAD_DEPTH)
        cfg.scene.sensors = sensors + (head_depth_sensor_cfg(
            backend, int(depth["width"]), int(depth["height"]),
            float(depth["max_m"])),)
        cfg.observations["depth"].terms["depth"].params["backend"] = backend
    return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def main() -> None:
    """Runs the student observation checks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--backend", choices=("raycast", "camera"))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    student_cfg = student_yaml()
    backend = args.backend or student_cfg["depth"]["backend"]

    env = _make_env(args.num_envs, args.backend)
    agent = load_rl_cfg(student_cfg["teacher"]["task"])
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    obs, _ = vec_env.reset()
    teacher = build_teacher(obs, student_cfg["teacher"]["checkpoint"], agent,
                            vec_env.num_actions, "cuda:0")

    student_terms = list(env.observation_manager.active_terms["student"])
    leak = sorted(set(student_terms) & set(PRIVILEGED_TERMS))
    student_slices = term_slices(env, "student")
    actor_slices = term_slices(env, "actor")
    command = cmd(env)
    clip = command.clip
    depth_cfg = student_cfg["depth"]

    def actor_spread(term: str) -> float:
        return within_clip_spread(obs["actor"][:, actor_slices[term]], clip)

    spread = {
        "student_all": within_clip_spread(obs["student"], clip),
        **{f"student/{k}": within_clip_spread(obs["student"][:, s], clip)
           for k, s in student_slices.items()},
        "teacher/motion_anchor_ori_b": actor_spread("motion_anchor_ori_b"),
        "teacher/handle_pose_b": actor_spread("handle_pose_b"),
        "depth": within_clip_spread(obs["depth"].flatten(1), clip),
    }
    result = {
        "backend": backend,
        "student_terms": {k: s.stop - s.start
                          for k, s in student_slices.items()},
        "student_dim": int(obs["student"].shape[-1]),
        "depth_shape": list(obs["depth"].shape[1:]),
        "depth_hfov_deg": hfov_deg(int(depth_cfg["width"]),
                                   int(depth_cfg["height"])),
        "privileged_terms_checked": list(PRIVILEGED_TERMS),
        "privileged_in_student": leak,
        "clips_with_2plus_envs": int(sum(int((clip == u).sum() > 1)
                                         for u in clip.unique())),
        "placement_xy_m_max": float(
            torch.norm(command.place[:, :2], dim=-1).max()),
        "placement_yaw_deg_max": float(
            torch.rad2deg(command.place[:, 2].abs().max())),
        "within_clip_spread_step0": spread,
    }
    depth = obs["depth"]
    result["depth_step0"] = {
        "min": float(depth.min()), "max": float(depth.max()),
        "mean": float(depth.mean()),
        "frac_far": float((depth >= 0.999).float().mean())}
    save_png(args.out / f"depth_{backend}_step0.png", depth[:4, 0])
    with torch.no_grad():
        for _ in range(args.steps):
            obs, *_ = vec_env.step(teacher(obs))
    save_png(args.out / f"depth_{backend}_step{args.steps}.png",
             obs["depth"][:4, 0])
    if obs["depth"].shape[1] > 1:
        result["frame_stack_newest_vs_prev_mean_abs"] = float(
            (obs["depth"][:, 0] - obs["depth"][:, 1]).abs().mean())
    result["pass"] = (not leak
                      and spread["student_all"] < STUDENT_SPREAD_MAX
                      and spread["teacher/motion_anchor_ori_b"]
                      > TEACHER_SPREAD_MIN)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"check_student_{backend}.json").write_text(
        json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    vec_env.close()
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
