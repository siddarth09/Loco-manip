"""Two-skill student checks on the Eval play cfgs, teachers acting.

    python -m student.scripts.check_multi [--num-envs 32] [--steps 300]
        [--out DIR]

1. Layout: the student group has the same terms, term dims and width in
   both skills (= STUDENT_TERMS); student, depth and skill groups have equal
   shapes; depth is [frames, H, W]; the skill one-hot matches the skill.
2. Leak: no MULTI_PRIVILEGED_TERMS name or privileged function in the student
   group or its skill slot.
3. Placement invariance at step 0: object placement randomised (fridge: train
   offset ranges; box carry: the play cfg's box offsets). Envs on the same
   clip must have identical student vectors; the teacher's object pose terms
   must differ.
4. Action space: joint order, action scale/offset, actuator gain/bias params
   and clip_actions are equal across skills.
5. Router: TeacherRouter on the merged obs vs each original teacher actor on
   its own env's obs, every step for --steps steps (max |diff|).
Depth PNGs (envs 0..3, newest frame) at a few steps per skill. Exit code 1 if
a check fails.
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

from boxcarry.tasks.mdp import cmd as box_cmd
from fridge.tasks.cfg.common import task_yaml as fridge_task_yaml
from fridge.tasks.mdp import cmd as fridge_cmd
from student.multi import EVAL_TASKS
from student.multi.env_cfg import (
    SLOT_TERM,
    STUDENT_TERMS,
    check_no_leak,
    multi_yaml,
)
from student.multi.teacher import TeacherRouter
from student.multi.vec_env import MultiSkillVecEnv
from student.paths import LOG_ROOT
from student.policy import build_teacher
from student.scripts.check import save_png, term_slices, within_clip_spread
from student.scripts.distill_multi import ROUTER_CLASS, runner_cfg

DEFAULT_OUT = LOG_ROOT / "check_multi_student"
STUDENT_SPREAD_MAX = 1e-4
TEACHER_SPREAD_MIN = 1e-3
ROUTER_DIFF_MAX = 1e-5
PNG_STEPS = (0, 100, 200, 300)
# Teacher actor terms that carry the true object placement.
PLACEMENT_TERMS = {"fridge": ("motion_anchor_ori_b", "handle_pose_b"),
                   "boxcarry": ("motion_anchor_ori_b", "box_pose_b")}


def make_env(skill: str, num_envs: int, seed: int) -> ManagerBasedRlEnv:
    """Eval play env of a skill, events off (as the eval adapters).

    Fridge gets the train placement offsets; box carry keeps the play cfg's
    box offsets.
    """
    cfg = load_env_cfg(EVAL_TASKS[skill], play=True)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.events = {}
    if skill == "fridge":
        fridge = fridge_task_yaml()["fridge"]
        command = cfg.commands["motion"]
        command.offset_xy_m = float(fridge["offset_xy_m"])
        command.offset_yaw_rad = math.radians(float(fridge["offset_yaw_deg"]))
    return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def layout(env: ManagerBasedRlEnv) -> dict:
    """Student term names and flattened dims."""
    manager = env.observation_manager
    return {name: int(np.prod(dim)) for name, dim in zip(
        manager.active_terms["student"], manager.group_obs_term_dim["student"],
        strict=True)}


def action_space(env: ManagerBasedRlEnv) -> dict[str, np.ndarray]:
    """Arrays that define the meaning of an action."""
    term = env.action_manager.get_term("joint_pos")
    model = env.sim.mj_model
    return {"joint_names": np.array(env.scene["robot"].joint_names),
            "scale": term._scale.detach().cpu().numpy().reshape(-1),
            "offset": term._offset.detach().cpu().numpy().reshape(-1),
            "actuator_gainprm": model.actuator_gainprm.copy(),
            "actuator_biasprm": model.actuator_biasprm.copy(),
            "actuator_forcerange": model.actuator_forcerange.copy()}


def placement_spread(skill: str, env: ManagerBasedRlEnv, obs) -> dict:
    """Within-clip spreads at step 0 (see module doc, check 3)."""
    command = fridge_cmd(env) if skill == "fridge" else box_cmd(env)
    clip = command.clip
    student_slices = term_slices(env, "student")
    actor_slices = term_slices(env, "actor")
    out = {"student_all": within_clip_spread(obs["student"], clip),
           **{f"student/{k}": within_clip_spread(obs["student"][:, s], clip)
              for k, s in student_slices.items()},
           "depth": within_clip_spread(obs["depth"].flatten(1), clip),
           "clips_with_2plus_envs": int(sum(int((clip == u).sum() > 1)
                                            for u in clip.unique()))}
    for term in PLACEMENT_TERMS[skill]:
        out[f"teacher/{term}"] = within_clip_spread(
            obs["actor"][:, actor_slices[term]], clip)
    return out


def main() -> None:
    """Runs the two-skill student observation checks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=32, help="per skill")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    multi_cfg = multi_yaml()
    skills = list(multi_cfg["skills"])
    result: dict = {"skills": skills}
    ok = True

    agents = {s: load_rl_cfg(multi_cfg["teachers"][s]["task"])
              for s in skills}
    clip_actions = {s: a.clip_actions for s, a in agents.items()}
    wrapped = {s: RslRlVecEnvWrapper(make_env(s, args.num_envs, 7 + k),
                                     clip_actions=clip_actions[s])
               for k, s in enumerate(skills)}
    envs = {s: w.unwrapped for s, w in wrapped.items()}
    singles = {s: w.get_observations() for s, w in wrapped.items()}

    # 1. Layout.
    layouts = {s: layout(e) for s, e in envs.items()}
    shapes = {s: {g: list(o[g].shape[1:]) for g in ("student", "depth",
                                                     "skill")}
              for s, o in singles.items()}
    depth = multi_cfg["depth"]
    depth_shape = [int(depth["frames"]), int(depth["height"]),
                   int(depth["width"])]
    onehot_ok = all(
        bool((singles[s]["skill"].argmax(-1) == k).all())
        and bool((singles[s]["skill"].sum(-1) == 1).all())
        for k, s in enumerate(skills))
    result["layout"] = {
        "student_terms": layouts[skills[0]], "shapes": shapes,
        "terms_equal": all(list(l) == list(STUDENT_TERMS)
                           and l == layouts[skills[0]]
                           for l in layouts.values()),
        "shapes_equal": all(v == shapes[skills[0]] for v in shapes.values()),
        "depth_shape_ok": all(v["depth"] == depth_shape
                              for v in shapes.values()),
        "skill_onehot_ok": onehot_ok}
    ok &= all(v for k, v in result["layout"].items() if k.endswith("_ok")
              or k.endswith("_equal"))

    # 2. Leak.
    leaks = {}
    for skill, env in envs.items():
        terms = env.cfg.observations["student"].terms
        try:
            check_no_leak(terms)
            leaks[skill] = []
        except AssertionError as e:
            leaks[skill] = e.args[0]
        leaks[f"{skill}_slot"] = list(terms[SLOT_TERM].params["terms"])
    result["leak"] = leaks
    ok &= not any(leaks[s] for s in skills)

    # 3. Placement invariance.
    result["placement"] = {}
    for skill, env in envs.items():
        spread = placement_spread(skill, env, singles[skill])
        result["placement"][skill] = spread
        ok &= spread["student_all"] < STUDENT_SPREAD_MAX
        ok &= all(spread[f"teacher/{t}"] > TEACHER_SPREAD_MIN
                  for t in PLACEMENT_TERMS[skill])

    # 4. Action space.
    spaces = {s: action_space(e) for s, e in envs.items()}
    ref = spaces[skills[0]]
    result["action_space"] = {
        "num_actions": {s: w.num_actions for s, w in wrapped.items()},
        "clip_actions": clip_actions,
        **{k: all(np.array_equal(spaces[s][k], ref[k]) for s in skills)
           for k in ref}}
    ok &= all(v for k, v in result["action_space"].items()
              if isinstance(v, bool))
    ok &= len(set(clip_actions.values())) == 1
    ok &= len(set(result["action_space"]["num_actions"].values())) == 1

    # 5. Router vs original teachers.
    vec_env = MultiSkillVecEnv(wrapped)
    cfg = runner_cfg(multi_cfg, vec_env, "check", "tensorboard")
    assert cfg["teacher"].pop("class_name") == ROUTER_CLASS
    obs = vec_env.get_observations()
    router = TeacherRouter(obs, cfg["obs_groups"], "teacher",
                           vec_env.num_actions, **cfg["teacher"])
    originals = {s: build_teacher(singles[s],
                                  multi_cfg["teachers"][s]["checkpoint"],
                                  agents[s], vec_env.num_actions, "cuda:0")
                 for s in skills}
    max_diff = {s: 0.0 for s in skills}
    action_abs = {s: 0.0 for s in skills}
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for step in range(args.steps + 1):
            actions = router(obs)
            for skill in skills:
                rows = vec_env.skill_slice(skill)
                single = wrapped[skill].get_observations()
                ref_a = originals[skill](single)
                max_diff[skill] = max(max_diff[skill], float(
                    (actions[rows] - ref_a).abs().max()))
                action_abs[skill] = max(action_abs[skill],
                                        float(ref_a.abs().max()))
                if step in PNG_STEPS:
                    save_png(args.out / f"depth_{skill}_step{step}.png",
                             obs["depth"][rows][:4, 0])
            if step < args.steps:
                obs, *_ = vec_env.step(actions)
    result["router"] = {"steps": args.steps, "max_abs_diff": max_diff,
                        "max_abs_action": action_abs,
                        "teacher_obs_dims": vec_env.actor_dims,
                        "teacher_group_dim": vec_env.teacher_dim,
                        "router_cfg": {s: {k: v for k, v in t.items()
                                           if k != "distribution_cfg"}
                                       for s, t in cfg["teacher"]["teachers"]
                                       .items()}}
    ok &= all(d < ROUTER_DIFF_MAX for d in max_diff.values())

    result["pass"] = bool(ok)
    (args.out / "check_multi.json").write_text(
        json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
    vec_env.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
