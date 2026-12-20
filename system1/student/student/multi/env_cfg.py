"""Env cfgs of the two-skill depth student: teacher cfg + head depth + groups.

Groups (identical names and shapes in both skills except "actor"):
  student: shared proprio + reference terms, skill one-hot, skill reference
    slot zero-padded to skill_slot_dim; train-time noise as the teacher actor.
  depth: HeadDepth frame stack [n, K, H, W].
  skill: skill one-hot [n, num_skills]; read by the teacher router only.
  actor: the skill teacher's actor group, clean (no corruption, no box-pose
    noise or delay); its width differs per skill.
  aux: privileged object state zero-padded to aux.dim, aux-loss target only
    (present when student_multi.yaml has an aux section).
The critic group is dropped.
"""

from __future__ import annotations

from functools import cache

import yaml
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)

from boxcarry.tasks import mdp as box_mdp
from boxcarry.tasks.env_cfg import boxcarry_env_cfg
from fridge.tasks import mdp as fridge_mdp
from fridge.tasks.env_cfg import fridge_env_cfg
from student import obs as student_obs
from student.env_cfg import PRIVILEGED_TERMS, depth_params
from student.multi import obs as multi_obs
from student.paths import CONFIG_DIR

MULTI_YAML = CONFIG_DIR / "student_multi.yaml"

# Teacher actor terms copied unchanged into the student group, in order. The
# odom anchor term follows "command".
COMMON_TERMS = ("command", "base_ang_vel", "joint_pos", "joint_vel",
                "actions", "projected_gravity")
ANCHOR_TERM = "motion_anchor_ori_odom"
SKILL_TERM = "skill"
SLOT_TERM = "skill_ref"
STUDENT_TERMS = (COMMON_TERMS[0], ANCHOR_TERM, *COMMON_TERMS[1:], SKILL_TERM,
                 SLOT_TERM)
# Teacher actor / critic terms of either skill the student must never contain.
MULTI_PRIVILEGED_TERMS = PRIVILEGED_TERMS + (
    "box_pose_b", "box_pose_b_noisy", "box_vel_b", "box_contact_forces",
    "box_contact_forces_b")
PRIVILEGED_FUNCS = (
    box_mdp.box_pose_b, box_mdp.box_pose_b_noisy, box_mdp.BoxPoseDelayed,
    box_mdp.box_vel_b, box_mdp.box_contact_forces_b, fridge_mdp.handle_pose_b,
    fridge_mdp.door_angle, fridge_mdp.door_vel, fridge_mdp.contact_forces_b,
    fridge_mdp.motion_handle_pose_b)


@cache
def multi_yaml() -> dict:
    """Returns student/config/student_multi.yaml, parsed once."""
    return yaml.safe_load(MULTI_YAML.read_text())


def slot_terms(skill: str) -> dict[str, multi_obs.ObsFunc]:
    """Skill reference slot components, in slot order.

    Args:
        skill: "fridge" or "boxcarry".

    Raises:
        ValueError: For an unknown skill.
    """
    if skill == "fridge":
        return {"motion_handle_pose_nominal":
                student_obs.motion_handle_pose_nominal,
                "motion_door_angle": fridge_mdp.motion_door_angle,
                "active_hand": fridge_mdp.active_hand_onehot,
                "phase": fridge_mdp.phase}
    if skill == "boxcarry":
        return {"motion_box_pose_b": box_mdp.motion_box_pose_b}
    raise ValueError(f"skill {skill!r}")


AUX_GROUP = "aux"


def aux_terms(skill: str) -> dict[str, multi_obs.ObsFunc]:
    """Privileged aux-loss targets of a skill, in slot order (never inputs).

    Raises:
        ValueError: For an unknown skill.
    """
    if skill == "fridge":
        return {"handle_pose_b": fridge_mdp.handle_pose_b,
                "door_angle": fridge_mdp.door_angle}
    if skill == "boxcarry":
        return {"box_pose_b": box_mdp.box_pose_b}
    raise ValueError(f"skill {skill!r}")


def anchor_term(skill: str) -> ObservationTermCfg:
    """Odom anchor term (reference placed by the start frame S) of a skill."""
    func = (student_obs.motion_anchor_ori_odom if skill == "fridge"
            else multi_obs.box_motion_anchor_ori_odom)
    return ObservationTermCfg(func=func)


def check_no_leak(terms: dict[str, ObservationTermCfg]) -> None:
    """Asserts no privileged term name or function is in the student terms.

    Raises:
        AssertionError: On a leak, listing the offending names.
    """
    names = set(terms)
    funcs = [t.func for t in terms.values()]
    slot = terms[SLOT_TERM].params["terms"]
    names |= set(slot)
    funcs += list(slot.values())
    leak = sorted(names & set(MULTI_PRIVILEGED_TERMS))
    leak += [getattr(f, "__name__", str(f)) for f in funcs
             if f in PRIVILEGED_FUNCS]
    assert not leak, leak


def set_multi_student(cfg: ManagerBasedRlEnvCfg, skill: str, multi_cfg: dict,
                      nominal: bool) -> None:
    """Adds the depth sensor and the student/depth/skill groups.

    Args:
        cfg: Teacher env cfg, modified in place.
        skill: "fridge" or "boxcarry".
        multi_cfg: Parsed student_multi.yaml.
        nominal: Eval/play: no student obs noise, no depth noise/dropout.
    """
    assert multi_cfg["reference"]["anchor"] == "odom", multi_cfg["reference"]
    skills = list(multi_cfg["skills"])
    depth = multi_cfg["depth"]
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (
        student_obs.head_depth_sensor_cfg(
            depth["backend"], int(depth["width"]), int(depth["height"]),
            float(depth["max_m"])),)

    actor = cfg.observations["actor"]
    skill_term = ObservationTermCfg(
        func=multi_obs.skill_onehot,
        params={"index": skills.index(skill), "num_skills": len(skills)})
    terms: dict[str, ObservationTermCfg] = {}
    for name in COMMON_TERMS:
        terms[name] = actor.terms[name]
        if name == "command":
            terms[ANCHOR_TERM] = anchor_term(skill)
    terms[SKILL_TERM] = skill_term
    terms[SLOT_TERM] = ObservationTermCfg(
        func=multi_obs.padded_concat,
        params={"terms": slot_terms(skill),
                "dim": int(multi_cfg["skill_slot_dim"])})
    assert tuple(terms) == STUDENT_TERMS, tuple(terms)
    check_no_leak(terms)

    teacher_terms = dict(actor.terms)
    if skill == "boxcarry":
        teacher_terms["box_pose_b"] = ObservationTermCfg(
            func=box_mdp.box_pose_b)

    cfg.observations["student"] = ObservationGroupCfg(
        terms=terms, concatenate_terms=True,
        enable_corruption=actor.enable_corruption and not nominal)
    cfg.observations["depth"] = ObservationGroupCfg(
        terms={"depth": ObservationTermCfg(
            func=student_obs.HeadDepth,
            params=depth_params(multi_cfg, nominal))},
        concatenate_terms=True, concatenate_dim=0, enable_corruption=False)
    cfg.observations["skill"] = ObservationGroupCfg(
        terms={"skill": skill_term}, concatenate_terms=True,
        enable_corruption=False)
    cfg.observations["actor"] = ObservationGroupCfg(
        terms=teacher_terms, concatenate_terms=True, enable_corruption=False)
    if multi_cfg.get("aux"):
        cfg.observations[AUX_GROUP] = ObservationGroupCfg(
            terms={"aux": ObservationTermCfg(
                func=multi_obs.padded_concat,
                params={"terms": aux_terms(skill),
                        "dim": int(multi_cfg["aux"]["dim"])})},
            concatenate_terms=True, enable_corruption=False)
    cfg.observations.pop("critic", None)


def fridge_multi_env_cfg(subset: str | None = None, nominal: bool = False,
                         play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fridge env cfg of the two-skill student; arguments as fridge_env_cfg."""
    cfg = fridge_env_cfg(subset=subset, nominal=nominal, play=play)
    set_multi_student(cfg, "fridge", multi_yaml(), nominal or play)
    return cfg


def boxcarry_multi_env_cfg(subset: str | None = None,
                           play: bool = False) -> ManagerBasedRlEnvCfg:
    """Box-carry env cfg of the two-skill student; args as boxcarry_env_cfg.

    The live reward-editing curriculum term is dropped (no rewards are
    optimised in distillation).
    """
    cfg = boxcarry_env_cfg(play=play, subset=subset)
    cfg.curriculum.pop("live_rewards", None)
    set_multi_student(cfg, "boxcarry", multi_yaml(), play)
    return cfg
