"""Fridge adapter (skills/fridge, Fridge-G1-Teacher-Eval).

success = the skill's success_components()["success"] on the episode's last step (door >= target,
upright, active hand out of the handle gap, at the clip + free-phase end).
Phases (furthest milestone of the command's episode tracker): after_open (door_max >= target),
pull (hooked), hook (touched), approach (never touched the handle).
after_open cause: fall (fall_height / fall_orientation fired), tracking (anchor_pos / anchor_ori /
ee_body_pos fired, no fall term), end_condition (motion_end, a success component failed).
"""

from __future__ import annotations

import math

import pandas as pd
import torch

import fridge.tasks  # noqa: F401
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from fridge.assets.fridge import DOOR_JOINT, FridgeParams
from fridge.assets.seal import Q1
from fridge.tasks import metrics as MT
from fridge.tasks.cfg.common import success_params, task_yaml
from fridge.tasks.dr import seal_tau
from fridge.tasks.mdp import (
    active_hand_bar_contact, cmd, door_contact_any, fridge_dr_params, success_components, upright,
)

from evals.core.conditions import Condition
from evals.core.corruption import CorruptionSpec
from evals.core.recorder import EpisodeRecorder
from evals.core.stats import rate_entry

NAME = "fridge"
DEFAULT_TASK = "Fridge-G1-Teacher-Eval"
PHYSICS_KEYS = ("seal", "damping")
PERCEPTION_TERMS = {"handle_pose_b": "pose9", "door_angle": "angle"}
REFERENCE_TERMS = ("motion_handle_pose_b", "motion_door_angle")
PHASES = ("approach", "hook", "pull", "after_open")
FALL_TERMS = ("fall_height", "fall_orientation")
TRACKING_TERMS = ("anchor_pos", "anchor_ori", "ee_body_pos")
AFTER_OPEN_CAUSES = ("fall", "tracking", "end_condition", "other")

_Y = task_yaml()
SP = success_params(_Y)
TARGET = math.radians(SP["open_target_deg"])
FORCE_N = float(_Y["fridge"]["contact_force_n"])
TRAIN_SEAL = tuple(_Y["dr"]["seal_tau_scale"])
TRAIN_DAMPING = tuple(_Y["dr"]["hinge_damping_scale"])


def configure(cfg, cond: Condition, opts: dict) -> None:
    c = cfg.commands["motion"]
    assert cfg.events == {}, cfg.events.keys()
    assert c.midtask_start_prob == 0.0 and c.offset_xy_m == 0.0 and c.offset_yaw_rad == 0.0
    assert not c.velocity_range
    for a in cfg.scene.entities["robot"].articulation.actuators:
        assert a.delay_min_lag == 0 and a.delay_max_lag == 0, a
    if opts.get("start_dist", "nominal") == "train":
        mo, fr = _Y["motion"], _Y["fridge"]
        c.offset_xy_m = float(fr["offset_xy_m"])
        c.offset_yaw_rad = math.radians(float(fr["offset_yaw_deg"]))
        c.velocity_range = {k: tuple(v) for k, v in mo["velocity_range"].items()}
    if "seal" in cond.physics:
        cfg.events["seal_tau"] = EventTermCfg(
            func=seal_tau, mode="reset", params={"scale_range": cond.physics["seal"]})
    if "damping" in cond.physics:
        cfg.events["hinge_damping"] = EventTermCfg(
            func=dr.joint_damping, mode="reset",
            params={"ranges": cond.physics["damping"], "operation": "scale",
                    "asset_cfg": SceneEntityCfg("fridge", joint_names=(DOOR_JOINT,))})


def handle_radius(cfg) -> float:
    return float((cfg.commands["motion"].fridge_params or FridgeParams()).handle_dist)


def corruption_terms(cfg, cond: Condition, step_dt: float) -> dict[str, tuple[str, CorruptionSpec]]:
    spec = CorruptionSpec(sigma_pos=cond.noise_pos_m, sigma_rot=cond.noise_rot_rad,
                          sigma_angle=cond.noise_pos_m / handle_radius(cfg),
                          delay_steps=cond.delay_steps(step_dt), ablation=cond.ablation)
    return {k: (kind, spec) for k, kind in PERCEPTION_TERMS.items()}


def step_cap(env) -> int:
    c = cmd(env)
    return int(c.clip_len.max()) + c.free_steps + 10


def clip_names(env) -> list[str]:
    return list(cmd(env).clip_names)


class Recorder(EpisodeRecorder):
    TERM_PRIORITY = ("fall_height", "fall_orientation", "anchor_pos", "anchor_ori", "ee_body_pos",
                     "motion_end", "time_out")

    def init_latches(self, env) -> None:
        n, d = env.num_envs, env.device
        self.open_step = torch.full((n,), -1.0, device=d)
        self.touch_step = torch.full((n,), -1.0, device=d)
        self.hook_step = torch.full((n,), -1.0, device=d)

    def start_state(self, env) -> dict[str, torch.Tensor]:
        c = cmd(env)
        bar = active_hand_bar_contact(env, FORCE_N)
        door = door_contact_any(env, FORCE_N)
        dr_p = fridge_dr_params(env)
        return {
            "clip_idx": c.clip.float(),
            "active_hand": c.active_hand.float(),
            "start_hand_bar_contact": bar,
            "start_door_contact": door,
            "start_door_deg": torch.rad2deg(c.door_q),
            "start_precontact": c.precontact & ~bar & ~door & (c.door_q.abs() < 1e-3),
            "seal_tau_scale": dr_p[:, 0],
            "hinge_damping_scale": dr_p[:, 1],
        }

    def update(self, env) -> None:
        c = cmd(env)
        c.track()
        ep = env.episode_length_buf.float()
        self.open_step = torch.where((c.door_q >= TARGET) & (self.open_step < 0), ep, self.open_step)
        self.touch_step = torch.where(c.touched & (self.touch_step < 0), ep, self.touch_step)
        self.hook_step = torch.where(c.hooked & (self.hook_step < 0), ep, self.hook_step)

    def finalize(self, env, ids, fired) -> dict[str, torch.Tensor]:
        c = cmd(env)
        c.track()
        comp = success_components(env, **SP)
        cat = torch.full((len(ids),), -1.0, device=env.device)
        for i, k in enumerate(MT.FAILURE_CATEGORIES):
            v = MT.m_failure(env, k, **SP)[ids] > 0
            cat = torch.where(v & (cat < 0), torch.full_like(cat, i), cat)
        dt = env.step_dt
        t = lambda s: torch.where(s[ids] >= 0, s[ids] * dt, torch.nan)  # noqa: E731
        return {
            "success": comp["success"][ids],
            "end_reached": comp["end"][ids],
            "end_door": comp["door"][ids],
            "end_upright": comp["upright"][ids],
            "end_retreat": comp["retreat"][ids],
            "touched": c.touched[ids],
            "reached": c.reached[ids],
            "hooked": c.hooked[ids],
            "seal_broken": c.seal_broken[ids],
            "opened": c.door_max[ids] >= TARGET,
            "door_max_deg": torch.rad2deg(c.door_max[ids]),
            "door_final_deg": torch.rad2deg(c.door_q[ids]),
            "time_to_touch_s": t(self.touch_step),
            "time_to_hook_s": t(self.hook_step),
            "time_to_open_s": t(self.open_step),
            "free_phase": c.free[ids],
            "end_pelvis_z_m": (c.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])[ids],
            "end_upright_now": upright(env, SP["min_pelvis_z_m"], SP["max_tilt_deg"])[ids],
            "end_clip_progress": c.clip_progress[ids],
            "skill_category_idx": cat,
        }


def label(r) -> str:
    if r["opened"]:
        return "after_open"
    if r["hooked"]:
        return "pull"
    if r["touched"]:
        return "hook"
    return "approach"


def after_open_cause(r) -> str:
    fired = set(r["terms_fired"].split("|"))
    if fired & set(FALL_TERMS):
        return "fall"
    if fired & set(TRACKING_TERMS):
        return "tracking"
    if "motion_end" in fired:
        return "end_condition"
    return "other"


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    ao = df[df["fail_phase"] == "after_open"]
    causes = ao.apply(after_open_cause, axis=1) if len(ao) else pd.Series(dtype=str)
    df["after_open_cause"] = ""
    df.loc[ao.index, "after_open_cause"] = causes
    pull = df[df["fail_phase"] == "pull"]
    ec = ao[causes == "end_condition"] if len(ao) else ao
    cats = ["" if i < 0 else MT.FAILURE_CATEGORIES[int(i)] for i in df["skill_category_idx"]]
    df["skill_category"] = cats
    return {
        "after_open_cause": {k: rate_entry(int((causes == k).sum()), n) for k in AFTER_OPEN_CAUSES},
        "after_open_cause_within_after_open": {k: rate_entry(int((causes == k).sum()), len(ao))
                                               for k in AFTER_OPEN_CAUSES},
        "after_open_tracking_by_term": ao[causes == "tracking"]["term"].value_counts().to_dict() if len(ao) else {},
        "after_open_end_condition_failed": {
            "upright": int((~ec["end_upright"]).sum()) if len(ec) else 0,
            "retreat": int((~ec["end_retreat"]).sum()) if len(ec) else 0,
            "door": int((~ec["end_door"]).sum()) if len(ec) else 0},
        "after_open_tracking_upright_at_cutoff": rate_entry(
            int(ao[causes == "tracking"]["end_upright_now"].sum()) if len(ao) else 0,
            int((causes == "tracking").sum()) if len(ao) else 0),
        "pull_detail": {
            "seal_intact": int((pull["door_max_deg"] <= math.degrees(Q1)).sum()),
            "fell": int(pull["terms_fired"].str.contains("fall_").sum()),
            "tracking": int(pull["terms_fired"].str.contains("anchor_|ee_body", regex=True).sum()),
            "reached_end": int(pull["terms_fired"].str.contains("motion_end").sum())},
        "skill_category": pd.Series([c for c in cats if c]).value_counts().to_dict(),
        "opened": rate_entry(int(df["opened"].sum()), n),
        "train_seal_tau_scale": TRAIN_SEAL,
        "train_hinge_damping_scale": TRAIN_DAMPING,
        "seal_tau_scale": {"min": float(df["seal_tau_scale"].min()), "max": float(df["seal_tau_scale"].max())},
        "hinge_damping_scale": {"min": float(df["hinge_damping_scale"].min()),
                                "max": float(df["hinge_damping_scale"].max())},
        "metrics_mean": {k: float(df[k].mean()) for k in (
            "door_max_deg", "door_final_deg", "time_to_open_s", "episode_s")},
    }
