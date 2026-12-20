"""Fridge adapter (skills/fridge, Fridge-G1-Teacher-Eval).

success = the skill's success_components()["success"] on the episode's last
step (door >= target, upright, active hand out of the handle gap, at the clip +
free-phase end).
Phases (furthest milestone of the command's episode tracker): after_open
(door_max >= target), pull (hooked), hook (touched), approach (never touched
the handle).
after_open cause: fall (fall_height / fall_orientation fired), tracking
(anchor_pos / anchor_ori / ee_body_pos fired, no fall term), end_condition
(motion_end, a success component failed).
"""

from __future__ import annotations

import math

import pandas as pd
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import fridge.tasks  # noqa: F401  Registers the tasks.
from evals.core.conditions import Condition
from evals.core.corruption import CorruptionSpec
from evals.core.recorder import EpisodeRecorder
from evals.core.stats import rate_entry
from fridge.assets.fridge import DOOR_JOINT, FridgeParams
from fridge.assets.seal import Q1
from fridge.tasks import metrics as mt
from fridge.tasks.cfg.common import success_params, task_yaml
from fridge.tasks.dr import seal_tau
from fridge.tasks.mdp import (
    active_hand_bar_contact,
    cmd,
    door_contact_any,
    fridge_dr_params,
    success_components,
    upright,
)

NAME = "fridge"
DEFAULT_TASK = "Fridge-G1-Teacher-Eval"
PHYSICS_KEYS = ("seal", "damping")
PERCEPTION_TERMS = {"handle_pose_b": "pose9", "door_angle": "angle"}
REFERENCE_TERMS = ("motion_handle_pose_b", "motion_door_angle")
PHASES = ("approach", "hook", "pull", "after_open")
FALL_TERMS = ("fall_height", "fall_orientation")
TRACKING_TERMS = ("anchor_pos", "anchor_ori", "ee_body_pos")
AFTER_OPEN_CAUSES = ("fall", "tracking", "end_condition", "other")

_TASK_CFG = task_yaml()
SP = success_params(_TASK_CFG)
TARGET = math.radians(SP["open_target_deg"])
FORCE_N = float(_TASK_CFG["fridge"]["contact_force_n"])
TRAIN_SEAL = tuple(_TASK_CFG["dr"]["seal_tau_scale"])
TRAIN_DAMPING = tuple(_TASK_CFG["dr"]["hinge_damping_scale"])


def configure(cfg, cond: Condition, opts: dict) -> None:
    """Checks the nominal Eval cfg, then applies start dist and physics."""
    command = cfg.commands["motion"]
    assert cfg.events == {}, cfg.events.keys()
    assert (command.midtask_start_prob == 0.0 and command.offset_xy_m == 0.0
            and command.offset_yaw_rad == 0.0)
    assert not command.velocity_range
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        assert actuator.delay_min_lag == 0 and actuator.delay_max_lag == 0, (
            actuator)
    if opts.get("start_dist", "nominal") == "train":
        motion, fridge = _TASK_CFG["motion"], _TASK_CFG["fridge"]
        command.offset_xy_m = float(fridge["offset_xy_m"])
        command.offset_yaw_rad = math.radians(float(fridge["offset_yaw_deg"]))
        command.velocity_range = {
            k: tuple(v) for k, v in motion["velocity_range"].items()}
    if "seal" in cond.physics:
        cfg.events["seal_tau"] = EventTermCfg(
            func=seal_tau, mode="reset",
            params={"scale_range": cond.physics["seal"]})
    if "damping" in cond.physics:
        cfg.events["hinge_damping"] = EventTermCfg(
            func=dr.joint_damping, mode="reset",
            params={"ranges": cond.physics["damping"], "operation": "scale",
                    "asset_cfg": SceneEntityCfg(
                        "fridge", joint_names=(DOOR_JOINT,))})


def handle_radius(cfg) -> float:
    """Handle distance from the hinge [m]; converts position noise to angle."""
    params = cfg.commands["motion"].fridge_params or FridgeParams()
    return float(params.handle_dist)


def corruption_terms(cfg, cond: Condition,
                     step_dt: float) -> dict[str, tuple[str, CorruptionSpec]]:
    """Perception terms and their corruption under cond."""
    spec = CorruptionSpec(sigma_pos=cond.noise_pos_m,
                          sigma_rot=cond.noise_rot_rad,
                          sigma_angle=cond.noise_pos_m / handle_radius(cfg),
                          delay_steps=cond.delay_steps(step_dt),
                          ablation=cond.ablation)
    return {k: (kind, spec) for k, kind in PERCEPTION_TERMS.items()}


def step_cap(env) -> int:
    """Env steps after which every first episode has ended."""
    command = cmd(env)
    return int(command.clip_len.max()) + command.free_steps + 10


def clip_names(env) -> list[str]:
    """Names of the clips the env samples from."""
    return list(cmd(env).clip_names)


class Recorder(EpisodeRecorder):
    """Touch/hook/open latches and end-state columns per episode."""

    TERM_PRIORITY = ("fall_height", "fall_orientation", "anchor_pos",
                     "anchor_ori", "ee_body_pos", "motion_end", "time_out")

    def init_latches(self, env) -> None:
        """Allocates per-env episode latches."""
        n, device = env.num_envs, env.device
        self.open_step = torch.full((n,), -1.0, device=device)
        self.touch_step = torch.full((n,), -1.0, device=device)
        self.hook_step = torch.full((n,), -1.0, device=device)

    def start_state(self, env) -> dict[str, torch.Tensor]:
        """Start-state fields recorded at reset."""
        command = cmd(env)
        bar = active_hand_bar_contact(env, FORCE_N)
        door = door_contact_any(env, FORCE_N)
        dr_params = fridge_dr_params(env)
        return {
            "clip_idx": command.clip.float(),
            "active_hand": command.active_hand.float(),
            "start_hand_bar_contact": bar,
            "start_door_contact": door,
            "start_door_deg": torch.rad2deg(command.door_q),
            "start_precontact": (command.precontact & ~bar & ~door
                                 & (command.door_q.abs() < 1e-3)),
            "seal_tau_scale": dr_params[:, 0],
            "hinge_damping_scale": dr_params[:, 1],
        }

    def update(self, env) -> None:
        """Updates the latches after a step."""
        command = cmd(env)
        command.track()
        step = env.episode_length_buf.float()

        def latch(event: torch.Tensor, latched: torch.Tensor) -> torch.Tensor:
            return torch.where(event & (latched < 0), step, latched)

        self.open_step = latch(command.door_q >= TARGET, self.open_step)
        self.touch_step = latch(command.touched, self.touch_step)
        self.hook_step = latch(command.hooked, self.hook_step)

    def finalize(self, env, ids, fired) -> dict[str, torch.Tensor]:
        """Episode record fields for the finished envs ids."""
        command = cmd(env)
        command.track()
        parts = success_components(env, **SP)
        category = torch.full((len(ids),), -1.0, device=env.device)
        for i, name in enumerate(mt.FAILURE_CATEGORIES):
            hit = mt.m_failure(env, name, **SP)[ids] > 0
            category = torch.where(hit & (category < 0),
                                   torch.full_like(category, i), category)
        dt = env.step_dt

        def seconds(steps: torch.Tensor) -> torch.Tensor:
            return torch.where(steps[ids] >= 0, steps[ids] * dt, torch.nan)

        pelvis_z = (command.robot.data.root_link_pos_w[:, 2]
                    - env.scene.env_origins[:, 2])
        upright_now = upright(env, SP["min_pelvis_z_m"], SP["max_tilt_deg"])
        return {
            "success": parts["success"][ids],
            "end_reached": parts["end"][ids],
            "end_door": parts["door"][ids],
            "end_upright": parts["upright"][ids],
            "end_retreat": parts["retreat"][ids],
            "touched": command.touched[ids],
            "reached": command.reached[ids],
            "hooked": command.hooked[ids],
            "seal_broken": command.seal_broken[ids],
            "opened": command.door_max[ids] >= TARGET,
            "door_max_deg": torch.rad2deg(command.door_max[ids]),
            "door_final_deg": torch.rad2deg(command.door_q[ids]),
            "time_to_touch_s": seconds(self.touch_step),
            "time_to_hook_s": seconds(self.hook_step),
            "time_to_open_s": seconds(self.open_step),
            "free_phase": command.free[ids],
            "end_pelvis_z_m": pelvis_z[ids],
            "end_upright_now": upright_now[ids],
            "end_clip_progress": command.clip_progress[ids],
            "skill_category_idx": category,
        }


def label(r) -> str:
    """Failure phase of one episode row."""
    if r["opened"]:
        return "after_open"
    if r["hooked"]:
        return "pull"
    if r["touched"]:
        return "hook"
    return "approach"


def after_open_cause(r) -> str:
    """Why an after_open failure ended, from the fired termination terms."""
    fired = set(r["terms_fired"].split("|"))
    if fired & set(FALL_TERMS):
        return "fall"
    if fired & set(TRACKING_TERMS):
        return "tracking"
    if "motion_end" in fired:
        return "end_condition"
    return "other"


def summarize(df: pd.DataFrame, ckpt=None) -> dict:
    """Skill-specific summary; adds after_open_cause and skill_category cols."""
    n = len(df)
    after_open = df[df["fail_phase"] == "after_open"]
    if len(after_open):
        causes = after_open.apply(after_open_cause, axis=1)
    else:
        causes = pd.Series(dtype=str)
    df["after_open_cause"] = ""
    df.loc[after_open.index, "after_open_cause"] = causes
    pull = df[df["fail_phase"] == "pull"]
    end_cond = after_open[causes == "end_condition"] if len(after_open) \
        else after_open
    tracking = after_open[causes == "tracking"] if len(after_open) \
        else after_open
    categories = ["" if i < 0 else mt.FAILURE_CATEGORIES[int(i)]
                  for i in df["skill_category_idx"]]
    df["skill_category"] = categories

    def n_failed(column: str) -> int:
        return int((~end_cond[column]).sum()) if len(end_cond) else 0

    def cause_rates(total: int) -> dict:
        return {k: rate_entry(int((causes == k).sum()), total)
                for k in AFTER_OPEN_CAUSES}

    terms_fired = pull["terms_fired"].str
    return {
        "after_open_cause": cause_rates(n),
        "after_open_cause_within_after_open": cause_rates(len(after_open)),
        "after_open_tracking_by_term": (
            tracking["term"].value_counts().to_dict() if len(after_open)
            else {}),
        "after_open_end_condition_failed": {
            "upright": n_failed("end_upright"),
            "retreat": n_failed("end_retreat"),
            "door": n_failed("end_door")},
        "after_open_tracking_upright_at_cutoff": rate_entry(
            int(tracking["end_upright_now"].sum()) if len(after_open) else 0,
            int((causes == "tracking").sum()) if len(after_open) else 0),
        "pull_detail": {
            "seal_intact": int(
                (pull["door_max_deg"] <= math.degrees(Q1)).sum()),
            "fell": int(terms_fired.contains("fall_").sum()),
            "tracking": int(
                terms_fired.contains("anchor_|ee_body", regex=True).sum()),
            "reached_end": int(terms_fired.contains("motion_end").sum())},
        "skill_category": pd.Series(
            [c for c in categories if c]).value_counts().to_dict(),
        "opened": rate_entry(int(df["opened"].sum()), n),
        "train_seal_tau_scale": TRAIN_SEAL,
        "train_hinge_damping_scale": TRAIN_DAMPING,
        "seal_tau_scale": {"min": float(df["seal_tau_scale"].min()),
                           "max": float(df["seal_tau_scale"].max())},
        "hinge_damping_scale": {"min": float(df["hinge_damping_scale"].min()),
                                "max": float(df["hinge_damping_scale"].max())},
        "metrics_mean": {k: float(df[k].mean()) for k in (
            "door_max_deg", "door_final_deg", "time_to_open_s", "episode_s")},
    }
