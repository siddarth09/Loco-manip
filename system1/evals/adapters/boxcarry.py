"""Box-carry adapter (skills/boxcarry, Boxcarry-G1-Teacher-Eval).

success:       success_carry and placed (2026-12-19; before that, success was
               success_carry).
success_carry: success_bonus latch (box lifted and within tol of the
               reference for hold_s) and the episode ended at the clip end
               (motion_end) with no other termination.
placed:        at the motion_end step (no failure termination), box lowest corner < success_placed
               low_z_max_m and horizontal distance to the reference box (at
               its last frame) <= xy_tol_m (boxcarry.yaml success_placed).
success_hold:  success_bonus latch only (training `success` metric).
Phases: approach (no robot-box contact > contact_force_n), lift (contact,
lowest corner never above lifted_m), hold (off the floor, no hold latch),
carry_place (hold latch, then a failure termination, no clip end or not
placed).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
import pandas as pd
import torch
import yaml

from boxcarry.data import diplo
import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR, task_yaml
from boxcarry.tasks.curriculum import mass_alpha_range
from boxcarry.tasks.mdp import (
    box_lifted,
    box_low_z,
    box_off_floor,
    box_placed_at_ref,
    box_pos_error,
    box_rest_z,
    cmd,
    nonhand_contact_count,
)

from evals.core.conditions import Condition
from evals.core.corruption import CorruptionSpec
from evals.core.recorder import EpisodeRecorder
from evals.core.stats import rate_entry

NAME = "boxcarry"
DEFAULT_TASK = "Boxcarry-G1-Teacher-Eval"
PHYSICS_KEYS = ("mass",)
PERCEPTION_TERMS = {"box_pose_b": "pose9"}
REFERENCE_TERMS = ("motion_box_pose_b",)
PHASES = ("approach", "lift", "hold", "carry_place")
SUCCESS_TERM = "success_bonus"
FAILURE_TERMS = ("fall_height", "fall_orientation", "box_dropped", "box_lost",
                 "anchor_pos", "anchor_ori", "ee_body_pos")

_Y = task_yaml()
LIFTED_M = float(_Y["box"]["lifted_m"])
FORCE_N = float(_Y["box"]["contact_force_n"])
MASS_NOMINAL = float(_Y["box"]["mass_nominal_kg"])
TRAIN_MASS_RANGE = tuple(float(x) for x in _Y["box"]["mass_range_kg"])
PLACED_LOW_Z_M = float(_Y["success_placed"]["low_z_max_m"])
PLACED_XY_TOL_M = float(_Y["success_placed"]["xy_tol_m"])


def _train_mass_range(ckpt) -> tuple[float, float]:
    """mass_range_kg from the run's saved yaml, else the current yaml."""
    if ckpt is None:
        return TRAIN_MASS_RANGE
    params = Path(ckpt).parent / "params" / "boxcarry.yaml"
    if not params.is_file():
        return TRAIN_MASS_RANGE
    box = yaml.safe_load(params.read_text())["box"]
    return tuple(float(x) for x in box["mass_range_kg"])


def _set_actuator_delay(cfg, lo: int, hi: int) -> None:
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(dataclasses.replace(a, delay_min_lag=lo, delay_max_lag=hi)
                 for a in art.actuators)
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=acts))


def configure(cfg, cond: Condition, opts: dict) -> None:
    """Turns the play cfg into the nominal eval cfg plus the condition."""
    command = cfg.commands["motion"]
    assert (command.carry_start_prob == 0.0
            and command.prelift_start_prob == 0.0
            and not command.clip_rate
            and command.sampling_mode == "start")
    assert (not command.pose_range and not command.velocity_range
            and tuple(command.joint_position_range) == (0.0, 0.0))
    train_dr = ("pd_gains", "box_mass", "box_friction", "push_robot")
    assert not any(k in cfg.events for k in train_dr), cfg.events.keys()
    # Play cfg keeps mjlab tracking startup DR; nominal drops it.
    play_dr = {"base_com", "encoder_bias", "foot_friction"}
    assert set(cfg.events) <= play_dr, cfg.events.keys()
    cfg.events = {}
    if opts.get("actuator_delay", "zero") == "zero":
        _set_actuator_delay(cfg, 0, 0)
    if opts.get("start_dist", "nominal") == "train":
        motion_yaml = _Y["motion"]
        command.sampling_mode = "random"
        command.velocity_range = {
            k: tuple(v) for k, v in motion_yaml["velocity_range"].items()}
    if "mass" in cond.physics:
        lo, hi = cond.physics["mass"]
        cfg.events["box_mass"] = EventTermCfg(
            func=dr.pseudo_inertia, mode="startup",
            params={"alpha_range": mass_alpha_range(lo, hi, MASS_NOMINAL),
                    "asset_cfg": SceneEntityCfg(
                        "box", body_names=(diplo.BOX_BODY,))})


def corruption_terms(
    cfg, cond: Condition, step_dt: float
) -> dict[str, tuple[str, CorruptionSpec]]:
    """Actor terms to corrupt under cond: name -> (kind, spec)."""
    spec = CorruptionSpec(sigma_pos=cond.noise_pos_m,
                          sigma_rot=cond.noise_rot_rad,
                          delay_steps=cond.delay_steps(step_dt),
                          ablation=cond.ablation)
    return {k: (kind, spec) for k, kind in PERCEPTION_TERMS.items()}


def step_cap(env) -> int:
    """Steps after which still-running episodes are force-finished."""
    return int(cmd(env).clip_len.max()) + 10


def _box_mass(env) -> torch.Tensor:
    box = env.scene["box"]
    ids, _ = box.find_bodies((diplo.BOX_BODY,))
    body = int(box.indexing.body_ids[ids[0]])
    return env.sim.model.body_mass[:, body].expand(env.num_envs)


def _touching(env) -> torch.Tensor:
    force = env.scene[BOX_CONTACT_SENSOR].data.force
    return torch.norm(force, dim=-1).max(-1).values > FORCE_N


def _time_or_nan(step: torch.Tensor, dt: float) -> torch.Tensor:
    return torch.where(step >= 0, step * dt, torch.nan)


class Recorder(EpisodeRecorder):
    """Box-carry episode recorder: contact, lift, hold and smoothness."""

    TERM_PRIORITY = ("fall_height", "fall_orientation", "box_dropped",
                     "box_lost", "anchor_pos", "anchor_ori", "ee_body_pos",
                     "motion_end", "time_out")

    def init_latches(self, env) -> None:
        """Allocates per-env episode latches."""
        n, device = env.num_envs, env.device

        def bools():
            return torch.zeros(n, dtype=torch.bool, device=device)

        def full(value=0.0):
            return torch.full((n,), value, device=device)

        self.touched, self.off_floor = bools(), bools()
        self.first_touch_step = full(-1)
        self.first_off_floor_step = full(-1)
        self.success_step = full(-1)
        self.max_low_z, self.max_center_lift = full(-1e9), full(-1e9)
        self.nl_max_lifted, self.nl_sum_lifted = full(), full()
        self.lifted_steps = full()
        self.min_err_lifted = full(float("inf"))
        self.act_rate_sum, self.jacc_sq_sum, self.n_steps = (
            full(), full(), full())

    def start_state(self, env) -> dict[str, torch.Tensor]:
        """Start-state fields recorded at reset."""
        command = cmd(env)
        contact = _touching(env)
        clearance = command.ref_clearance
        margin = command.cfg.offset_clearance_margin
        return {
            "clip_idx": command.clip.float(),
            "start_frame": command.time_steps.float(),
            "start_contact": contact,
            "start_ref_clearance_m": clearance,
            "start_box_low_z_m": box_low_z(env),
            "start_carry": command.carry_start,
            "start_precontact": (~contact & ~command.midtask_start
                                 & (clearance > margin)),
            "box_mass_kg": _box_mass(env),
        }

    def update(self, env) -> None:
        """Updates the latches after a step."""
        command = cmd(env)
        ep_step = env.episode_length_buf.float()
        touching = _touching(env)
        off = box_off_floor(env, LIFTED_M)
        lifted = box_lifted(env, LIFTED_M)
        succeeded = (env.reward_manager.get_term_cfg(SUCCESS_TERM)
                     .func.succeeded)
        n_links = nonhand_contact_count(
            env, BOX_CONTACT_SENSOR, FORCE_N).float()
        self.first_touch_step = torch.where(
            touching & ~self.touched, ep_step, self.first_touch_step)
        self.first_off_floor_step = torch.where(
            off & ~self.off_floor, ep_step, self.first_off_floor_step)
        self.success_step = torch.where(
            succeeded & (self.success_step < 0), ep_step, self.success_step)
        self.touched |= touching
        self.off_floor |= off
        self.max_low_z = torch.maximum(self.max_low_z, box_low_z(env))
        center_lift = (command.box.data.root_link_pos_w[:, 2]
                       - env.scene.env_origins[:, 2] - box_rest_z(env))
        self.max_center_lift = torch.maximum(self.max_center_lift,
                                             center_lift)
        self.nl_max_lifted = torch.where(
            lifted, torch.maximum(self.nl_max_lifted, n_links),
            self.nl_max_lifted)
        self.nl_sum_lifted += n_links * lifted
        self.lifted_steps += lifted.float()
        err = box_pos_error(env)
        self.min_err_lifted = torch.where(
            lifted, torch.minimum(self.min_err_lifted, err),
            self.min_err_lifted)
        actions = env.action_manager
        self.act_rate_sum += torch.sum(
            torch.square(actions.action - actions.prev_action), dim=1)
        self.jacc_sq_sum += torch.mean(
            torch.square(env.scene["robot"].data.joint_acc), dim=1)
        self.n_steps += 1.0

    def finalize(self, env, ids, fired) -> dict[str, torch.Tensor]:
        """Episode record fields for the finished envs ids."""
        command = cmd(env)
        hold = (env.reward_manager.get_term_cfg(SUCCESS_TERM)
                .func.succeeded[ids])
        failed = torch.zeros_like(hold)
        for term in FAILURE_TERMS:
            failed |= fired[term]
        success_carry = hold & fired["motion_end"] & ~failed
        placed = fired["motion_end"] & ~failed & box_placed_at_ref(
            env, PLACED_LOW_Z_M, PLACED_XY_TOL_M)[ids]
        dt = env.step_dt
        lifted_steps = self.lifted_steps[ids]
        n_steps = self.n_steps[ids].clamp(min=1)
        return {
            "success": success_carry & placed,
            "success_carry": success_carry,
            "placed": placed,
            "success_hold": hold,
            "touched": self.touched[ids],
            "off_floor": self.off_floor[ids],
            "time_to_touch_s": _time_or_nan(self.first_touch_step[ids], dt),
            "time_to_off_floor_s": _time_or_nan(
                self.first_off_floor_step[ids], dt),
            "time_to_success_s": _time_or_nan(self.success_step[ids], dt),
            "max_box_low_z_m": self.max_low_z[ids],
            "max_box_center_lift_m": self.max_center_lift[ids],
            "nonhand_links_max_lifted": self.nl_max_lifted[ids],
            "nonhand_links_mean_lifted": torch.where(
                lifted_steps > 0,
                self.nl_sum_lifted[ids] / lifted_steps.clamp(min=1),
                torch.nan),
            "lifted_s": lifted_steps * dt,
            "min_box_pos_err_lifted_m": torch.where(
                lifted_steps > 0, self.min_err_lifted[ids], torch.nan),
            "final_box_pos_err_m": box_pos_error(env)[ids],
            "final_box_low_z_m": box_low_z(env)[ids],
            "clip_frame_end": command.time_steps[ids].float(),
            "action_rate_mean": self.act_rate_sum[ids] / n_steps,
            "joint_acc_rms": torch.sqrt(self.jacc_sq_sum[ids] / n_steps),
        }


def clip_names(env) -> list[str]:
    """Clip name per clip index."""
    return [Path(f).stem for f in cmd(env).cfg.motion_files]


def label(row) -> str:
    """Failure phase of a failed episode row."""
    if not row["touched"]:
        return "approach"
    if not row["off_floor"]:
        return "lift"
    if not row["success_hold"]:
        return "hold"
    return "carry_place"


def summarize(df: pd.DataFrame, ckpt=None) -> dict:
    """Box-carry extras for summary.json."""
    n = len(df)
    successes = df[df["success"]]
    carry_place = df[df["fail_phase"] == "carry_place"]
    arms_only = int((successes["nonhand_links_max_lifted"] == 0).sum())
    mean_keys = ("max_box_low_z_m", "max_box_center_lift_m",
                 "time_to_success_s", "nonhand_links_mean_lifted",
                 "episode_s", "action_rate_mean", "joint_acc_rms")
    return {
        "success_carry": rate_entry(int(df["success_carry"].sum()), n),
        "placed": rate_entry(int(df["placed"].sum()), n),
        "success_definition": {"placed_low_z_max_m": PLACED_LOW_Z_M,
                               "placed_xy_tol_m": PLACED_XY_TOL_M},
        "success_hold": rate_entry(int(df["success_hold"].sum()), n),
        "arms_only_successes": rate_entry(arms_only, len(successes)),
        "carry_place_by_term": carry_place["term"].value_counts().to_dict(),
        "train_mass_range_kg": _train_mass_range(ckpt),
        "box_mass_kg": {"min": float(df["box_mass_kg"].min()),
                        "max": float(df["box_mass_kg"].max())},
        "metrics_mean": {k: float(df[k].mean()) for k in mean_keys},
    }
