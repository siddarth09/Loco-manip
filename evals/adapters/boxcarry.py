"""Box-carry adapter (skills/boxcarry, Boxcarry-G1-Teacher-Eval).

success     = success_bonus latch (box lifted and within tol of the reference for hold_s) and
              the episode ended at the clip end (motion_end) with no other termination.
success_hold = success_bonus latch only (training `success` metric).
Phases: approach (no robot-box contact > contact_force_n), lift (contact, lowest corner never
above lifted_m), hold (off the floor, no hold latch), carry_place (hold latch, then a failure
termination or no clip end).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import torch

import boxcarry.tasks  # noqa: F401
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from boxcarry.data import diplo
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR, task_yaml
from boxcarry.tasks.curriculum import mass_alpha_range
from boxcarry.tasks.mdp import box_lifted, box_low_z, box_off_floor, box_rest_z, cmd, nonhand_contact_count
from boxcarry.tasks.metrics import m_box_pos_error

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


def _set_actuator_delay(cfg, lo: int, hi: int) -> None:
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(dataclasses.replace(a, delay_min_lag=lo, delay_max_lag=hi) for a in art.actuators)
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=acts))


def configure(cfg, cond: Condition, opts: dict) -> None:
    c = cfg.commands["motion"]
    assert c.carry_start_prob == 0.0 and c.sampling_mode == "start"
    assert not c.pose_range and not c.velocity_range and tuple(c.joint_position_range) == (0.0, 0.0)
    assert not any(k in cfg.events for k in ("pd_gains", "box_mass", "box_friction", "push_robot")), cfg.events.keys()
    # Play cfg keeps mjlab tracking startup DR (base_com, encoder_bias, foot_friction): nominal drops it.
    assert set(cfg.events) <= {"base_com", "encoder_bias", "foot_friction"}, cfg.events.keys()
    cfg.events = {}
    if opts.get("actuator_delay", "zero") == "zero":
        _set_actuator_delay(cfg, 0, 0)
    if opts.get("start_dist", "nominal") == "train":
        mo = _Y["motion"]
        c.sampling_mode = "random"
        c.velocity_range = {k: tuple(v) for k, v in mo["velocity_range"].items()}
    if "mass" in cond.physics:
        lo, hi = cond.physics["mass"]
        cfg.events["box_mass"] = EventTermCfg(
            func=dr.pseudo_inertia, mode="startup",
            params={"alpha_range": mass_alpha_range(lo, hi, MASS_NOMINAL),
                    "asset_cfg": SceneEntityCfg("box", body_names=(diplo.BOX_BODY,))})


def corruption_terms(cfg, cond: Condition, step_dt: float) -> dict[str, tuple[str, CorruptionSpec]]:
    spec = CorruptionSpec(sigma_pos=cond.noise_pos_m, sigma_rot=cond.noise_rot_rad,
                          delay_steps=cond.delay_steps(step_dt), ablation=cond.ablation)
    return {k: (kind, spec) for k, kind in PERCEPTION_TERMS.items()}


def step_cap(env) -> int:
    return int(cmd(env).clip_len.max()) + 10


def _box_mass(env) -> torch.Tensor:
    box = env.scene["box"]
    ids, _ = box.find_bodies((diplo.BOX_BODY,))
    return env.sim.model.body_mass[:, int(box.indexing.body_ids[ids[0]])].expand(env.num_envs)


def _touch(env) -> torch.Tensor:
    f = env.scene[BOX_CONTACT_SENSOR].data.force
    return torch.norm(f, dim=-1).max(-1).values > FORCE_N


class Recorder(EpisodeRecorder):
    TERM_PRIORITY = ("fall_height", "fall_orientation", "box_dropped", "box_lost",
                     "anchor_pos", "anchor_ori", "ee_body_pos", "motion_end", "time_out")

    def init_latches(self, env) -> None:
        n, d = env.num_envs, env.device
        b = lambda: torch.zeros(n, dtype=torch.bool, device=d)  # noqa: E731
        f = lambda v=0.0: torch.full((n,), v, device=d)  # noqa: E731
        self.touched, self.off_floor = b(), b()
        self.first_touch_step, self.first_off_floor_step, self.success_step = f(-1), f(-1), f(-1)
        self.max_low_z, self.max_center_lift = f(-1e9), f(-1e9)
        self.nl_max_lifted, self.nl_sum_lifted, self.lifted_steps = f(), f(), f()
        self.min_err_lifted = f(float("inf"))

    def start_state(self, env) -> dict[str, torch.Tensor]:
        c = cmd(env)
        contact = _touch(env)
        clear = c.ref_clearance
        return {
            "clip_idx": c.clip.float(),
            "start_frame": c.time_steps.float(),
            "start_contact": contact,
            "start_ref_clearance_m": clear,
            "start_box_low_z_m": box_low_z(env),
            "start_carry": c.carry_start,
            "start_precontact": ~contact & ~c.carry_start & (clear > c.cfg.offset_clearance_margin),
            "box_mass_kg": _box_mass(env),
        }

    def update(self, env) -> None:
        c = cmd(env)
        ep = env.episode_length_buf.float()
        t = _touch(env)
        off = box_off_floor(env, LIFTED_M)
        lifted = box_lifted(env, LIFTED_M)
        succ = env.reward_manager.get_term_cfg(SUCCESS_TERM).func.succeeded
        nl = nonhand_contact_count(env, BOX_CONTACT_SENSOR, FORCE_N).float()
        self.first_touch_step = torch.where(t & ~self.touched, ep, self.first_touch_step)
        self.first_off_floor_step = torch.where(off & ~self.off_floor, ep, self.first_off_floor_step)
        self.success_step = torch.where(succ & (self.success_step < 0), ep, self.success_step)
        self.touched |= t
        self.off_floor |= off
        self.max_low_z = torch.maximum(self.max_low_z, box_low_z(env))
        z = c.box.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - box_rest_z(env)
        self.max_center_lift = torch.maximum(self.max_center_lift, z)
        self.nl_max_lifted = torch.where(lifted, torch.maximum(self.nl_max_lifted, nl), self.nl_max_lifted)
        self.nl_sum_lifted += nl * lifted
        self.lifted_steps += lifted.float()
        err = m_box_pos_error(env)
        self.min_err_lifted = torch.where(lifted, torch.minimum(self.min_err_lifted, err), self.min_err_lifted)

    def finalize(self, env, ids, fired) -> dict[str, torch.Tensor]:
        c = cmd(env)
        hold = env.reward_manager.get_term_cfg(SUCCESS_TERM).func.succeeded[ids]
        failed = torch.zeros_like(hold)
        for t in FAILURE_TERMS:
            failed |= fired[t]
        success = hold & fired["motion_end"] & ~failed
        dt = env.step_dt
        ls = self.lifted_steps[ids]
        return {
            "success": success,
            "success_hold": hold,
            "touched": self.touched[ids],
            "off_floor": self.off_floor[ids],
            "time_to_touch_s": torch.where(self.first_touch_step[ids] >= 0, self.first_touch_step[ids] * dt, torch.nan),
            "time_to_off_floor_s": torch.where(self.first_off_floor_step[ids] >= 0, self.first_off_floor_step[ids] * dt, torch.nan),
            "time_to_success_s": torch.where(self.success_step[ids] >= 0, self.success_step[ids] * dt, torch.nan),
            "max_box_low_z_m": self.max_low_z[ids],
            "max_box_center_lift_m": self.max_center_lift[ids],
            "nonhand_links_max_lifted": self.nl_max_lifted[ids],
            "nonhand_links_mean_lifted": torch.where(ls > 0, self.nl_sum_lifted[ids] / ls.clamp(min=1), torch.nan),
            "lifted_s": ls * dt,
            "min_box_pos_err_lifted_m": torch.where(ls > 0, self.min_err_lifted[ids], torch.nan),
            "final_box_pos_err_m": m_box_pos_error(env)[ids],
            "final_box_low_z_m": box_low_z(env)[ids],
            "clip_frame_end": c.time_steps[ids].float(),
        }


def clip_names(env) -> list[str]:
    return [Path(f).stem for f in cmd(env).cfg.motion_files]


def label(r) -> str:
    if not r["touched"]:
        return "approach"
    if not r["off_floor"]:
        return "lift"
    if not r["success_hold"]:
        return "hold"
    return "carry_place"


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    s = df[df["success"]]
    cp = df[df["fail_phase"] == "carry_place"]
    return {
        "success_hold": rate_entry(int(df["success_hold"].sum()), n),
        "arms_only_successes": rate_entry(int((s["nonhand_links_max_lifted"] == 0).sum()), len(s)),
        "carry_place_by_term": cp["term"].value_counts().to_dict(),
        "train_mass_range_kg": TRAIN_MASS_RANGE,
        "box_mass_kg": {"min": float(df["box_mass_kg"].min()), "max": float(df["box_mass_kg"].max())},
        "metrics_mean": {k: float(df[k].mean()) for k in (
            "max_box_low_z_m", "max_box_center_lift_m", "time_to_success_s",
            "nonhand_links_mean_lifted", "episode_s")},
    }
