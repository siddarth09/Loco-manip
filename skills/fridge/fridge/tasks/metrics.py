"""Fridge metric terms (Episode_Metrics/<name>).

reduce="last" terms are evaluated on the episode's final step (before reset), so episode facts
(success, start type, taxonomy) are read from that step. *_pg = value x pre-contact start; the
pre-contact rate = mean(x_pg) / mean(precontact_start) (box-carry convention).
Failure taxonomy (fridge CLAUDE.md section 3), pre-contact episodes that did not succeed, one per episode:
  early termination (fall or tracking deviation): a = never touched the handle,
    f = touched, door max < target, fell_after_open = door max >= target (extra, not in section 3);
  reached the time limit: g = door max >= target but an end condition failed,
    b = never touched, c = touched, never hooked, d = hooked, door max <= seal q1,
    e = hooked, q1 < door max < target.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from fridge.assets.seal import Q1
from fridge.tasks.mdp import active_hand_bar_contact, cmd, door_contact_any, success_components

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _pg(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).precontact.float()


def m_precontact_start(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _pg(env)


def m_success_part(env: ManagerBasedRlEnv, part: str, pg: bool, open_target_deg: float,
                   min_pelvis_z_m: float, max_tilt_deg: float) -> torch.Tensor:
    """part in {end, door, upright, retreat, success}."""
    v = success_components(env, open_target_deg, min_pelvis_z_m, max_tilt_deg)[part].float()
    return v * _pg(env) if pg else v


def m_episode_fact(env: ManagerBasedRlEnv, fact: str, pg: bool, open_target_deg: float = 60.0) -> torch.Tensor:
    """Latched per-episode facts: touched, reached, hooked, seal_broken, door_max_open."""
    c = cmd(env)
    c.track()
    v = {
        "touched": c.touched, "reached": c.reached, "hooked": c.hooked,
        "seal_broken": c.seal_broken,
        "door_max_open": c.door_max >= math.radians(open_target_deg),
    }[fact].float()
    return v * _pg(env) if pg else v


def m_door_max_deg(env: ManagerBasedRlEnv) -> torch.Tensor:
    c = cmd(env)
    c.track()
    return torch.rad2deg(c.door_max)


def m_failure(env: ManagerBasedRlEnv, category: str, open_target_deg: float, min_pelvis_z_m: float,
              max_tilt_deg: float) -> torch.Tensor:
    c = cmd(env)
    c.track()
    tm = env.termination_manager
    early = tm.terminated
    timeout = tm.time_outs & ~early
    succ = success_components(env, open_target_deg, min_pelvis_z_m, max_tilt_deg)["success"]
    opened = c.door_max >= math.radians(open_target_deg)
    fail_to = timeout & ~succ
    cats = {
        "a_fell_before_contact": early & ~c.touched & ~opened,
        "f_fell_during_pull": early & c.touched & ~opened,
        "fell_after_open": early & opened,
        "g_end_condition": fail_to & opened,
        "b_never_touched": fail_to & ~opened & ~c.touched,
        "c_touched_no_hook": fail_to & ~opened & c.touched & ~c.hooked,
        "d_hooked_seal_intact": fail_to & ~opened & c.hooked & (c.door_max <= Q1),
        "e_hook_lost": fail_to & ~opened & c.hooked & (c.door_max > Q1),
    }
    return (cats[category] & c.precontact).float()


FAILURE_CATEGORIES = ("a_fell_before_contact", "b_never_touched", "c_touched_no_hook",
                      "d_hooked_seal_intact", "e_hook_lost", "f_fell_during_pull",
                      "g_end_condition", "fell_after_open")


def m_hand_bar_contact(env: ManagerBasedRlEnv, force_n: float) -> torch.Tensor:
    return active_hand_bar_contact(env, force_n).float()


def m_door_contact(env: ManagerBasedRlEnv, force_n: float) -> torch.Tensor:
    return door_contact_any(env, force_n).float()


def m_door_angle_deg(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.rad2deg(cmd(env).door_q)


def m_free_hand_in_gap(env: ManagerBasedRlEnv) -> torch.Tensor:
    c = cmd(env)
    return (c.active_hand_in_gap & c.free).float()


def m_seal_torque(env: ManagerBasedRlEnv, action_name: str = "seal") -> torch.Tensor:
    return env.action_manager.get_term(action_name).last_tau
