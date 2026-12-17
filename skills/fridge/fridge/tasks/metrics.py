"""Fridge metric terms, logged as Episode_Metrics/<name>.

reduce="last" terms are evaluated on the episode's final step (before reset),
so episode facts (success, start type, taxonomy) are read from that step.
*_pg = value x pre-contact start; the pre-contact rate is
mean(x_pg) / mean(precontact_start).

Failure taxonomy of pre-contact episodes that did not succeed, one per episode:
  early termination (fall or tracking deviation):
    a = never touched the handle, f = touched, door max < target,
    fell_after_open = door max >= target;
  reached the time limit:
    g = door max >= target but an end condition failed,
    b = never touched, c = touched, never hooked,
    d = hooked, door max <= seal q1, e = hooked, q1 < door max < target.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from fridge.assets.seal import Q1
from fridge.tasks.mdp import (
    active_hand_bar_contact,
    cmd,
    door_contact_any,
    success_components,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

FAILURE_CATEGORIES = ("a_fell_before_contact", "b_never_touched",
                      "c_touched_no_hook", "d_hooked_seal_intact",
                      "e_hook_lost", "f_fell_during_pull", "g_end_condition",
                      "fell_after_open")


def _pg(env: ManagerBasedRlEnv) -> torch.Tensor:
    return cmd(env).precontact.float()


def m_precontact_start(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 for pre-contact starts, 0 for mid-task starts."""
    return _pg(env)


def m_success_part(env: ManagerBasedRlEnv, part: str, pg: bool,
                   open_target_deg: float, min_pelvis_z_m: float,
                   max_tilt_deg: float) -> torch.Tensor:
    """One success_components() part: end, door, upright, retreat, success."""
    value = success_components(
        env, open_target_deg, min_pelvis_z_m, max_tilt_deg)[part].float()
    return value * _pg(env) if pg else value


def m_episode_fact(env: ManagerBasedRlEnv, fact: str, pg: bool,
                   open_target_deg: float = 60.0) -> torch.Tensor:
    """Latched episode fact.

    One of touched, reached, hooked, seal_broken, door_max_open.
    """
    command = cmd(env)
    command.track()
    facts = {
        "touched": command.touched,
        "reached": command.reached,
        "hooked": command.hooked,
        "seal_broken": command.seal_broken,
        "door_max_open": command.door_max >= math.radians(open_target_deg),
    }
    value = facts[fact].float()
    return value * _pg(env) if pg else value


def m_door_max_deg(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Episode max hinge angle, deg."""
    command = cmd(env)
    command.track()
    return torch.rad2deg(command.door_max)


def m_failure(env: ManagerBasedRlEnv, category: str, open_target_deg: float,
              min_pelvis_z_m: float, max_tilt_deg: float) -> torch.Tensor:
    """1 if a pre-contact episode ends in this FAILURE_CATEGORIES entry."""
    command = cmd(env)
    command.track()
    terminations = env.termination_manager
    early = terminations.terminated
    timeout = terminations.time_outs & ~early
    success = success_components(
        env, open_target_deg, min_pelvis_z_m, max_tilt_deg)["success"]
    opened = command.door_max >= math.radians(open_target_deg)
    touched, hooked = command.touched, command.hooked
    fail_timeout = timeout & ~success
    stuck = fail_timeout & ~opened
    categories = {
        "a_fell_before_contact": early & ~touched & ~opened,
        "f_fell_during_pull": early & touched & ~opened,
        "fell_after_open": early & opened,
        "g_end_condition": fail_timeout & opened,
        "b_never_touched": stuck & ~touched,
        "c_touched_no_hook": stuck & touched & ~hooked,
        "d_hooked_seal_intact": stuck & hooked & (command.door_max <= Q1),
        "e_hook_lost": stuck & hooked & (command.door_max > Q1),
    }
    return (categories[category] & command.precontact).float()


def m_hand_bar_contact(env: ManagerBasedRlEnv,
                       force_n: float) -> torch.Tensor:
    """Active hand-bar contact this step."""
    return active_hand_bar_contact(env, force_n).float()


def m_door_contact(env: ManagerBasedRlEnv, force_n: float) -> torch.Tensor:
    """Any robot-door contact this step."""
    return door_contact_any(env, force_n).float()


def m_door_angle_deg(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hinge angle, deg."""
    return torch.rad2deg(cmd(env).door_q)


def m_free_hand_in_gap(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Active hand in the handle gap during the free phase."""
    command = cmd(env)
    return (command.active_hand_in_gap & command.free).float()


def m_seal_torque(env: ManagerBasedRlEnv,
                  action_name: str = "seal") -> torch.Tensor:
    """Seal torque applied in the last physics step, N*m."""
    return env.action_manager.get_term(action_name).last_tau
