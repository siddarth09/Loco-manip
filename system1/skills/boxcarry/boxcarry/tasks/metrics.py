"""Box-carry metric terms, per step; logged as the episode mean or last value.

The *_pg variants are 0 in mid-task-start (carry or pre-lift) episodes, so
their episode mean divided by mean(pregrasp_start) is the rate over pre-grasp
starts only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mjlab.managers.manager_base import ManagerTermBase
import torch

from boxcarry.tasks.mdp import (
    box_lifted,
    box_off_floor,
    box_pos_error,
    cmd,
    nonhand_contact_count,
    ref_grasp_phase,
    success_placed,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def m_nonhand_links(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float
) -> torch.Tensor:
    """Number of non-hand links in contact with the box."""
    return nonhand_contact_count(env, sensor_name, force_n).float()


def m_box_lifted(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    """1 while the box center is lifted."""
    return box_lifted(env, lifted_m).float()


def m_nonhand_links_x_lifted(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float, lifted_m: float
) -> torch.Tensor:
    """Non-hand contact link count while the box is lifted, else 0."""
    count = nonhand_contact_count(env, sensor_name, force_n).float()
    return count * box_lifted(env, lifted_m).float()


def m_multi_link_x_lifted(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_n: float,
    lifted_m: float,
    min_links: int,
) -> torch.Tensor:
    """1 while at least min_links non-hand links touch a lifted box."""
    count = nonhand_contact_count(env, sensor_name, force_n)
    return ((count >= min_links) & box_lifted(env, lifted_m)).float()


class BoxOffFloor(ManagerTermBase):
    """Per-step box_off_floor; `ever` latches it per episode."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.ever = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.ever[env_ids if env_ids is not None else slice(None)] = False

    def __call__(self, env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
        off_floor = box_off_floor(env, lifted_m)
        self.ever |= off_floor
        return off_floor.float()


def m_squeeze_gate(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    """1 while the squeeze reward's reference grasp-phase gate is open."""
    return ref_grasp_phase(env, lifted_m).float()


def m_box_pos_error(env: ManagerBasedRlEnv) -> torch.Tensor:
    """|p_box - p_ref|, m."""
    return box_pos_error(env)


def m_success(
    env: ManagerBasedRlEnv, reward_term: str = "success_bonus"
) -> torch.Tensor:
    """Success latch of the success-bonus reward term."""
    return env.reward_manager.get_term_cfg(reward_term).func.succeeded.float()


def m_pregrasp_start(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 in episodes that started before the grasp (not a mid-task start)."""
    return (~cmd(env).midtask_start).float()


def m_box_off_floor_pg(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    """box_off_floor in pre-grasp-start episodes, else 0."""
    return (box_off_floor(env, lifted_m) & ~cmd(env).midtask_start).float()


def m_success_pg(
    env: ManagerBasedRlEnv, reward_term: str = "success_bonus"
) -> torch.Tensor:
    """m_success in pre-grasp-start episodes, else 0."""
    return m_success(env, reward_term) * m_pregrasp_start(env)


def m_multi_link_x_lifted_pg(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_n: float,
    lifted_m: float,
    min_links: int,
) -> torch.Tensor:
    """m_multi_link_x_lifted in pre-grasp-start episodes, else 0."""
    multi = m_multi_link_x_lifted(
        env, sensor_name, force_n, lifted_m, min_links)
    return multi * m_pregrasp_start(env)


def m_success_placed_pg(
    env: ManagerBasedRlEnv,
    low_z_max_m: float,
    xy_tol_m: float,
    failure_terms: tuple[str, ...],
    reward_term: str = "success_bonus",
) -> torch.Tensor:
    """success_placed in pre-grasp-start episodes, else 0; read with reduce last."""
    ok = success_placed(env, low_z_max_m, xy_tol_m, reward_term, failure_terms)
    return ok.float() * m_pregrasp_start(env)


def m_prelift_start(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 in pre-lift-start episodes."""
    return cmd(env).prelift_start.float()


def m_success_placed_prelift(
    env: ManagerBasedRlEnv,
    low_z_max_m: float,
    xy_tol_m: float,
    failure_terms: tuple[str, ...],
    reward_term: str = "success_bonus",
) -> torch.Tensor:
    """success_placed in pre-lift-start episodes, else 0; reduce last."""
    ok = success_placed(env, low_z_max_m, xy_tol_m, reward_term, failure_terms)
    return ok.float() * m_prelift_start(env)


def m_early_fail(
    env: ManagerBasedRlEnv,
    failure_terms: tuple[str, ...],
    max_steps: int,
    prelift: bool,
) -> torch.Tensor:
    """Failure termination within max_steps of the reset; reduce last.

    Args:
        env: The env.
        failure_terms: Termination terms that count as failures.
        max_steps: Steps since the reset (episode_length_buf, terminal step).
        prelift: Count pre-lift starts only, else pre-grasp starts only.

    Returns:
        [num_envs] float, 1 on an early failure in the selected group.
    """
    tm = env.termination_manager
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in failure_terms:
        failed |= tm.get_term(name)
    early = failed & (env.episode_length_buf <= max_steps)
    command = cmd(env)
    group = command.prelift_start if prelift else ~command.midtask_start
    return (early & group).float()
