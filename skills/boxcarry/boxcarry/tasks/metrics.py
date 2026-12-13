"""Box-carry metric terms, per step; MetricsManager reports the episode mean (or last value)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.manager_base import ManagerTermBase

from boxcarry.tasks.mdp import box_lifted, box_off_floor, cmd, nonhand_contact_count, ref_grasp_phase

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def m_nonhand_links(env: ManagerBasedRlEnv, sensor_name: str, force_n: float) -> torch.Tensor:
    return nonhand_contact_count(env, sensor_name, force_n).float()


def m_box_lifted(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    return box_lifted(env, lifted_m).float()


def m_nonhand_links_x_lifted(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float, lifted_m: float
) -> torch.Tensor:
    return nonhand_contact_count(env, sensor_name, force_n).float() * box_lifted(env, lifted_m).float()


def m_multi_link_x_lifted(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float, lifted_m: float, min_links: int
) -> torch.Tensor:
    n = nonhand_contact_count(env, sensor_name, force_n)
    return ((n >= min_links) & box_lifted(env, lifted_m)).float()


class m_box_off_floor(ManagerTermBase):
    """Per step box_off_floor; `ever` latches it per episode (read by the mass curriculum)."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.ever[env_ids if env_ids is not None else slice(None)] = False

    def __call__(self, env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
        v = box_off_floor(env, lifted_m)
        self.ever |= v
        return v.float()


def m_squeeze_gate(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    return ref_grasp_phase(env, lifted_m).float()


def m_box_pos_error(env: ManagerBasedRlEnv) -> torch.Tensor:
    c = cmd(env)
    return torch.norm(c.box.data.root_link_pos_w - c.box_ref_pos_w, dim=-1)


def m_success(env: ManagerBasedRlEnv, reward_term: str = "success_bonus") -> torch.Tensor:
    return env.reward_manager.get_term_cfg(reward_term).func.succeeded.float()


# *_pg: 0 in carry-start episodes; episode-mean over all envs / mean(pregrasp_start) = pre-grasp-only rate.
def m_pregrasp_start(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (~cmd(env).carry_start).float()


def m_box_off_floor_pg(env: ManagerBasedRlEnv, lifted_m: float) -> torch.Tensor:
    return (box_off_floor(env, lifted_m) & ~cmd(env).carry_start).float()


def m_success_pg(env: ManagerBasedRlEnv, reward_term: str = "success_bonus") -> torch.Tensor:
    return m_success(env, reward_term) * m_pregrasp_start(env)


def m_multi_link_x_lifted_pg(
    env: ManagerBasedRlEnv, sensor_name: str, force_n: float, lifted_m: float, min_links: int
) -> torch.Tensor:
    return m_multi_link_x_lifted(env, sensor_name, force_n, lifted_m, min_links) * m_pregrasp_start(env)
