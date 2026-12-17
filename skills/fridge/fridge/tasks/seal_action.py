"""Magnetic door seal as a zero-dimensional action term.

ActionManager.apply_action() runs before every physics step (decimation loop),
so apply_actions() writes seal_torque(q) into qfrc_applied of the door dof at
the physics rate, from the current qpos. The per-env tau_scale is set by the
seal_tau DR event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from fridge.assets.seal import Q0, Q1, TAU_MAX, seal_torque

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class SealAction(ActionTerm):
    """Applies the seal torque to the door hinge; takes no policy action."""

    cfg: SealActionCfg

    def __init__(self, cfg: SealActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        assert self._entity.num_joints == 1, self._entity.joint_names
        self.dof = int(self._entity.indexing.joint_v_adr[0])
        n = env.num_envs
        self.tau_scale = torch.ones(n, device=env.device)
        self.last_tau = torch.zeros(n, device=env.device)
        self._raw = torch.zeros(n, 0, device=env.device)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        pass

    def apply_actions(self) -> None:
        q = self._entity.data.joint_pos[:, 0]
        tau = seal_torque(q, self.cfg.tau_max * self.tau_scale, self.cfg.q0,
                          self.cfg.q1)
        self._env.sim.data.qfrc_applied[:, self.dof] = tau
        self.last_tau = tau


@dataclass(kw_only=True)
class SealActionCfg(ActionTermCfg):
    """Seal parameters: tau_max [N*m], full below q0, zero above q1 [rad]."""

    entity_name: str = "fridge"
    tau_max: float = TAU_MAX
    q0: float = Q0
    q1: float = Q1

    def build(self, env: ManagerBasedRlEnv) -> SealAction:
        return SealAction(self, env)
