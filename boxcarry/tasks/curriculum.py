"""Box-mass curriculum: sets the alpha_range of the reset-mode `box_mass` event per level.

Level advances (never retreats) when the EMA over ended episodes of "box got off the floor"
(tasks/metrics.py m_box_off_floor.ever, pre-grasp-start episodes only) reaches advance_frac after min_iters_per_level at the level, or when
the iteration fallback forces it: level >= it // fallback_iters_per_level. `it` counts PPO
iterations since this process started training (resume restores common_step_counter, so the
baseline is the first counter value > 0 seen here).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.manager_base import ManagerTermBase

from boxcarry.data import diplo

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def mass_alpha_range(lo: float, hi: float, nominal: float) -> tuple[float, float]:
    # pseudo_inertia scales mass by exp(2 alpha) from the model default (nominal).
    return (0.5 * math.log(lo / nominal), 0.5 * math.log(hi / nominal))


class box_mass_curriculum(ManagerTermBase):
    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.level = 0
        self.level_start_it = 0
        self.ema = 0.0
        self.base_step: int | None = None
        self.n_perf = 0
        self.n_fallback = 0
        self._box_body = None
        self._init = False

    def _set_level(self, env: ManagerBasedRlEnv, levels_kg, nominal_kg: float, event_name: str) -> None:
        lo, hi = levels_kg[self.level]
        env.event_manager.get_term_cfg(event_name).params["alpha_range"] = mass_alpha_range(
            float(lo), float(hi), nominal_kg)

    def _masses(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._box_body is None:
            box = env.scene["box"]
            ids, _ = box.find_bodies((diplo.BOX_BODY,))
            assert len(ids) == 1, ids
            self._box_body = int(box.indexing.body_ids[ids[0]])
        return env.sim.model.body_mass[:, self._box_body]

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice,
        levels_kg: tuple[tuple[float, float], ...], nominal_kg: float, event_name: str,
        advance_frac: float, ema_alpha: float, min_iters_per_level: int,
        fallback_iters_per_level: int, steps_per_iter: int, off_floor_metric: str,
    ) -> dict[str, torch.Tensor | float]:
        if self.base_step is None and env.common_step_counter > 0:
            self.base_step = env.common_step_counter
        it = 0 if self.base_step is None else (env.common_step_counter - self.base_step) // steps_per_iter

        if self.base_step is not None:
            mm = env.metrics_manager
            term = mm._term_cfgs[mm._term_names.index(off_floor_metric)].func
            ids = torch.arange(env.num_envs, device=env.device)[env_ids]
            pg = ~env.command_manager.get_term("motion").carry_start[ids]
            ever = term.ever[ids][pg].float()
            n = ever.numel()
            if n > 0:
                b = 1.0 - (1.0 - ema_alpha) ** n
                self.ema = (1.0 - b) * self.ema + b * float(ever.mean())

        top = len(levels_kg) - 1
        new = self.level
        if self.level < top:
            if self.ema >= advance_frac and it - self.level_start_it >= min_iters_per_level:
                new, self.n_perf = self.level + 1, self.n_perf + 1
            elif it // fallback_iters_per_level > self.level:
                new, self.n_fallback = self.level + 1, self.n_fallback + 1
        if not self._init:
            self._set_level(env, levels_kg, nominal_kg, event_name)
            self._init = True
        if new != self.level:
            self.level, self.level_start_it, self.ema = new, it, 0.0
            self._set_level(env, levels_kg, nominal_kg, event_name)

        m = self._masses(env)
        lo, hi = levels_kg[self.level]
        return {
            "level": float(self.level),
            "mass_lo_kg": float(lo),
            "mass_hi_kg": float(hi),
            "off_floor_ema": self.ema,
            "mass_mean_kg": m.mean(),
            "mass_min_kg": m.min(),
            "mass_max_kg": m.max(),
            "iters": float(it),
            "advances_perf": float(self.n_perf),
            "advances_fallback": float(self.n_fallback),
        }
