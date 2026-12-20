"""Box-mass, robustness and clip-sampling curriculum terms (train subset).

The box-mass and robustness levels advance (never retreat) on an EMA over ended pre-grasp-start
episodes after a minimum dwell, or by an iteration fallback. Iterations count
from the first common_step_counter > 0 this process sees, because a resume
restores the counter.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from mjlab.managers.manager_base import ManagerTermBase
import torch

from boxcarry.data import diplo
from boxcarry.tasks.mdp import success_placed

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def mass_alpha_range(
    lo: float, hi: float, nominal: float
) -> tuple[float, float]:
    """pseudo_inertia alpha range that gives masses in [lo, hi].

    pseudo_inertia scales mass by exp(2 alpha) from the model default.
    """
    return (0.5 * math.log(lo / nominal), 0.5 * math.log(hi / nominal))


def _iteration(term, env: ManagerBasedRlEnv, steps_per_iter: int) -> int:
    """PPO iterations since term first saw common_step_counter > 0."""
    if term.base_step is None and env.common_step_counter > 0:
        term.base_step = env.common_step_counter
    if term.base_step is None:
        return 0
    return (env.common_step_counter - term.base_step) // steps_per_iter


def _ema_update(ema: float, samples: torch.Tensor, alpha: float) -> float:
    """Applies n per-sample EMA steps at once, using the mean of the samples."""
    n = samples.numel()
    if n == 0:
        return ema
    b = 1.0 - (1.0 - alpha) ** n
    return (1.0 - b) * ema + b * float(samples.mean())


def _pregrasp_ids(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ended env ids and a mask of which were pre-grasp (not mid-task) starts."""
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    return ids, ~env.command_manager.get_term("motion").midtask_start[ids]


class BoxMassCurriculum(ManagerTermBase):
    """Sets the alpha_range of the reset-mode box-mass event per level.

    Advances when the EMA of BoxOffFloor.ever (tasks/metrics.py) reaches
    advance_frac after min_iters_per_level at the level, or when
    it // fallback_iters_per_level exceeds the level.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.level = int(cfg.params.get("start_level", 0))
        self.level_start_it = 0
        self.ema = 0.0
        self.base_step: int | None = None
        self.n_perf = 0
        self.n_fallback = 0
        self._box_body = None
        self._init = False

    def _set_level(
        self,
        env: ManagerBasedRlEnv,
        levels_kg,
        nominal_kg: float,
        event_name: str,
    ) -> None:
        lo, hi = levels_kg[self.level]
        params = env.event_manager.get_term_cfg(event_name).params
        params["alpha_range"] = mass_alpha_range(
            float(lo), float(hi), nominal_kg)

    def _masses(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if self._box_body is None:
            box = env.scene["box"]
            ids, _ = box.find_bodies((diplo.BOX_BODY,))
            assert len(ids) == 1, ids
            self._box_body = int(box.indexing.body_ids[ids[0]])
        return env.sim.model.body_mass[:, self._box_body]

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice,
        levels_kg: tuple[tuple[float, float], ...],
        nominal_kg: float,
        event_name: str,
        advance_frac: float,
        ema_alpha: float,
        min_iters_per_level: int,
        fallback_iters_per_level: int,
        steps_per_iter: int,
        off_floor_metric: str,
        start_level: int = 0,  # Consumed in __init__.
    ) -> dict[str, torch.Tensor | float]:
        it = _iteration(self, env, steps_per_iter)
        if self.base_step is not None:
            mm = env.metrics_manager
            metric = mm._term_cfgs[mm._term_names.index(off_floor_metric)].func
            ids, pregrasp = _pregrasp_ids(env, env_ids)
            ever = metric.ever[ids][pregrasp].float()
            self.ema = _ema_update(self.ema, ever, ema_alpha)

        top = len(levels_kg) - 1
        new = self.level
        if self.level < top:
            dwell = it - self.level_start_it
            if self.ema >= advance_frac and dwell >= min_iters_per_level:
                new, self.n_perf = self.level + 1, self.n_perf + 1
            elif it // fallback_iters_per_level > self.level:
                new, self.n_fallback = self.level + 1, self.n_fallback + 1
        if not self._init:
            self._set_level(env, levels_kg, nominal_kg, event_name)
            self._init = True
        if new != self.level:
            self.level, self.level_start_it, self.ema = new, it, 0.0
            self._set_level(env, levels_kg, nominal_kg, event_name)

        masses = self._masses(env)
        lo, hi = levels_kg[self.level]
        return {
            "level": float(self.level),
            "mass_lo_kg": float(lo),
            "mass_hi_kg": float(hi),
            "off_floor_ema": self.ema,
            "mass_mean_kg": masses.mean(),
            "mass_min_kg": masses.min(),
            "mass_max_kg": masses.max(),
            "iters": float(it),
            "advances_perf": float(self.n_perf),
            "advances_fallback": float(self.n_fallback),
        }


class RobustnessCurriculum(ManagerTermBase):
    """Steps the motion command's robust_level L through `levels`.

    L scales the playback-rate range, the reset box-offset ranges and the
    box-pose observation noise. Advances when the EMA of the success-bonus latch
    reaches advance_success after min_iters_per_level at the level, or after
    fallback_iters_per_level at the level. With wait_for_mass_top it holds at
    levels[0], without counting iterations, until the box-mass term is at its
    last level, so the two never raise difficulty together. Must come after
    box_mass in cfg.curriculum because it reads that term's level.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.idx = int(cfg.params.get("start_level", 0))
        self.level_start_it: int | None = None
        self.ema = 0.0
        self.base_step: int | None = None
        self.n_perf = 0
        self.n_fallback = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice,
        levels: tuple[float, ...],
        advance_success: float,
        ema_alpha: float,
        min_iters_per_level: int,
        fallback_iters_per_level: int,
        steps_per_iter: int,
        success_reward_term: str,
        wait_for_mass_top: bool,
        mass_term: str,
        start_level: int = 0,  # Consumed in __init__.
    ) -> dict[str, torch.Tensor | float]:
        it = _iteration(self, env, steps_per_iter)
        command = env.command_manager.get_term("motion")

        active = True
        if wait_for_mass_top:
            cm = env.curriculum_manager
            mass_cfg = cm._term_cfgs[cm._term_names.index(mass_term)]
            top_mass = len(mass_cfg.params["levels_kg"]) - 1
            active = mass_cfg.func.level >= top_mass
        if active and self.level_start_it is None:
            self.level_start_it = it

        if active and self.base_step is not None:
            ids, pregrasp = _pregrasp_ids(env, env_ids)
            bonus = env.reward_manager.get_term_cfg(success_reward_term).func
            succeeded = bonus.succeeded[ids][pregrasp].float()
            self.ema = _ema_update(self.ema, succeeded, ema_alpha)

        top = len(levels) - 1
        if active and self.idx < top:
            dwell = it - self.level_start_it
            new = self.idx
            if self.ema >= advance_success and dwell >= min_iters_per_level:
                new, self.n_perf = self.idx + 1, self.n_perf + 1
            elif dwell >= fallback_iters_per_level:
                new, self.n_fallback = self.idx + 1, self.n_fallback + 1
            if new != self.idx:
                self.idx, self.level_start_it, self.ema = new, it, 0.0
        command.set_robust_level(float(levels[self.idx]))

        rate_lo, rate_hi = command.rate_range()
        return {
            "level": float(levels[self.idx]),
            "level_idx": float(self.idx),
            "active": float(active),
            "success_ema": self.ema,
            "rate_lo": rate_lo,
            "rate_hi": rate_hi,
            "rate_mean": command.rate.mean(),
            "iters": float(it),
            "advances_perf": float(self.n_perf),
            "advances_fallback": float(self.n_fallback),
        }


class ClipSampling(ManagerTermBase):
    """Sets the motion command's clip sampling probabilities.

    mode "uniform" leaves the command's uniform draw. mode "failure_weighted"
    keeps a per-clip EMA of success_placed over ended pre-grasp-start
    episodes and sets p_c proportional to (1 - ema_c) + floor over the valid
    clips. Logs per original clip (D4 augmentations pooled) the mean EMA and
    the summed probability.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        command = env.command_manager.get_term("motion")
        p = cfg.params
        self.mode = str(p["mode"])
        assert self.mode in ("uniform", "failure_weighted"), self.mode
        assert float(p["floor"]) > 0.0, p["floor"]
        n = command.num_clips
        self.ema = torch.full(
            (n,), float(p["ema_init"]), device=env.device)
        self.count = torch.zeros(n, device=env.device)
        self.valid = command.valid_clips
        stems = [Path(f).stem.split("__")[0] for f in command.cfg.motion_files]
        names = sorted({stems[int(c)] for c in self.valid})
        self.group_names = names
        # [n_groups, n_valid] membership of valid clips in original clips.
        self.group = torch.tensor(
            [[float(stems[int(c)] == g) for c in self.valid] for g in names],
            device=env.device)
        self.first_step: int | None = None

    def _probs(self, floor: float) -> torch.Tensor:
        w = (1.0 - self.ema[self.valid]).clamp(min=0.0) + floor
        return w / w.sum()

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice,
        mode: str,
        floor: float,
        ema_alpha: float,
        ema_init: float,
        low_z_max_m: float,
        xy_tol_m: float,
        success_reward_term: str,
        failure_terms: tuple[str, ...],
    ) -> dict[str, float]:
        del mode, ema_init  # Read in __init__.
        command = env.command_manager.get_term("motion")
        # Skip the first call: the startup reset has no ended episodes.
        if self.first_step is None:
            self.first_step = env.common_step_counter
        elif env.common_step_counter > self.first_step:
            ids, pregrasp = _pregrasp_ids(env, env_ids)
            ids = ids[pregrasp]
            ok = success_placed(env, low_z_max_m, xy_tol_m,
                                success_reward_term, failure_terms)[ids]
            clip = command.clip[ids]
            n = torch.zeros_like(self.ema).index_add_(
                0, clip, torch.ones_like(ok, dtype=torch.float))
            s = torch.zeros_like(self.ema).index_add_(0, clip, ok.float())
            b = 1.0 - (1.0 - ema_alpha) ** n
            self.ema = (1.0 - b) * self.ema + b * s / n.clamp(min=1.0)
            self.count += n
        probs = self._probs(floor)
        if self.mode == "failure_weighted":
            command.clip_weights = probs
        n_valid = probs.numel()
        ema_v = self.ema[self.valid]
        group_ema = (self.group @ ema_v) / self.group.sum(-1)
        group_p = self.group @ probs
        stats = torch.cat([
            torch.stack([probs.min() * n_valid, probs.max() * n_valid,
                         ema_v.mean(), ema_v.min(),
                         self.count[self.valid].min()]),
            group_ema, group_p]).tolist()
        k = len(self.group_names)
        out = dict(zip(("p_min_x_uniform", "p_max_x_uniform", "ema_mean",
                        "ema_min", "episodes_min"), stats[:5], strict=True))
        for i, g in enumerate(self.group_names):
            out[f"ema/{g}"] = stats[5 + i]
            out[f"p/{g}"] = stats[5 + k + i]
        return out
