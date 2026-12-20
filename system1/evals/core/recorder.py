"""Per-env first-episode recorder, installed as a metrics term.

MetricsManager.compute() runs after terminations and rewards and before the
auto-reset, so the terminal state and the step's per-term termination flags
are still readable. Only the first episode after arm() is recorded per env.
"""

from __future__ import annotations

from mjlab.managers.manager_base import ManagerTermBase
import torch

TERM = "eval_recorder"


class EpisodeRecorder(ManagerTermBase):
    """Base recorder; skill adapters implement the hook methods.

    TERM_PRIORITY lists every termination term, highest priority first; the
    first fired term in this order becomes the episode's 'term'.
    """

    TERM_PRIORITY: tuple[str, ...] = ()

    def __init__(self, cfg, env):
        super().__init__(env)
        n, device = env.num_envs, env.device
        self.armed = False
        self.recorded = torch.zeros(n, dtype=torch.bool, device=device)
        self.n_ended = torch.zeros(n, dtype=torch.long, device=device)
        self.records: list[dict] = []
        self.start: dict[str, torch.Tensor] = {}
        self.term_names = list(env.termination_manager.active_terms)
        missing = [t for t in self.TERM_PRIORITY if t not in self.term_names]
        extra = [t for t in self.term_names if t not in self.TERM_PRIORITY]
        if missing or extra:
            raise RuntimeError(f"termination terms changed: missing "
                               f"{missing}, unranked {extra}")
        self.init_latches(env)

    # Adapter hooks.

    def init_latches(self, env) -> None:
        """Allocates per-env latches updated each step."""
        raise NotImplementedError

    def start_state(self, env) -> dict[str, torch.Tensor]:
        """Per-env tensors at reset; must contain bool 'start_precontact'."""
        raise NotImplementedError

    def update(self, env) -> None:
        """Updates the latches; called every step while armed."""
        raise NotImplementedError

    def finalize(
        self, env, ids: torch.Tensor, fired: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Per-episode columns ([len(ids)] tensors); must contain 'success'."""
        raise NotImplementedError

    # Core.

    def reset(self, env_ids=None) -> None:
        """Starts new records for env_ids (all if None)."""
        pass

    def arm(self, env) -> None:
        """Starts recording from the current (just reset) state."""
        self.init_latches(env)
        self.start = {k: v.clone() for k, v in self.start_state(env).items()}
        self.recorded[:] = False
        self.n_ended[:] = 0
        self.records = []
        self.armed = True

    def __call__(self, env, **_) -> torch.Tensor:
        zeros = torch.zeros(env.num_envs, device=env.device)
        if not self.armed:
            return zeros
        self.update(env)
        term_manager = env.termination_manager
        dones = term_manager.dones
        self.n_ended += dones.long()
        new = dones & ~self.recorded
        if new.any():
            ids = new.nonzero().squeeze(-1)
            fired = {t: term_manager.get_term(t)[ids].clone()
                     for t in self.term_names}
            self._emit(env, ids, fired)
        return zeros

    def force_finish(self, env, reason: str = "step_cap") -> int:
        """Records still-running envs (no termination fired).

        Returns:
            Number of envs recorded.
        """
        ids = (~self.recorded).nonzero().squeeze(-1)
        if len(ids):
            fired = {t: torch.zeros(len(ids), dtype=torch.bool,
                                    device=env.device)
                     for t in self.term_names}
            self._emit(env, ids, fired, reason)
        return len(ids)

    def _emit(self, env, ids, fired, reason: str | None = None) -> None:
        cols = self.finalize(env, ids, fired)
        steps = env.episode_length_buf[ids]
        cols_cpu = {k: v.detach().cpu().tolist() for k, v in cols.items()}
        start = {k: v[ids].detach().cpu().tolist()
                 for k, v in self.start.items()}
        fired_cpu = {t: v.cpu().tolist() for t, v in fired.items()}
        ids_list, steps_list = ids.cpu().tolist(), steps.cpu().tolist()
        for i, env_id in enumerate(ids_list):
            on = [t for t in self.TERM_PRIORITY if fired_cpu[t][i]]
            row = {"env_id": env_id, "episode_steps": steps_list[i],
                   "episode_s": steps_list[i] * env.step_dt,
                   "term": on[0] if on else (reason or "none"),
                   "terms_fired": "|".join(on) if on else (reason or "none")}
            row.update({k: v[i] for k, v in start.items()})
            row.update({k: v[i] for k, v in cols_cpu.items()})
            self.records.append(row)
        self.recorded[ids] = True


def get(env) -> EpisodeRecorder:
    """The env's EpisodeRecorder instance."""
    manager = env.metrics_manager
    return manager._term_cfgs[manager._term_names.index(TERM)].func
