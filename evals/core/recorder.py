"""Per-env first-episode recorder, installed as a metrics term.

MetricsManager.compute() runs after terminations and rewards and before the auto-reset, so
the terminal state and the per-term termination flags of the step are still readable.
Only the first episode after arm() is recorded per env; later episodes are ignored.
"""

from __future__ import annotations

import torch

from mjlab.managers.manager_base import ManagerTermBase

TERM = "eval_recorder"


class EpisodeRecorder(ManagerTermBase):
    TERM_PRIORITY: tuple[str, ...] = ()

    def __init__(self, cfg, env):
        super().__init__(env)
        n, d = env.num_envs, env.device
        self.armed = False
        self.recorded = torch.zeros(n, dtype=torch.bool, device=d)
        self.n_ended = torch.zeros(n, dtype=torch.long, device=d)
        self.records: list[dict] = []
        self.start: dict[str, torch.Tensor] = {}
        self.term_names = list(env.termination_manager.active_terms)
        missing = [t for t in self.TERM_PRIORITY if t not in self.term_names]
        extra = [t for t in self.term_names if t not in self.TERM_PRIORITY]
        if missing or extra:
            raise RuntimeError(f"termination terms changed: missing {missing}, unranked {extra}")
        self.init_latches(env)

    # Adapter hooks.

    def init_latches(self, env) -> None:
        raise NotImplementedError

    def start_state(self, env) -> dict[str, torch.Tensor]:
        """Per-env tensors at reset; must contain bool 'start_precontact'."""
        raise NotImplementedError

    def update(self, env) -> None:
        raise NotImplementedError

    def finalize(self, env, ids: torch.Tensor, fired: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per-episode columns for envs ids (tensors [len(ids)]); must contain bool 'success'."""
        raise NotImplementedError

    # Core.

    def reset(self, env_ids=None) -> None:
        pass

    def arm(self, env) -> None:
        self.init_latches(env)
        self.start = {k: v.clone() for k, v in self.start_state(env).items()}
        self.recorded[:] = False
        self.n_ended[:] = 0
        self.records = []
        self.armed = True

    def __call__(self, env, **_) -> torch.Tensor:
        z = torch.zeros(env.num_envs, device=env.device)
        if not self.armed:
            return z
        self.update(env)
        tm = env.termination_manager
        dones = tm.dones
        self.n_ended += dones.long()
        new = dones & ~self.recorded
        if new.any():
            ids = new.nonzero().squeeze(-1)
            fired = {t: tm.get_term(t)[ids].clone() for t in self.term_names}
            self._emit(env, ids, fired)
        return z

    def force_finish(self, env, reason: str = "step_cap") -> int:
        """Record still-running envs (no termination fired); returns how many."""
        ids = (~self.recorded).nonzero().squeeze(-1)
        if len(ids):
            fired = {t: torch.zeros(len(ids), dtype=torch.bool, device=env.device) for t in self.term_names}
            self._emit(env, ids, fired, reason)
        return len(ids)

    def _emit(self, env, ids, fired, reason: str | None = None) -> None:
        cols = self.finalize(env, ids, fired)
        steps = env.episode_length_buf[ids]
        cpu = {k: v.detach().cpu().tolist() for k, v in cols.items()}
        start = {k: v[ids].detach().cpu().tolist() for k, v in self.start.items()}
        fired_cpu = {t: v.cpu().tolist() for t, v in fired.items()}
        ids_l, steps_l = ids.cpu().tolist(), steps.cpu().tolist()
        for i, e in enumerate(ids_l):
            on = [t for t in self.TERM_PRIORITY if fired_cpu[t][i]]
            r = {"env_id": e, "episode_steps": steps_l[i],
                 "episode_s": steps_l[i] * env.step_dt,
                 "term": on[0] if on else (reason or "none"),
                 "terms_fired": "|".join(on) if on else (reason or "none")}
            r.update({k: v[i] for k, v in start.items()})
            r.update({k: v[i] for k, v in cpu.items()})
            self.records.append(r)
        self.recorded[ids] = True


def get(env) -> EpisodeRecorder:
    mm = env.metrics_manager
    return mm._term_cfgs[mm._term_names.index(TERM)].func
