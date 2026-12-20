"""Live reward weights: edit a YAML file while training runs.

Enabled when the env var S2_LIVE_REWARDS names a file. On the first call the
file is written with every reward term's weight, or applied if it already
exists. Every poll_s seconds the file's mtime is checked; a changed file is
parsed and validated (known terms, finite numbers) and the new weights are
written into the reward manager's term cfgs, which RewardManager.compute reads
every step. A rejected edit leaves the weights unchanged and writes
<file>.error. Applied changes are appended to <file>.log as
"iter, env step, wall time, term, old -> new".
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

from mjlab.managers.manager_base import ManagerTermBase
import yaml

if TYPE_CHECKING:
    import torch
    from mjlab.envs import ManagerBasedRlEnv

ENV_VAR = "S2_LIVE_REWARDS"


class LiveRewards(ManagerTermBase):
    """Curriculum term that applies edits to the S2_LIVE_REWARDS weights file.

    Logs `enabled`, `n_changes`, `last_change_iter` and `w_<term>` for every
    reward term; with the env var unset it only logs enabled = 0.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        path = os.environ.get(ENV_VAR, "").strip()
        self.path = Path(path).resolve() if path else None
        self.mtime: float | None = None
        self.next_poll = 0.0
        self.n_changes = 0
        self.last_change_it = -1.0
        self.started = False

    def _sibling(self, suffix: str) -> Path:
        return self.path.with_suffix(self.path.suffix + suffix)

    def _weights(self, env: ManagerBasedRlEnv) -> dict[str, float]:
        rm = env.reward_manager
        return {n: float(rm.get_term_cfg(n).weight) for n in rm.active_terms}

    def _write_current(self, env: ManagerBasedRlEnv) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._sibling(".tmp")
        tmp.write_text(
            "# Live reward weights. Edit and save; applied within poll_s s.\n"
            + yaml.safe_dump(self._weights(env), sort_keys=False))
        tmp.replace(self.path)
        self.mtime = self.path.stat().st_mtime

    def _parse(self, env: ManagerBasedRlEnv) -> dict[str, float]:
        data = yaml.safe_load(self.path.read_text())
        if not isinstance(data, dict):
            raise ValueError("top level must be a mapping term: weight")
        known = set(env.reward_manager.active_terms)
        out = {}
        for term, weight in data.items():
            if term not in known:
                raise ValueError(
                    f"unknown reward term {term!r}; known: {sorted(known)}")
            if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                    or not math.isfinite(weight)):
                raise ValueError(
                    f"{term}: weight must be a finite number, got {weight!r}")
            out[term] = float(weight)
        return out

    def _apply(
        self, env: ManagerBasedRlEnv, new: dict[str, float], it: int
    ) -> None:
        rm = env.reward_manager
        lines = []
        for term, weight in new.items():
            cfg = rm.get_term_cfg(term)
            if cfg.weight != weight:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                lines.append(
                    f"iter {it}\tstep {env.common_step_counter}\t{stamp}\t"
                    f"{term}\t{cfg.weight} -> {weight}\n")
                cfg.weight = weight
        if lines:
            with open(self._sibling(".log"), "a") as f:
                f.writelines(lines)
            self.n_changes += len(lines)
            self.last_change_it = float(it)
        err = self._sibling(".error")
        if err.exists():
            err.unlink()

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice,
        poll_s: float,
        steps_per_iter: int,
    ) -> dict[str, float]:
        if self.path is None:
            return {"enabled": 0.0}
        it = env.common_step_counter // steps_per_iter
        now = time.monotonic()
        if not self.started:
            self.started = True
            if self.path.exists():
                self.mtime = None  # Apply the existing file on the first poll.
            else:
                self._write_current(env)
        if now >= self.next_poll:
            self.next_poll = now + poll_s
            try:
                mtime = self.path.stat().st_mtime
            except FileNotFoundError:
                self._write_current(env)
                mtime = self.mtime
            if mtime != self.mtime:
                self.mtime = mtime
                try:
                    self._apply(env, self._parse(env), it)
                # Any bad edit is reported in <file>.error instead of raised.
                except Exception as e:  # noqa: BLE001
                    self._sibling(".error").write_text(
                        f"iter {it}: edit rejected, weights unchanged\n"
                        f"{type(e).__name__}: {e}\n")
        out = {"enabled": 1.0, "n_changes": float(self.n_changes),
               "last_change_iter": self.last_change_it}
        out.update({f"w_{k}": v for k, v in self._weights(env).items()})
        return out
