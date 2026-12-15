"""Compare concatenated obs slices against clean term values recomputed on the same state."""

from __future__ import annotations

import torch

from evals.core.corruption import CorruptedObs


def _slices(env, group: str) -> dict[str, slice]:
    om = env.observation_manager
    out, o = {}, 0
    for name, dim in zip(om._group_obs_term_names[group], om._group_obs_term_dim[group], strict=True):
        k = int(torch.tensor(dim).prod())
        out[name] = slice(o, o + k)
        o += k
    return out


def _clean(env, group: str, name: str) -> torch.Tensor | None:
    om = env.observation_manager
    cfg = om._group_obs_term_cfgs[group][om._group_obs_term_names[group].index(name)]
    f = cfg.func
    if isinstance(f, CorruptedObs):
        return f.inner(env, **f.inner_params)
    if hasattr(f, "reset"):
        return None
    return f(env, **cfg.params)


def diff(env, obs, groups=("actor", "critic"), terms: tuple[str, ...] | None = None) -> dict[str, float]:
    """'<group>/<term>' -> max |obs slice - clean value| over envs (stateful non-corrupted terms skipped)."""
    out = {}
    for g in groups:
        x = obs[g]
        for name, sl in _slices(env, g).items():
            if terms is not None and name not in terms:
                continue
            c = _clean(env, g, name)
            if c is None:
                continue
            out[f"{g}/{name}"] = float((x[:, sl] - c.reshape(c.shape[0], -1)).abs().max())
    return out
