"""Compares observation slices against clean term values on the same state."""

from __future__ import annotations

import torch

from evals.core.corruption import CorruptedObs


def _slices(env, group: str) -> dict[str, slice]:
    manager = env.observation_manager
    names = manager._group_obs_term_names[group]
    dims = manager._group_obs_term_dim[group]
    out, offset = {}, 0
    for name, dim in zip(names, dims, strict=True):
        size = int(torch.tensor(dim).prod())
        out[name] = slice(offset, offset + size)
        offset += size
    return out


def _clean(env, group: str, name: str) -> torch.Tensor | None:
    manager = env.observation_manager
    names = manager._group_obs_term_names[group]
    cfg = manager._group_obs_term_cfgs[group][names.index(name)]
    func = cfg.func
    if isinstance(func, CorruptedObs):
        return func.inner(env, **func.inner_params)
    if hasattr(func, "reset"):
        return None
    return func(env, **cfg.params)


def diff(
    env,
    obs,
    groups: tuple[str, ...] = ("actor", "critic", "student"),
    terms: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Max |obs slice - clean value| over envs, keyed '<group>/<term>'.

    Stateful terms that are not CorruptedObs are skipped.
    """
    out = {}
    for group in groups:
        if group not in obs.keys():
            continue
        x = obs[group]
        for name, sl in _slices(env, group).items():
            if terms is not None and name not in terms:
                continue
            clean = _clean(env, group, name)
            if clean is None:
                continue
            err = x[:, sl] - clean.reshape(clean.shape[0], -1)
            out[f"{group}/{name}"] = float(err.abs().max())
    return out
