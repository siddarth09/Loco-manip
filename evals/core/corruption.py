"""Perception corruption of actor observation terms: Gaussian noise, fixed delay, freeze, zero.

Wraps the term func in the env cfg before env creation. Term kinds:
  pose9: position (3) + first two rotation-matrix columns, row-major (6), as the skills' _rot6.
         Noise: p + N(0, s_pos^2 I); R <- exp([w]x) R, w ~ N(0, s_rot^2 I) (pelvis frame).
  angle: scalar + N(0, s_angle^2).
Pipeline per env step: clean -> noise -> ring buffer (delay steps) -> out. Ring buffer and the
freeze value are refilled from the first call after an env reset.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


@dataclass(frozen=True)
class CorruptionSpec:
    sigma_pos: float = 0.0
    sigma_rot: float = 0.0
    sigma_angle: float = 0.0
    delay_steps: int = 0
    ablation: str | None = None


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    th = torch.linalg.norm(w, dim=-1, keepdim=True)
    k = w / th.clamp(min=1e-12)
    kx = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    kx[..., 0, 1], kx[..., 0, 2] = -k[..., 2], k[..., 1]
    kx[..., 1, 0], kx[..., 1, 2] = k[..., 2], -k[..., 0]
    kx[..., 2, 0], kx[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(kx)
    return eye + s * kx + (1 - c) * (kx @ kx)


def add_noise(x: torch.Tensor, kind: str, spec: CorruptionSpec, gen: torch.Generator) -> torch.Tensor:
    def randn(*shape):
        return torch.randn(*shape, device=x.device, generator=gen)

    if kind == "angle":
        if spec.sigma_angle <= 0:
            return x
        return x + spec.sigma_angle * randn(*x.shape)
    assert kind == "pose9" and x.shape[-1] == 9, (kind, x.shape)
    if spec.sigma_pos <= 0 and spec.sigma_rot <= 0:
        return x
    n = x.shape[0]
    pos = x[:, :3] + spec.sigma_pos * randn(n, 3)
    r32 = x[:, 3:].reshape(n, 3, 2)
    if spec.sigma_rot > 0:
        r32 = _so3_exp(spec.sigma_rot * randn(n, 3)) @ r32
    return torch.cat([pos, r32.reshape(n, 6)], -1)


class CorruptedObs(ManagerTermBase):
    """Observation term class; params: inner, inner_params, kind, spec, seed (own noise RNG)."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(env)
        p = cfg.params
        self.inner = p["inner"]
        self.inner_params = dict(p["inner_params"])
        for v in self.inner_params.values():
            if isinstance(v, SceneEntityCfg):
                v.resolve(env.scene)
        self.gen = torch.Generator(device=env.device)
        self.gen.manual_seed(int(p["seed"]))
        self.kind: str = p["kind"]
        self.spec: CorruptionSpec = p["spec"]
        self.L = self.spec.delay_steps + 1
        self.buf: torch.Tensor | None = None      # [L, n, d]
        self.head = 0
        self.frozen: torch.Tensor | None = None
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.stamp: int | None = None
        self.last_clean: torch.Tensor | None = None
        self.last_out: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.fresh[env_ids if env_ids is not None else slice(None)] = True

    def __call__(self, env, **_) -> torch.Tensor:
        clean = self.inner(env, **self.inner_params)
        s = env.common_step_counter
        if self.buf is None:
            self.buf = add_noise(clean, self.kind, self.spec, self.gen)[None].repeat(self.L, 1, 1)
            self.frozen = clean.clone()
            self.fresh[:] = False
        else:
            if s != self.stamp:
                self.head = (self.head + 1) % self.L
                self.buf[self.head] = add_noise(clean, self.kind, self.spec, self.gen)
            f = self.fresh
            if f.any():
                self.buf[:, f] = add_noise(clean[f], self.kind, self.spec, self.gen)[None]
                self.frozen[f] = clean[f]
                self.fresh[:] = False
        self.stamp = s
        if self.spec.ablation == "zero":
            out = torch.zeros_like(clean)
        elif self.spec.ablation == "freeze":
            out = self.frozen.clone()
        else:
            out = self.buf[(self.head + 1) % self.L].clone()
        self.last_clean, self.last_out = clean, out
        return out


def install(cfg, terms: dict[str, tuple[str, CorruptionSpec]], seed: int, group: str = "actor") -> None:
    """terms: actor term name -> (kind, spec). Replaces those terms' funcs in cfg.observations[group]."""
    g = cfg.observations[group]
    for i, (name, (kind, spec)) in enumerate(terms.items()):
        old = g.terms[name]
        assert old.history_length == 0 and old.delay_max_lag == 0 and old.scale is None \
            and old.clip is None and old.noise is None, (name, old)
        g.terms[name] = ObservationTermCfg(
            func=CorruptedObs,
            params={"inner": old.func, "inner_params": dict(old.params), "kind": kind, "spec": spec,
                    "seed": seed + 1000 + i},
        )
