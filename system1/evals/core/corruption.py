"""Perception corruption of actor observation terms.

Supports Gaussian noise, fixed delay, freeze and zero. install() wraps the term
funcs in the env cfg before env creation. Term kinds:
  pose9: position (3) + first two rotation-matrix columns, row-major (6), as
         the skills' _rot6. Noise: p + N(0, s_pos^2 I); R <- exp([w]x) R,
         w ~ N(0, s_rot^2 I) (pelvis frame).
  angle: scalar + N(0, s_angle^2).
Per env step: clean -> noise -> ring buffer (delay steps) -> out. The ring
buffer and the freeze value are refilled on the first call after a reset.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
import torch


@dataclass(frozen=True)
class CorruptionSpec:
    """Noise sigmas (m, rad), delay in policy steps, ablation freeze|zero."""

    sigma_pos: float = 0.0
    sigma_rot: float = 0.0
    sigma_angle: float = 0.0
    delay_steps: int = 0
    ablation: str | None = None


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(w, dim=-1, keepdim=True)
    k = w / theta.clamp(min=1e-12)
    kx = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    kx[..., 0, 1], kx[..., 0, 2] = -k[..., 2], k[..., 1]
    kx[..., 1, 0], kx[..., 1, 2] = k[..., 2], -k[..., 0]
    kx[..., 2, 0], kx[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(kx)
    return eye + s * kx + (1 - c) * (kx @ kx)


def add_noise(
    x: torch.Tensor, kind: str, spec: CorruptionSpec, gen: torch.Generator
) -> torch.Tensor:
    """Adds spec's noise to a batch of pose9 or angle observations."""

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
    """Observation term wrapping another term with noise, delay or ablation.

    Params: inner, inner_params, kind, spec, seed (own noise RNG).
    """

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(env)
        params = cfg.params
        self.inner = params["inner"]
        self.inner_params = dict(params["inner_params"])
        for value in self.inner_params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        self.gen = torch.Generator(device=env.device)
        self.gen.manual_seed(int(params["seed"]))
        self.kind: str = params["kind"]
        self.spec: CorruptionSpec = params["spec"]
        self.buf_len = self.spec.delay_steps + 1
        self.buf: torch.Tensor | None = None  # [buf_len, n, d]
        self.head = 0
        self.frozen: torch.Tensor | None = None
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool,
                                device=env.device)
        self.stamp: int | None = None
        self.last_clean: torch.Tensor | None = None
        self.last_out: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Clears the delay / freeze buffers of env_ids (all if None)."""
        self.fresh[env_ids if env_ids is not None else slice(None)] = True

    def _noisy(self, x: torch.Tensor) -> torch.Tensor:
        return add_noise(x, self.kind, self.spec, self.gen)

    def __call__(self, env, **_) -> torch.Tensor:
        clean = self.inner(env, **self.inner_params)
        step = env.common_step_counter
        if self.buf is None:
            self.buf = self._noisy(clean)[None].repeat(self.buf_len, 1, 1)
            self.frozen = clean.clone()
            self.fresh[:] = False
        else:
            if step != self.stamp:
                self.head = (self.head + 1) % self.buf_len
                self.buf[self.head] = self._noisy(clean)
            fresh = self.fresh
            if fresh.any():
                self.buf[:, fresh] = self._noisy(clean[fresh])[None]
                self.frozen[fresh] = clean[fresh]
                self.fresh[:] = False
        self.stamp = step
        if self.spec.ablation == "zero":
            out = torch.zeros_like(clean)
        elif self.spec.ablation == "freeze":
            out = self.frozen.clone()
        else:
            out = self.buf[(self.head + 1) % self.buf_len].clone()
        self.last_clean, self.last_out = clean, out
        return out


def install(
    cfg,
    terms: dict[str, tuple[str, CorruptionSpec]],
    seed: int,
    group: str = "actor",
) -> None:
    """Replaces observation terms in cfg.observations[group] with CorruptedObs.

    Args:
        cfg: env cfg, before env creation.
        terms: term name -> (kind, spec).
        seed: base seed; term i uses seed + 1000 + i.
        group: observation group.
    """
    obs_group = cfg.observations[group]
    for i, (name, (kind, spec)) in enumerate(terms.items()):
        old = obs_group.terms[name]
        assert (old.history_length == 0 and old.delay_max_lag == 0
                and old.scale is None and old.clip is None
                and old.noise is None), (name, old)
        obs_group.terms[name] = ObservationTermCfg(
            func=CorruptedObs,
            params={"inner": old.func, "inner_params": dict(old.params),
                    "kind": kind, "spec": spec, "seed": seed + 1000 + i},
        )
