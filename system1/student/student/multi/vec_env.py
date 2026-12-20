"""One rsl_rl VecEnv over several single-skill mjlab envs in one process."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.env import VecEnv
from tensordict import TensorDict

TEACHER_GROUP = "teacher"
ACTOR_GROUP = "actor"


@dataclass
class MultiSkillEnvCfg:
    """Per-skill env cfgs, exposed as VecEnv.cfg (rsl_rl logs it)."""

    skills: dict[str, ManagerBasedRlEnvCfg]


class MultiSkillVecEnv(VecEnv):
    """Concatenates single-skill envs along the env dimension.

    Envs are stacked in the given skill order: skill k owns rows
    offsets[k]:offsets[k + 1]. Every env must expose the same observation
    groups with equal shapes, except the teacher "actor" group, which is
    zero-padded to the widest skill and returned as "teacher". Episode logs
    are prefixed "<skill>/".
    """

    def __init__(self, envs: dict[str, RslRlVecEnvWrapper]):
        """Wraps already-reset single-skill envs.

        Args:
            envs: Skill name -> wrapped env, in skill order.

        Raises:
            ValueError: If action dims, devices or obs layouts differ.
        """
        self.envs = envs
        self.skills = list(envs)
        wrapped = list(envs.values())
        first = wrapped[0]
        if any(e.num_actions != first.num_actions for e in wrapped):
            raise ValueError("num_actions differ across skills")
        if any(e.device != first.device for e in wrapped):
            raise ValueError("devices differ across skills")
        self.num_actions = first.num_actions
        self.device = first.device
        self.sizes = [e.num_envs for e in wrapped]
        self.num_envs = sum(self.sizes)
        self.offsets = [0]
        for n in self.sizes:
            self.offsets.append(self.offsets[-1] + n)
        self.actor_dims = {
            s: int(e.get_observations()[ACTOR_GROUP].shape[-1])
            for s, e in envs.items()}
        self.teacher_dim = max(self.actor_dims.values())
        self._check_layouts()
        self.max_episode_length = torch.cat([
            torch.full((e.num_envs,), int(e.max_episode_length),
                       device=self.device) for e in wrapped])
        # Keys present after the wrappers' initial full reset; used to give
        # every step's log dict the same keys (rsl_rl reads the first one's).
        self._log_keys = [
            f"{s}/{k}" for s, e in envs.items()
            for k in e.unwrapped.extras.get("log", {})]

    def _check_layouts(self) -> None:
        shapes = {}
        for skill, env in self.envs.items():
            obs = env.get_observations()
            shapes[skill] = {k: tuple(obs[k].shape[1:]) for k in obs.keys()
                             if k != ACTOR_GROUP}
        first = shapes[self.skills[0]]
        for skill, s in shapes.items():
            if s != first:
                raise ValueError(f"obs layout of {skill} {s} != {first}")

    @property
    def cfg(self) -> MultiSkillEnvCfg:
        """The combined env cfg."""
        return MultiSkillEnvCfg({s: e.cfg for s, e in self.envs.items()})

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """Per-env episode step counters across both skill envs."""
        return torch.cat([e.episode_length_buf for e in self.envs.values()])

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        for env, chunk in zip(self.envs.values(), self._split(value),
                              strict=True):
            env.episode_length_buf = chunk

    def skill_slice(self, skill: str) -> slice:
        """Rows of skill in the concatenated env dimension."""
        k = self.skills.index(skill)
        return slice(self.offsets[k], self.offsets[k + 1])

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return torch.split(x, self.sizes, dim=0)

    def _merge_obs(self, obs: list[TensorDict]) -> TensorDict:
        parts = []
        for skill, o in zip(self.skills, obs, strict=True):
            actor = o[ACTOR_GROUP]
            pad = self.teacher_dim - actor.shape[-1]
            groups = {k: o[k] for k in o.keys() if k != ACTOR_GROUP}
            groups[TEACHER_GROUP] = torch.nn.functional.pad(actor, (0, pad))
            parts.append(TensorDict(groups, batch_size=[o.batch_size[0]]))
        return torch.cat(parts, dim=0)

    def _merge_log(self, logs: list[dict]) -> dict:
        merged = {}
        for skill, log in zip(self.skills, logs, strict=True):
            for key, value in log.items():
                merged[f"{skill}/{key}"] = value
        empty = torch.zeros(0, device=self.device)
        for key in self._log_keys:
            merged.setdefault(key, empty)
        return merged

    def get_observations(self) -> TensorDict:
        """See base class."""
        return self._merge_obs(
            [e.get_observations() for e in self.envs.values()])

    def reset(self) -> tuple[TensorDict, dict]:
        """See base class."""
        obs, logs = [], []
        for env in self.envs.values():
            o, extras = env.reset()
            obs.append(o)
            logs.append(extras.get("log", {}))
        return self._merge_obs(obs), {"log": self._merge_log(logs)}

    def step(self, actions: torch.Tensor
             ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """See base class."""
        obs, rewards, dones, time_outs, logs = [], [], [], [], []
        for env, a in zip(self.envs.values(), self._split(actions),
                          strict=True):
            o, r, d, extras = env.step(a)
            obs.append(o)
            rewards.append(r)
            dones.append(d)
            time_outs.append(
                extras.get("time_outs", torch.zeros_like(d)).bool())
            logs.append(extras.get("log", {}))
        extras = {"log": self._merge_log(logs),
                  "time_outs": torch.cat(time_outs)}
        return (self._merge_obs(obs), torch.cat(rewards), torch.cat(dones),
                extras)

    def seed(self, seed: int) -> None:
        """Seeds skill k with seed + k."""
        for k, env in enumerate(self.envs.values()):
            env.seed(seed + k)

    def close(self) -> None:
        """Closes both skill envs."""
        for env in self.envs.values():
            env.close()
