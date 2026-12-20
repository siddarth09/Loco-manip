"""Teacher router: frozen per-skill PPO actors behind one rsl_rl teacher."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn

from student.policy import resolve

TEACHER_GROUP = "teacher"
SKILL_GROUP = "skill"


class TeacherRouter(nn.Module):
    """Routes each env to its skill's frozen teacher actor (mean action).

    Reads obs groups "teacher" (each skill's actor obs, zero-padded to the
    widest) and "skill" (one-hot). Teacher k sees the first obs_dim[k] columns
    of "teacher" for the envs whose one-hot is k. Each actor keeps its own
    obs normalizer. Built with rsl_rl's model signature; loads the PPO actor
    weights at construction.
    """

    is_recurrent = False

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]],
                 obs_set: str, output_dim: int,
                 teachers: dict[str, dict]):
        """Builds and loads the per-skill actors.

        Args:
            obs: Observations (only the batch device is used).
            obs_groups: rsl_rl obs sets; obs_groups[obs_set] must be
                ["teacher", "skill"].
            obs_set: Obs set name of this model.
            output_dim: Action dimension.
            teachers: Skill -> {checkpoint, obs_dim, hidden_dims, activation,
                obs_normalization, distribution_cfg}, in one-hot order.
        """
        super().__init__()
        assert obs_groups[obs_set] == [TEACHER_GROUP, SKILL_GROUP], (
            obs_groups[obs_set])
        self.skills = list(teachers)
        self.obs_dims = [int(t["obs_dim"]) for t in teachers.values()]
        device = obs[TEACHER_GROUP].device
        self.actors = nn.ModuleList()
        for spec, dim in zip(teachers.values(), self.obs_dims, strict=True):
            dummy = TensorDict({"actor": torch.zeros(1, dim, device=device)},
                               batch_size=[1])
            actor = MLPModel(
                dummy, {"actor": ["actor"]}, "actor", output_dim,
                hidden_dims=spec["hidden_dims"],
                activation=spec["activation"],
                obs_normalization=spec["obs_normalization"],
                distribution_cfg=copy.deepcopy(spec["distribution_cfg"]))
            state = torch.load(resolve(spec["checkpoint"]),
                               map_location=device,
                               weights_only=False)["actor_state_dict"]
            actor.load_state_dict(state, strict=True)
            self.actors.append(actor.to(device))
        self.output_dim = output_dim
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, obs: TensorDict, **_) -> torch.Tensor:
        """Mean teacher action per env [n, output_dim]."""
        x = obs[TEACHER_GROUP]
        skill = obs[SKILL_GROUP].argmax(-1)
        out = torch.zeros(x.shape[0], self.output_dim, device=x.device)
        for k, (actor, dim) in enumerate(zip(self.actors, self.obs_dims,
                                             strict=True)):
            rows = skill == k
            if rows.any():
                sub = TensorDict({"actor": x[rows, :dim]},
                                 batch_size=[int(rows.sum())])
                out[rows] = actor(sub)
        return out

    def train(self, mode: bool = True) -> TeacherRouter:
        """Stays in eval mode: the teachers are frozen."""
        return super().train(False)

    def reset(self, dones: torch.Tensor | None = None,
              hidden_state=None) -> None:
        """See base class."""
        pass

    def get_hidden_state(self) -> None:
        """See base class."""
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """See base class."""
        pass
