"""rsl_rl Distillation plus an auxiliary privileged-state regression loss.

loss = behavior_mse(student action, teacher action)
       + aux_weight * mse(student aux head, obs[aux_group])

The aux group is never a student input; its targets are read from the stored
observations. Requires a student with predict_aux() (DepthGruStudent).
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import Distillation
from torch import nn


class AuxDistillation(Distillation):
    """Distillation with an auxiliary loss on the student's latent."""

    def __init__(self, *args, aux_weight: float = 1.0,
                 aux_group: str = "aux", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.aux_weight = aux_weight
        self.aux_group = aux_group

    def update(self) -> dict[str, float]:
        """Distillation.update with the aux term added to every step's loss."""
        self.num_updates += 1
        sums = {"behavior": 0.0, "aux": 0.0}
        loss = 0
        cnt = 0
        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()
            for batch in self.storage.generator():
                actions = self.student(batch.observations)
                behavior = self.loss_fn(actions, batch.privileged_actions)
                aux = nn.functional.mse_loss(
                    self._raw_student.predict_aux(),
                    batch.observations[self.aux_group])
                loss = loss + behavior + self.aux_weight * aux
                sums["behavior"] += behavior.item()
                sums["aux"] += aux.item()
                cnt += 1
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(),
                                                 self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0
                dones = batch.dones.view(-1)
                self.student.reset(dones)
                self.teacher.reset(dones)
                self.student.detach_hidden_state(dones)
        self.storage.clear()
        self.last_hidden_states = (self.student.get_hidden_state(),
                                   self.teacher.get_hidden_state())
        self.student.detach_hidden_state()
        return {k: v / cnt for k, v in sums.items()}

    @torch.no_grad()
    def aux_error(self, obs) -> torch.Tensor:
        """Per-env aux MSE of the last forward pass (diagnostics)."""
        pred = self._raw_student.predict_aux()
        return ((pred - obs[self.aux_group]) ** 2).mean(-1)
