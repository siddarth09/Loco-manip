"""Recurrent depth student: CNN on depth + 1D obs -> GRU -> MLP action head.

An optional auxiliary head reads the GRU state and predicts privileged object
state (training only; see student.aux_distillation).
"""

from __future__ import annotations

import torch
from rsl_rl.models import CNNModel
from rsl_rl.modules import MLP, RNN, HiddenState
from tensordict import TensorDict


class DepthGruStudent(CNNModel):
    """CNNModel whose combined latent passes through a GRU before the MLP."""

    is_recurrent: bool = True

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]],
                 obs_set: str, output_dim: int,
                 hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
                 activation: str = "elu", obs_normalization: bool = False,
                 distribution_cfg: dict | None = None,
                 cnn_cfg: dict | None = None, rnn_hidden_dim: int = 256,
                 rnn_num_layers: int = 1, aux_dim: int = 0,
                 aux_hidden_dim: int = 128) -> None:
        """Builds the CNN encoders, GRU, action MLP and optional aux head.

        Args:
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
                obs_normalization, distribution_cfg, cnn_cfg: As CNNModel.
            rnn_hidden_dim: GRU state width (input of the action MLP).
            rnn_num_layers: GRU layers.
            aux_dim: Aux target width; 0 disables the aux head.
            aux_hidden_dim: Hidden width of the aux head.
        """
        self.rnn_hidden_dim = rnn_hidden_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims,
                         activation, obs_normalization, distribution_cfg,
                         cnn_cfg)
        self.rnn = RNN(self.obs_dim + self.cnn_latent_dim, rnn_hidden_dim,
                       rnn_num_layers, "gru")
        self.aux_head = (MLP(rnn_hidden_dim, aux_dim, [aux_hidden_dim],
                             activation) if aux_dim > 0 else None)
        self.last_latent: torch.Tensor | None = None

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None,
                   hidden_state: HiddenState = None) -> torch.Tensor:
        """GRU state after one step on the CNN + normalized 1D latent."""
        x = super().get_latent(obs)
        latent = self.rnn(x, masks, hidden_state).squeeze(0)
        self.last_latent = latent
        return latent

    def predict_aux(self) -> torch.Tensor:
        """Aux prediction from the latent of the last forward pass."""
        assert self.aux_head is not None and self.last_latent is not None
        return self.aux_head(self.last_latent)

    def reset(self, dones: torch.Tensor | None = None,
              hidden_state: HiddenState = None) -> None:
        """See base class."""
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        """See base class."""
        return self.rnn.hidden_state  # type: ignore

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """See base class."""
        self.rnn.detach_hidden_state(dones)

    def as_jit(self):
        """See base class."""
        raise NotImplementedError("export of DepthGruStudent not implemented")

    def as_onnx(self, verbose: bool = False):
        """See base class."""
        raise NotImplementedError("export of DepthGruStudent not implemented")

    def _get_latent_dim(self) -> int:
        return self.rnn_hidden_dim
