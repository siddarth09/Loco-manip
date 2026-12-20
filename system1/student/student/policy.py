"""Teacher (frozen PPO MLP actor) and student (CNN on depth [+ GRU] + MLP)."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import torch
from rsl_rl.models import CNNModel, MLPModel
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from student.paths import SYSTEM1_ROOT

STUDENT_GROUPS = ["student", "depth"]


def resolve(path: str | Path) -> Path:
    """Resolves a path relative to system1/ (e.g. skills/fridge/logs/...)."""
    path = Path(path)
    return path if path.is_absolute() else SYSTEM1_ROOT / path


def build_teacher(obs: TensorDict, ckpt: str | Path, agent_cfg,
                  num_actions: int, device: str) -> MLPModel:
    """Teacher actor from an rsl_rl PPO checkpoint, frozen, in eval mode.

    Reads obs group "actor"; its distribution is never sampled (the mean
    action is used).

    Args:
        obs: Observations, used for the input shapes.
        ckpt: PPO checkpoint, absolute or relative to the skill root.
        agent_cfg: rsl_rl runner cfg of the teacher task (actor sizes).
        num_actions: Action dimension.
        device: Torch device.
    """
    actor = asdict(agent_cfg)["actor"]
    assert (actor["class_name"] == "MLPModel" and actor["rnn_type"] is None
            and actor["cnn_cfg"] is None), actor
    model = MLPModel(
        obs, {"actor": ["actor"]}, "actor", num_actions,
        hidden_dims=actor["hidden_dims"], activation=actor["activation"],
        obs_normalization=actor["obs_normalization"],
        distribution_cfg=copy.deepcopy(actor["distribution_cfg"])).to(device)
    state = torch.load(resolve(ckpt), map_location=device,
                       weights_only=False)["actor_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def student_model_cfg(student_cfg: dict,
                      distribution_cfg: dict | None = None) -> dict:
    """CNNModel kwargs from the student.yaml network section."""
    net = student_cfg["network"]
    return {"hidden_dims": tuple(net["hidden_dims"]),
            "activation": net["activation"],
            "obs_normalization": bool(net["obs_normalization"]),
            "distribution_cfg": copy.deepcopy(distribution_cfg),
            "cnn_cfg": copy.deepcopy(net["cnn"]),
            **_recurrent_kwargs(student_cfg)}


def _recurrent_kwargs(student_cfg: dict) -> dict:
    """DepthGruStudent-only kwargs (empty for the feed-forward CNN student)."""
    rnn = student_cfg["network"].get("rnn")
    if not rnn:
        return {}
    aux = student_cfg.get("aux") or {}
    return {"rnn_hidden_dim": int(rnn["hidden_dim"]),
            "rnn_num_layers": int(rnn["num_layers"]),
            "aux_dim": int(aux.get("dim", 0)),
            "aux_hidden_dim": int(aux.get("hidden_dim", 128))}


def student_class_name(student_cfg: dict) -> str:
    """rsl_rl class path of the student: GRU variant iff network.rnn is set."""
    if student_cfg["network"].get("rnn"):
        return "student.models:DepthGruStudent"
    return "rsl_rl.models:CNNModel"


def build_student(obs: TensorDict, student_cfg: dict, num_actions: int,
                  device: str,
                  distribution_cfg: dict | None = None) -> CNNModel:
    """Untrained student from the student.yaml network section."""
    cls = resolve_callable(student_class_name(student_cfg))
    return cls(
        obs, {"student": STUDENT_GROUPS}, "student", num_actions,
        **student_model_cfg(student_cfg, distribution_cfg)).to(device)


def load_student(obs: TensorDict, ckpt: str | Path,
                 device: str) -> tuple[CNNModel, dict]:
    """Student from a train.py or distill.py checkpoint, in eval mode.

    The policy acts with its mean action; a distill.py student's exploration
    distribution is rebuilt only so its state dict loads strictly.

    Returns:
        (model built from the checkpoint's saved student cfg, checkpoint dict).
    """
    checkpoint = torch.load(resolve(ckpt), map_location=device,
                            weights_only=False)
    model = build_student(obs, checkpoint["student_cfg"],
                          checkpoint["num_actions"], device,
                          checkpoint.get("student_distribution_cfg"))
    model.load_state_dict(checkpoint["student_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def check_obs_layout(obs: TensorDict, checkpoint: dict,
                     student_cfg_now: dict | None = None) -> None:
    """Asserts the live student obs shapes (and cfg) match the checkpoint's."""
    got = {g: list(obs[g].shape[1:]) for g in STUDENT_GROUPS}
    assert got == checkpoint["obs_shapes"], (got, checkpoint["obs_shapes"])
    if student_cfg_now is not None:
        check_env_cfg_match(checkpoint, student_cfg_now)


def check_env_cfg_match(checkpoint: dict, student_cfg_now: dict) -> None:
    """Asserts student.yaml depth and reference sections equal training's.

    Depth preprocessing and reference mode are read from the live
    student.yaml when the env is built, so they must match the checkpoint.
    """
    for key in ("depth", "reference"):
        trained = checkpoint["student_cfg"][key]
        assert trained == student_cfg_now[key], (
            f"student.yaml[{key!r}] differs from checkpoint: "
            f"{student_cfg_now[key]} vs {trained}")
