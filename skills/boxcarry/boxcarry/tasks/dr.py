"""Per-joint PD gain DR.

Replaces mjlab 1.3 dr.pd_gains, which ignores SceneEntityCfg(joint_names=...) (selects
every actuator) and raises IndexError with actuator_names=. Mapping ctrl -> joint is
taken from the compiled model (actuator_trnid), not from actuator cfg ordering.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import BuiltinPositionActuator
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def ctrl_joint_names(env: ManagerBasedRlEnv, entity: str) -> tuple[torch.Tensor, list[str]]:
    """Global ctrl ids of an entity and the (unprefixed) joint each one drives."""
    asset = env.scene[entity]
    mjm = env.sim.mj_model
    ctrl = asset.indexing.ctrl_ids
    assert ctrl is not None
    names = []
    for c in ctrl.tolist():
        assert mjm.actuator_trntype[c] == mujoco.mjtTrn.mjTRN_JOINT, c
        full = mjm.joint(int(mjm.actuator_trnid[c, 0])).name
        names.append(full.split("/")[-1])
    return ctrl, names


def resolve_ranges(
    joint_names: list[str], groups: dict[str, tuple[float, float]]
) -> torch.Tensor:
    """(n, 2) lo/hi per joint; each joint must match exactly one regex key."""
    out = []
    for j in joint_names:
        hits = [k for k in groups if re.fullmatch(k, j)]
        if len(hits) != 1:
            raise ValueError(f"{j}: matched {hits} (need exactly one)")
        out.append(groups[hits[0]])
    return torch.tensor(out, dtype=torch.float)


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def per_joint_pd_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    ranges: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Scale kp and kd of each actuator by an independent U(lo, hi) of its joint's group.

    ranges: regex over joint name -> (lo, hi). kp and kd get separate samples, as dr.pd_gains.
    """
    asset = env.scene[asset_cfg.name]
    for a in asset.actuators:
        if not isinstance(a, BuiltinPositionActuator):
            raise TypeError(f"{type(a).__name__} not supported")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    ctrl, names = ctrl_joint_names(env, asset_cfg.name)
    ctrl = ctrl.to(env.device, dtype=torch.long)
    lohi = resolve_ranges(names, ranges).to(env.device)
    lo, hi = lohi[:, 0], lohi[:, 1]
    n = (len(env_ids), len(names))
    kp = lo + (hi - lo) * torch.rand(n, device=env.device)
    kd = lo + (hi - lo) * torch.rand(n, device=env.device)

    gain0 = env.sim.get_default_field("actuator_gainprm")
    bias0 = env.sim.get_default_field("actuator_biasprm")
    e, c = env_ids[:, None], ctrl[None, :]
    env.sim.model.actuator_gainprm[e, c, 0] = gain0[ctrl, 0] * kp
    env.sim.model.actuator_biasprm[e, c, 1] = bias0[ctrl, 1] * kp
    env.sim.model.actuator_biasprm[e, c, 2] = bias0[ctrl, 2] * kd
