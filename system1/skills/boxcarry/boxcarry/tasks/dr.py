"""Per-joint PD gain domain randomization.

Replaces mjlab 1.3 dr.pd_gains, which ignores SceneEntityCfg(joint_names=...)
(it selects every actuator) and raises IndexError with actuator_names=. The
ctrl -> joint mapping is read from the compiled model (actuator_trnid), not
from the actuator cfg order.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from mjlab.actuator import BuiltinPositionActuator
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
import mujoco
import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def ctrl_joint_names(
    env: ManagerBasedRlEnv, entity: str
) -> tuple[torch.Tensor, list[str]]:
    """Global ctrl ids of an entity and the unprefixed joint each one drives."""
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
    """Per-joint (lo, hi) as an (n, 2) tensor.

    Args:
        joint_names: Joints to resolve.
        groups: Joint-name regex -> (lo, hi).

    Raises:
        ValueError: If a joint matches zero or several regexes.
    """
    out = []
    for joint in joint_names:
        hits = [k for k in groups if re.fullmatch(k, joint)]
        if len(hits) != 1:
            raise ValueError(f"{joint}: matched {hits} (need exactly one)")
        out.append(groups[hits[0]])
    return torch.tensor(out, dtype=torch.float)


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def per_joint_pd_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    ranges: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Scales each actuator's kp and kd by U(lo, hi) of its joint's group.

    kp and kd get separate samples, as in dr.pd_gains.

    Args:
        env: The env.
        env_ids: Envs to randomize; None for all.
        ranges: Joint-name regex -> (lo, hi) multiplier range.
        asset_cfg: Entity whose actuators are randomized.

    Raises:
        TypeError: If the entity has a non-builtin-position actuator.
    """
    asset = env.scene[asset_cfg.name]
    for act in asset.actuators:
        if not isinstance(act, BuiltinPositionActuator):
            raise TypeError(f"{type(act).__name__} not supported")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    ctrl, names = ctrl_joint_names(env, asset_cfg.name)
    ctrl = ctrl.to(env.device, dtype=torch.long)
    lohi = resolve_ranges(names, ranges).to(env.device)
    lo, hi = lohi[:, 0], lohi[:, 1]
    shape = (len(env_ids), len(names))
    kp = lo + (hi - lo) * torch.rand(shape, device=env.device)
    kd = lo + (hi - lo) * torch.rand(shape, device=env.device)

    gain0 = env.sim.get_default_field("actuator_gainprm")
    bias0 = env.sim.get_default_field("actuator_biasprm")
    e, c = env_ids[:, None], ctrl[None, :]
    env.sim.model.actuator_gainprm[e, c, 0] = gain0[ctrl, 0] * kp
    env.sim.model.actuator_biasprm[e, c, 1] = bias0[ctrl, 1] * kp
    env.sim.model.actuator_biasprm[e, c, 2] = bias0[ctrl, 2] * kd
