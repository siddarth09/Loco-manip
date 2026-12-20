"""Per-joint PD gain DR and the fridge DR events.

per_joint_pd_gains replaces mjlab dr.pd_gains, which ignores
SceneEntityCfg(joint_names=...) and selects every actuator. The ctrl -> joint
mapping comes from the compiled model (actuator_trnid).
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

_PUSH_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def _all_envs(env: ManagerBasedRlEnv,
              env_ids: torch.Tensor | None) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    return env_ids


def _uniform(lo, hi, shape, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, device=device)


def ctrl_joint_names(env: ManagerBasedRlEnv,
                     entity: str) -> tuple[torch.Tensor, list[str]]:
    """Global ctrl ids of an entity and the (unprefixed) joint each drives."""
    asset = env.scene[entity]
    model = env.sim.mj_model
    ctrl = asset.indexing.ctrl_ids
    assert ctrl is not None
    names = []
    for c in ctrl.tolist():
        assert model.actuator_trntype[c] == mujoco.mjtTrn.mjTRN_JOINT, c
        full = model.joint(int(model.actuator_trnid[c, 0])).name
        names.append(full.split("/")[-1])
    return ctrl, names


def resolve_ranges(joint_names: list[str],
                   groups: dict[str, tuple[float, float]]) -> torch.Tensor:
    """(n, 2) lo/hi per joint.

    Raises:
        ValueError: If a joint matches no regex key or more than one.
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
    """Scales kp and kd of each actuator by U(lo, hi) of its joint's group.

    kp and kd get independent samples, as in dr.pd_gains.

    Args:
        env: The environment.
        env_ids: Envs to randomise; None = all.
        ranges: Joint-name regex -> (lo, hi).
        asset_cfg: Robot entity.

    Raises:
        TypeError: If an actuator is not a BuiltinPositionActuator.
    """
    asset = env.scene[asset_cfg.name]
    for actuator in asset.actuators:
        if not isinstance(actuator, BuiltinPositionActuator):
            raise TypeError(f"{type(actuator).__name__} not supported")
    env_ids = _all_envs(env, env_ids).to(env.device, dtype=torch.long)
    ctrl, names = ctrl_joint_names(env, asset_cfg.name)
    ctrl = ctrl.to(env.device, dtype=torch.long)
    lohi = resolve_ranges(names, ranges).to(env.device)
    lo, hi = lohi[:, 0], lohi[:, 1]
    shape = (len(env_ids), len(names))
    kp = _uniform(lo, hi, shape, env.device)
    kd = _uniform(lo, hi, shape, env.device)

    gain0 = env.sim.get_default_field("actuator_gainprm")
    bias0 = env.sim.get_default_field("actuator_biasprm")
    e, c = env_ids[:, None], ctrl[None, :]
    env.sim.model.actuator_gainprm[e, c, 0] = gain0[ctrl, 0] * kp
    env.sim.model.actuator_biasprm[e, c, 1] = bias0[ctrl, 1] * kp
    env.sim.model.actuator_biasprm[e, c, 2] = bias0[ctrl, 2] * kd


# Fridge DR.

def seal_tau(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
             scale_range: tuple[float, float],
             action_name: str = "seal") -> None:
    """Samples the seal action's per-env tau_scale from U(scale_range)."""
    term = env.action_manager.get_term(action_name)
    env_ids = _all_envs(env, env_ids)
    lo, hi = scale_range
    term.tau_scale[env_ids] = _uniform(lo, hi, len(env_ids), env.device)


@requires_model_fields("geom_pos", "site_pos")
def handle_height(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
    dz_range: tuple[float, float], geom_names: tuple[str, ...],
    site_name: str, entity: str = "fridge", command_name: str = "motion",
) -> None:
    """Shifts the handle geoms and site by one U(dz_range) per env along z.

    The offset is also written to the motion command's handle_dz.
    """
    asset = env.scene[entity]
    env_ids = _all_envs(env, env_ids).to(env.device, dtype=torch.long)
    geom_local, _ = asset.find_geoms(geom_names, preserve_order=True)
    site_local, _ = asset.find_sites((site_name,))
    geoms = asset.indexing.geom_ids[torch.tensor(geom_local, device=env.device)]
    sites = asset.indexing.site_ids[torch.tensor(site_local, device=env.device)]
    lo, hi = dz_range
    dz = _uniform(lo, hi, len(env_ids), env.device)
    geom_pos0 = env.sim.get_default_field("geom_pos")
    site_pos0 = env.sim.get_default_field("site_pos")
    e = env_ids[:, None]
    env.sim.model.geom_pos[e, geoms[None, :], 2] = (
        geom_pos0[geoms, 2][None, :] + dz[:, None])
    env.sim.model.site_pos[e, sites[None, :], 2] = (
        site_pos0[sites, 2][None, :] + dz[:, None])
    env.command_manager.get_term(command_name).handle_dz[env_ids] = dz


def push_contact_scaled(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]], contact_scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "motion",
) -> None:
    """mjlab push_by_setting_velocity, range x contact_scale in the window.

    Inside the reference contact window the sampled velocity change is scaled
    by contact_scale.
    """
    asset = env.scene[asset_cfg.name]
    vel_w = asset.data.root_link_vel_w[env_ids]
    r = torch.tensor([velocity_range.get(k, (0.0, 0.0)) for k in _PUSH_KEYS],
                     device=env.device)
    dv = r[:, 0] + (r[:, 1] - r[:, 0]) * torch.rand(vel_w.shape,
                                                    device=env.device)
    window = env.command_manager.get_term(command_name).ref_contact_window
    window = window[env_ids]
    scale = torch.where(
        window, torch.full_like(window, contact_scale, dtype=torch.float),
        torch.ones_like(window, dtype=torch.float))
    asset.write_root_link_velocity_to_sim(vel_w + dv * scale[:, None],
                                          env_ids=env_ids)
