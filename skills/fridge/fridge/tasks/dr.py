"""Per-joint PD gain DR (box-carry copy) and fridge DR events.

per_joint_pd_gains replaces mjlab dr.pd_gains, which ignores SceneEntityCfg(joint_names=...)
(selects every actuator). ctrl -> joint mapping from the compiled model (actuator_trnid).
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


# Fridge DR.

def seal_tau(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
             scale_range: tuple[float, float], action_name: str = "seal") -> None:
    term = env.action_manager.get_term(action_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = scale_range
    term.tau_scale[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)


@requires_model_fields("geom_pos", "site_pos")
def handle_height(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, dz_range: tuple[float, float],
    geom_names: tuple[str, ...], site_name: str, entity: str = "fridge",
    command_name: str = "motion",
) -> None:
    """Shift the handle geoms and site by one U(dz_range) per env along door z."""
    asset = env.scene[entity]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    gl, _ = asset.find_geoms(geom_names, preserve_order=True)
    sl, _ = asset.find_sites((site_name,))
    g = asset.indexing.geom_ids[torch.tensor(gl, device=env.device)]
    s = asset.indexing.site_ids[torch.tensor(sl, device=env.device)]
    lo, hi = dz_range
    dz = lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)
    gp0 = env.sim.get_default_field("geom_pos")
    sp0 = env.sim.get_default_field("site_pos")
    e = env_ids[:, None]
    env.sim.model.geom_pos[e, g[None, :], 2] = gp0[g, 2][None, :] + dz[:, None]
    env.sim.model.site_pos[e, s[None, :], 2] = sp0[s, 2][None, :] + dz[:, None]
    env.command_manager.get_term(command_name).handle_dz[env_ids] = dz


def push_contact_scaled(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor, velocity_range: dict[str, tuple[float, float]],
    contact_scale: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "motion",
) -> None:
    """mjlab push_by_setting_velocity; range x contact_scale inside the reference contact window."""
    asset = env.scene[asset_cfg.name]
    vel_w = asset.data.root_link_vel_w[env_ids]
    r = torch.tensor([velocity_range.get(k, (0.0, 0.0))
                      for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=env.device)
    dv = r[:, 0] + (r[:, 1] - r[:, 0]) * torch.rand(vel_w.shape, device=env.device)
    win = env.command_manager.get_term(command_name).ref_contact_window[env_ids]
    s = torch.where(win, torch.full_like(win, contact_scale, dtype=torch.float),
                    torch.ones_like(win, dtype=torch.float))
    asset.write_root_link_velocity_to_sim(vel_w + dv * s[:, None], env_ids=env_ids)
