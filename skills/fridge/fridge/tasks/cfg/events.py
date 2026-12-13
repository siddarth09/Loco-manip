"""Domain randomisation events (training cfg only; the Eval task has none).

PLUTO's leg and arm/waist DR are reused unchanged except their dr.pd_gains terms: mjlab
dr.pd_gains ignores SceneEntityCfg(joint_names=...) and scales every actuator, so each of
those terms overwrites the others. They are replaced by one per_joint_pd_gains term.
"""

from __future__ import annotations

import inspect
import math
import re

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pluto.mimic import randomisation as pluto_mimic_dr
from pluto.mjlab_g1 import randomisation as pluto_leg_dr

from fridge.assets.fridge import DOOR_BODY, DOOR_JOINT, HANDLE_SITE, handle_geom_names
from fridge.tasks.dr import handle_height, per_joint_pd_gains, push_contact_scaled, seal_tau
from fridge.tasks.links import HAND_BODIES, NONHAND_BODIES
from fridge.tasks.robot import arm_gain_dr_ranges

LEG_JOINTS_RE = r".*_(hip_pitch|hip_roll|hip_yaw|knee|ankle_pitch|ankle_roll)_joint"
WAIST_JOINTS_RE = r"waist_(yaw|roll|pitch)_joint"
PLUTO_BUGGY_GAIN_TERMS = ("actuator_gain", "arm_actuator_gain", "waist_actuator_gain")


def gain_ranges(y: dict) -> dict[str, tuple[float, float]]:
    """Joint-name regex -> (lo, hi) kp/kd multiplier; legs, waist, then one key per arm joint."""
    d = y["dr"]
    assert tuple(d["leg_gain"]) == inspect.signature(
        pluto_leg_dr.add_identified_randomisation).parameters["gain"].default
    assert tuple(d["waist_gain"]) == inspect.signature(
        pluto_mimic_dr.add_arm_randomisation).parameters["waist_gain"].default
    out: dict[str, tuple[float, float]] = {
        LEG_JOINTS_RE: tuple(d["leg_gain"]),
        WAIST_JOINTS_RE: tuple(d["waist_gain"]),
    }
    for j, r in arm_gain_dr_ranges().items():
        out[re.escape(j)] = r
    return out


def add_events(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    d = y["dr"]
    pluto_leg_dr.add_identified_randomisation(cfg)
    pluto_mimic_dr.add_arm_randomisation(cfg)
    for k in PLUTO_BUGGY_GAIN_TERMS:
        assert cfg.events[k].func is dr.pd_gains, k
        del cfg.events[k]
    assert not any(e.func is dr.pd_gains for e in cfg.events.values())
    cfg.events["pd_gains"] = EventTermCfg(
        func=per_joint_pd_gains, mode="startup",
        params={"ranges": gain_ranges(y), "asset_cfg": SceneEntityCfg("robot")},
    )
    upper = [b for b in NONHAND_BODIES + HAND_BODIES if "hip" not in b and "knee" not in b]
    cfg.events["upper_body_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={"ranges": tuple(d["upper_body_friction"]), "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", body_names=tuple(upper))},
    )
    assert tuple(cfg.events["foot_friction"].params["ranges"]) == tuple(d["foot_friction"])

    # Pushes: mjlab tracking interval/range, scaled inside the reference contact window.
    push = cfg.events.pop("push_robot")
    cfg.events["push_robot"] = EventTermCfg(
        func=push_contact_scaled, mode="interval", interval_range_s=push.interval_range_s,
        params={"velocity_range": push.params["velocity_range"],
                "contact_scale": float(d["push_contact_scale"])},
    )

    # Fridge.
    cfg.events["seal_tau"] = EventTermCfg(
        func=seal_tau, mode="reset", params={"scale_range": tuple(d["seal_tau_scale"])})
    cfg.events["hinge_damping"] = EventTermCfg(
        func=dr.joint_damping, mode="reset",
        params={"ranges": tuple(d["hinge_damping_scale"]), "operation": "scale",
                "asset_cfg": SceneEntityCfg("fridge", joint_names=(DOOR_JOINT,))},
    )
    lo, hi = (float(x) for x in d["door_mass_scale"])
    cfg.events["door_mass"] = EventTermCfg(
        func=dr.pseudo_inertia, mode="startup",
        params={"alpha_range": (0.5 * math.log(lo), 0.5 * math.log(hi)),
                "asset_cfg": SceneEntityCfg("fridge", body_names=(DOOR_BODY,))},
    )
    cfg.events["handle_height"] = EventTermCfg(
        func=handle_height, mode="reset",
        params={"dz_range": tuple(d["handle_dz_m"]), "geom_names": handle_geom_names(),
                "site_name": HANDLE_SITE},
    )
