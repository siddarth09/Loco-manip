"""Domain randomisation events (training cfg only).

PLUTO's leg and arm/waist DR are reused unchanged except their dr.pd_gains terms: mjlab 1.3
dr.pd_gains ignores SceneEntityCfg(joint_names=...) and scales every actuator, so each of
those terms overwrites the others. They are replaced by one per_joint_pd_gains term.
"""

from __future__ import annotations

import inspect
import re

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pluto.mimic import randomisation as pluto_mimic_dr
from pluto.mjlab_g1 import randomisation as pluto_leg_dr

from boxcarry.data import diplo
from boxcarry.tasks.cfg.common import task_yaml
from boxcarry.tasks.curriculum import mass_alpha_range
from boxcarry.tasks.dr import per_joint_pd_gains
from boxcarry.tasks.links import HAND_BODIES, NONHAND_BODIES
from boxcarry.tasks.robot import arm_gain_dr_ranges

LEG_JOINTS_RE = r".*_(hip_pitch|hip_roll|hip_yaw|knee|ankle_pitch|ankle_roll)_joint"
WAIST_JOINTS_RE = r"waist_(yaw|roll|pitch)_joint"
PLUTO_BUGGY_GAIN_TERMS = ("actuator_gain", "arm_actuator_gain", "waist_actuator_gain")
BOX_MASS_EVENT = "box_mass"


def gain_ranges(y: dict | None = None) -> dict[str, tuple[float, float]]:
    """Joint-name regex -> (lo, hi) kp/kd multiplier range; legs, waist, then one key per arm joint."""
    d = (y if y is not None else task_yaml())["dr"]
    # Widths must match PLUTO's defaults (pluto/mjlab_g1/randomisation.py, pluto/mimic/randomisation.py).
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


def add_events(cfg: ManagerBasedRlEnvCfg, y: dict, curriculum: bool) -> None:
    """curriculum=True: box mass is a reset event whose range the mass curriculum sets."""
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
    bx = y["box"]
    m0 = float(bx["mass_nominal_kg"])
    lo, hi = (float(x) for x in bx["mass_range_kg"])
    cfg.events[BOX_MASS_EVENT] = EventTermCfg(
        func=dr.pseudo_inertia, mode="reset" if curriculum else "startup",
        params={
            "alpha_range": mass_alpha_range(lo, hi, m0),
            "asset_cfg": SceneEntityCfg("box", body_names=(diplo.BOX_BODY,)),
        },
    )
    cfg.events["box_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={
            "ranges": tuple(bx["friction_range"]), "operation": "abs",
            "asset_cfg": SceneEntityCfg("box", geom_names=(diplo.BOX_GEOM,)),
        },
    )
    # MuJoCo combines geom friction by max, so the box range needs the robot side randomised too.
    upper = [b for b in NONHAND_BODIES + HAND_BODIES if "hip" not in b and "knee" not in b]
    cfg.events["upper_body_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={
            "ranges": tuple(y["dr"]["upper_body_friction"]), "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", body_names=tuple(upper)),
        },
    )
    assert tuple(cfg.events["foot_friction"].params["ranges"]) == tuple(y["dr"]["foot_friction"])
