"""Domain randomization events (training cfg only).

PLUTO's leg and arm/waist DR are reused unchanged except their dr.pd_gains
terms: in mjlab 1.3 dr.pd_gains ignores SceneEntityCfg(joint_names=...) and
scales every actuator, so each of those terms overwrites the others. They are
replaced by one per_joint_pd_gains term.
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

LEG_JOINTS_RE = (
    r".*_(hip_pitch|hip_roll|hip_yaw|knee|ankle_pitch|ankle_roll)_joint")
WAIST_JOINTS_RE = r"waist_(yaw|roll|pitch)_joint"
PLUTO_BUGGY_GAIN_TERMS = (
    "actuator_gain", "arm_actuator_gain", "waist_actuator_gain")
BOX_MASS_EVENT = "box_mass"
# Training masses stay strictly inside; held-out eval masses (evals/sweep.sh)
# are 0.75-1.25 and 5.5-6.5 kg.
HELDOUT_MASS_KG = (1.25, 5.5)


def _pluto_default(fn, name: str) -> tuple[float, float]:
    return tuple(inspect.signature(fn).parameters[name].default)


def gain_ranges(y: dict | None = None) -> dict[str, tuple[float, float]]:
    """Per-joint kp/kd multiplier ranges for per_joint_pd_gains.

    Args:
        y: Task YAML; defaults to boxcarry.yaml.

    Returns:
        Joint-name regex -> (lo, hi): legs, waist, then one key per arm joint.

    Raises:
        AssertionError: If the leg or waist widths differ from PLUTO's defaults.
    """
    d = (y if y is not None else task_yaml())["dr"]
    leg_default = _pluto_default(
        pluto_leg_dr.add_identified_randomisation, "gain")
    waist_default = _pluto_default(
        pluto_mimic_dr.add_arm_randomisation, "waist_gain")
    assert tuple(d["leg_gain"]) == leg_default
    assert tuple(d["waist_gain"]) == waist_default
    out: dict[str, tuple[float, float]] = {
        LEG_JOINTS_RE: tuple(d["leg_gain"]),
        WAIST_JOINTS_RE: tuple(d["waist_gain"]),
    }
    for joint, rng in arm_gain_dr_ranges().items():
        out[re.escape(joint)] = rng
    return out


def add_events(cfg: ManagerBasedRlEnvCfg, y: dict, curriculum: bool) -> None:
    """Adds PLUTO's robot DR, per-joint gain DR and box mass/friction DR.

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).
        curriculum: Make box mass a reset event whose range the mass curriculum
            sets; otherwise it is sampled once at startup from mass_range_kg.
    """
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
    box = y["box"]
    nominal = float(box["mass_nominal_kg"])
    lo, hi = (float(x) for x in box["mass_range_kg"])
    assert HELDOUT_MASS_KG[0] < lo <= hi < HELDOUT_MASS_KG[1], (lo, hi)
    cfg.events[BOX_MASS_EVENT] = EventTermCfg(
        func=dr.pseudo_inertia, mode="reset" if curriculum else "startup",
        params={
            "alpha_range": mass_alpha_range(lo, hi, nominal),
            "asset_cfg": SceneEntityCfg("box", body_names=(diplo.BOX_BODY,)),
        },
    )
    cfg.events["box_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={
            "ranges": tuple(box["friction_range"]), "operation": "abs",
            "asset_cfg": SceneEntityCfg("box", geom_names=(diplo.BOX_GEOM,)),
        },
    )
    # MuJoCo combines geom friction by max, so the box range only takes effect
    # if the robot side is randomized over the same range.
    upper = [b for b in NONHAND_BODIES + HAND_BODIES
             if "hip" not in b and "knee" not in b]
    cfg.events["upper_body_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={
            "ranges": tuple(y["dr"]["upper_body_friction"]), "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", body_names=tuple(upper)),
        },
    )
    foot_ranges = tuple(cfg.events["foot_friction"].params["ranges"])
    assert foot_ranges == tuple(y["dr"]["foot_friction"])
