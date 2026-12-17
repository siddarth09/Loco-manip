"""G1 robot cfg: PLUTO identified legs + identified per-joint arm gain.

Legs, waist, armature and frictionloss are unchanged from
pluto/mjlab_g1/g1_identified.py:get_g1_identified_robot_cfg. Arms: per-joint
stiffness * g and damping * g; armature/effort from the upstream motor spec.
Same robot model as box carry.
"""

from __future__ import annotations

import dataclasses
import json
import re
from functools import cache
from pathlib import Path

import yaml
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    G1_ACTUATOR_4010,
    G1_ACTUATOR_5020,
)
from mjlab.entity import EntityCfg
from pluto.mjlab_g1.g1_identified import get_g1_identified_robot_cfg

REPO = Path(__file__).resolve().parents[2]
ROBOT_YAML = Path(__file__).resolve().parent / "config" / "robot.yaml"

# Upstream arm actuator groups replaced by the per-joint arm actuators.
ARM_BASES = (G1_ACTUATOR_5020, G1_ACTUATOR_4010)
NUM_ARM_JOINTS = 14


@cache
def robot_yaml() -> dict:
    """Returns fridge/tasks/config/robot.yaml, parsed once."""
    return yaml.safe_load(ROBOT_YAML.read_text())


@cache
def arm_gain_table() -> dict[str, dict]:
    """Per-joint arm gain fit (fridge/assets/arm_gain_scale.json)."""
    path = REPO / robot_yaml()["arm_gain_file"]
    return json.loads(path.read_text())["joints"]


def arm_gain_scale() -> dict[str, float]:
    """Installed gain per arm joint (gated joints are 1.0)."""
    return {j: float(v["installed"]) for j, v in arm_gain_table().items()}


def arm_gain_dr_ranges() -> dict[str, tuple[float, float]]:
    """Per-joint (lo, hi) multiplicative DR range about the installed gain.

    Credible joints: covers the slope at every pair shift in
    arm_gain_dr_cover_shifts, widened by arm_gain_dr_margin beyond each end.
    Gated joints: the robot.yaml range.
    """
    robot_cfg = robot_yaml()
    margin = float(robot_cfg["arm_gain_dr_margin"])
    shifts = [f"shift{int(k)}" for k in robot_cfg["arm_gain_dr_cover_shifts"]]
    gated = {k: tuple(float(x) for x in v)
             for k, v in robot_cfg["arm_gain_dr_gated"].items()}
    out = {}
    for joint, fit in arm_gain_table().items():
        if fit["credible"]:
            assert joint not in gated, joint
            gain = float(fit["installed"])
            slopes = [float(fit[s]["slope_origin_mean"]) for s in shifts]
            out[joint] = (min(slopes) * (1 - margin) / gain,
                          max(slopes) * (1 + margin) / gain)
        else:
            assert joint in gated, (
                f"{joint} is gated but has no range in robot.yaml")
            out[joint] = gated[joint]
    return out


def _base_for(joint: str) -> BuiltinPositionActuatorCfg:
    hits = [b for b in ARM_BASES
            if any(re.fullmatch(e, joint) for e in b.target_names_expr)]
    assert len(hits) == 1, (joint, len(hits))
    return hits[0]


def _arm_actuators(
    gains: dict[str, float],
) -> tuple[BuiltinPositionActuatorCfg, ...]:
    return tuple(
        dataclasses.replace(
            _base_for(joint),
            target_names_expr=(joint,),
            stiffness=_base_for(joint).stiffness * gain,
            damping=_base_for(joint).damping * gain,
        )
        for joint, gain in gains.items()
    )


def get_fridge_robot_cfg() -> EntityCfg:
    """Identified G1 with identified arm gain; no actuator delay."""
    cfg = get_g1_identified_robot_cfg()
    actuators = cfg.articulation.actuators
    kept = tuple(a for a in actuators if a not in ARM_BASES)
    assert len(kept) == len(actuators) - len(ARM_BASES), (
        "arm groups not found exactly once")
    arms = _arm_actuators(arm_gain_scale())
    assert len(arms) == NUM_ARM_JOINTS
    cfg.articulation = dataclasses.replace(
        cfg.articulation, actuators=arms + kept)
    return cfg


def fridge_action_scale() -> dict[str, float]:
    """0.25 * effort_limit / stiffness per joint, as PLUTO's action scale."""
    scale: dict[str, float] = {}
    for actuator in get_fridge_robot_cfg().articulation.actuators:
        assert isinstance(actuator, BuiltinPositionActuatorCfg)
        assert actuator.effort_limit is not None
        for name in actuator.target_names_expr:
            assert name not in scale, name
            scale[name] = 0.25 * actuator.effort_limit / actuator.stiffness
    return scale
