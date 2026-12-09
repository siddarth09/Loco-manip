"""G1 robot cfg: PLUTO identified legs + identified per-joint arm gain.

Legs, waist, armature, frictionloss: unchanged from
pluto/mjlab_g1/g1_identified.py:get_g1_identified_robot_cfg.
Arms: per-joint stiffness*g, damping*g (same form as _leg_actuators there);
armature/effort from the upstream motor spec, frictionloss/damping from g1.xml
(upstream groups leave them None), i.e. identical to PLUTO's arms.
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

# Upstream arm groups that the per-joint arm actuators replace.
ARM_BASES = (G1_ACTUATOR_5020, G1_ACTUATOR_4010)


@cache
def robot_yaml() -> dict:
    return yaml.safe_load(ROBOT_YAML.read_text())


@cache
def arm_gain_table() -> dict[str, dict]:
    # Source: boxcarry/assets/arm_gain_scale.json, from pluto/sysid/data/arm_chirp_{0,1}.
    path = REPO / robot_yaml()["arm_gain_file"]
    return json.loads(path.read_text())["joints"]


def arm_gain_scale() -> dict[str, float]:
    """Installed gain per arm joint (gated joints are 1.0)."""
    return {j: float(v["installed"]) for j, v in arm_gain_table().items()}


def arm_gain_dr_ranges() -> dict[str, tuple[float, float]]:
    """Per-joint (lo, hi) multiplicative DR range about the installed gain.

    Credible joints: covers the slope at every pair shift in arm_gain_dr_cover_shifts,
    widened by arm_gain_dr_margin beyond each end. Gated joints: robot.yaml range.
    """
    y = robot_yaml()
    margin = float(y["arm_gain_dr_margin"])
    shifts = [f"shift{int(k)}" for k in y["arm_gain_dr_cover_shifts"]]
    gated = {k: tuple(float(x) for x in v) for k, v in y["arm_gain_dr_gated"].items()}
    out = {}
    for j, v in arm_gain_table().items():
        if v["credible"]:
            assert j not in gated, j
            g = float(v["installed"])
            slopes = [float(v[s]["slope_origin_mean"]) for s in shifts]
            out[j] = (min(slopes) * (1 - margin) / g, max(slopes) * (1 + margin) / g)
        else:
            assert j in gated, f"{j} is gated but has no range in robot.yaml"
            out[j] = gated[j]
    return out


def _base_for(joint: str) -> BuiltinPositionActuatorCfg:
    hits = [
        b for b in ARM_BASES
        if any(re.fullmatch(e, joint) for e in b.target_names_expr)
    ]
    assert len(hits) == 1, (joint, len(hits))
    return hits[0]


def _arm_actuators(gains: dict[str, float]) -> tuple[BuiltinPositionActuatorCfg, ...]:
    return tuple(
        dataclasses.replace(
            _base_for(j),
            target_names_expr=(j,),
            stiffness=_base_for(j).stiffness * g,
            damping=_base_for(j).damping * g,
        )
        for j, g in gains.items()
    )


def get_boxcarry_robot_cfg() -> EntityCfg:
    """Identified G1 with identified arm gain. No delay; delay is a task concern."""
    cfg = get_g1_identified_robot_cfg()
    acts = cfg.articulation.actuators
    kept = tuple(a for a in acts if a not in ARM_BASES)
    assert len(kept) == len(acts) - len(ARM_BASES), "arm groups not found exactly once"
    arms = _arm_actuators(arm_gain_scale())
    assert len(arms) == 14
    cfg.articulation = dataclasses.replace(cfg.articulation, actuators=arms + kept)
    return cfg


def boxcarry_action_scale() -> dict[str, float]:
    """0.25*effort_limit/stiffness per actuator, as pluto identified_action_scale."""
    scale: dict[str, float] = {}
    for a in get_boxcarry_robot_cfg().articulation.actuators:
        assert isinstance(a, BuiltinPositionActuatorCfg)
        assert a.effort_limit is not None
        for name in a.target_names_expr:
            assert name not in scale, name
            scale[name] = 0.25 * a.effort_limit / a.stiffness
    return scale
