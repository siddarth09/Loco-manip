"""DiPLO dataset access: names, order checks, replay model.

Order source: dataset card (boxcarry/data/diplo/README.md, "Joint order", "Body order").
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CFG_PATH = Path(__file__).resolve().parent / "diplo.yaml"

# Card order, MuJoCo order, suffix _joint.
DIPLO_JOINTS = tuple(
    f"{j}_joint"
    for j in (
        "left_hip_pitch left_hip_roll left_hip_yaw left_knee left_ankle_pitch left_ankle_roll "
        "right_hip_pitch right_hip_roll right_hip_yaw right_knee right_ankle_pitch right_ankle_roll "
        "waist_yaw waist_roll waist_pitch "
        "left_shoulder_pitch left_shoulder_roll left_shoulder_yaw left_elbow left_wrist_roll "
        "left_wrist_pitch left_wrist_yaw "
        "right_shoulder_pitch right_shoulder_roll right_shoulder_yaw right_elbow right_wrist_roll "
        "right_wrist_pitch right_wrist_yaw"
    ).split()
)
# pelvis, then <joint>_link per joint, torso_link in place of waist_pitch_link.
DIPLO_BODIES = ("pelvis",) + tuple(
    "torso_link" if j == "waist_pitch_joint" else j.replace("_joint", "_link")
    for j in DIPLO_JOINTS
)

ORIGINAL_RE = re.compile(r"^(sub[0-9]+)_largebox_([0-9]+)_original$")
DIR_RE = re.compile(r"^(sub[0-9]+_largebox_[0-9]+_original)(?:__(.+))?$")

BOX_BODY = "box"
BOX_GEOM = "box_geom"


@cache
def cfg() -> dict:
    return yaml.safe_load(CFG_PATH.read_text())


def path(key: str) -> Path:
    return REPO / cfg()[key]


def box_half_extents() -> tuple[float, float, float]:
    h = tuple(float(x) for x in cfg()["box_half_extents"])
    assert len(h) == 3
    return h  # type: ignore[return-value]


@cache
def meta() -> dict:
    return json.loads((path("diplo_dir") / "metadata" / "conversion_meta.json").read_text())


def parse_dir(name: str) -> tuple[str, str, str]:
    """dir name -> (subject, original clip name, augmentation or 'identity')."""
    m = DIR_RE.match(name)
    assert m, name
    orig = m.group(1)
    sub = ORIGINAL_RE.match(orig)
    assert sub, orig
    return sub.group(1), orig, m.group(2) or "identity"


def index_maps(joint_names: list[str], body_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Entity-order index into DiPLO arrays: x_entity = x_diplo[..., idx]. Fails on mismatch."""
    if sorted(joint_names) != sorted(DIPLO_JOINTS):
        raise RuntimeError(f"joint sets differ: {set(joint_names) ^ set(DIPLO_JOINTS)}")
    if sorted(body_names) != sorted(DIPLO_BODIES):
        raise RuntimeError(f"body sets differ: {set(body_names) ^ set(DIPLO_BODIES)}")
    j = np.array([DIPLO_JOINTS.index(n) for n in joint_names])
    b = np.array([DIPLO_BODIES.index(n) for n in body_names])
    return j, b


def add_box(spec: mujoco.MjSpec, mass: float = 3.0) -> None:
    """Free box primitive; body frame == DiPLO object frame."""
    body = spec.worldbody.add_body(name=BOX_BODY)
    body.add_freejoint(name="box_joint")
    body.add_geom(
        name=BOX_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=box_half_extents(),
        mass=mass,
        rgba=(0.85, 0.6, 0.3, 1.0),
    )


@cache
def replay_model() -> mujoco.MjModel:
    """Identified robot + floor + box, CPU, for kinematic replay."""
    from boxcarry.tasks.robot import get_boxcarry_robot_cfg

    spec = get_boxcarry_robot_cfg().spec_fn()
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05)
    )
    add_box(spec)
    return spec.compile()


def model_names(m: mujoco.MjModel) -> tuple[list[str], list[str]]:
    """Robot hinge joints and robot bodies, MuJoCo order (no world, no box)."""
    joints = [
        m.joint(i).name for i in range(m.njnt)
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    bodies = [m.body(i).name for i in range(1, m.nbody) if m.body(i).name != BOX_BODY]
    return joints, bodies
