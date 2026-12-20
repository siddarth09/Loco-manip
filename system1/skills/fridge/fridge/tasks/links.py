"""Robot link groups for fridge contacts (bodies with collision geoms).

HAND + NONHAND + FEET = every robot body with a collision geom in g1.xml;
asserted by check_links().
"""

from __future__ import annotations

import mujoco

HAND_BODIES = (
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)
FEET_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
NONHAND_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "torso_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
)
ALL_COLLISION_BODIES = HAND_BODIES + NONHAND_BODIES + FEET_BODIES
# Bodies of the critic's door-contact force obs.
CONTACT_OBS_BODIES = (
    "torso_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)
# Rubber hand capsule per side (index 0 = left, 1 = right).
HAND_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
HAND_GEOMS = ("left_hand_collision", "right_hand_collision")


def collision_bodies(m: mujoco.MjModel, robot_bodies: set[str],
                     prefix: str = "") -> set[str]:
    """Robot bodies owning a colliding geom, with prefix removed."""
    out = set()
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            b = m.body(m.geom_bodyid[g]).name
            if b in robot_bodies:
                out.add(b.removeprefix(prefix))
    return out


def check_links(m: mujoco.MjModel, robot_bodies: set[str],
                prefix: str = "") -> None:
    """Checks that the link groups cover exactly the robot collision bodies.

    Raises:
        RuntimeError: If the groups and the collision bodies differ.
    """
    groups = set(ALL_COLLISION_BODIES)
    assert len(groups) == len(ALL_COLLISION_BODIES)
    have = collision_bodies(m, robot_bodies, prefix)
    if have != groups:
        raise RuntimeError(f"link groups != collision bodies: {have ^ groups}")
    assert set(CONTACT_OBS_BODIES) <= groups and set(HAND_LINKS) <= groups
