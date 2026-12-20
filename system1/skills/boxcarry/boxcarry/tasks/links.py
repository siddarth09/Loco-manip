"""Robot link groups for box contact (rationale: docs/walkthrough.md, links.py).

The bodies with collision geoms in g1.xml (18) are HAND + NONHAND + FEET,
asserted by check_links().
"""

from __future__ import annotations

import mujoco

# Rubber-hand capsule (wrist_yaw), distal forearm/wrist capsule (wrist_pitch).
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
# Contact-force observation: forearm, upper arm, torso, wrist, hand.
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

# Grip reward: per-side arm links (upper arm, forearm, wrist, hand).
LEFT_ARM_GRIP_BODIES = (
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
)
RIGHT_ARM_GRIP_BODIES = (
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)


def collision_bodies(m: mujoco.MjModel, robot_bodies: set[str]) -> set[str]:
    """Names of robot_bodies that own at least one colliding geom."""
    out = set()
    for geom in range(m.ngeom):
        if m.geom_contype[geom] or m.geom_conaffinity[geom]:
            body = m.body(m.geom_bodyid[geom]).name
            if body in robot_bodies:
                out.add(body)
    return out


def check_links(m: mujoco.MjModel, robot_bodies: set[str]) -> None:
    """Asserts the link groups partition the robot's collision bodies.

    Raises:
        RuntimeError: If the groups differ from the collision bodies.
        AssertionError: If groups overlap or obs/grip groups are not subsets.
    """
    groups = set(HAND_BODIES) | set(NONHAND_BODIES) | set(FEET_BODIES)
    assert len(groups) == (
        len(HAND_BODIES) + len(NONHAND_BODIES) + len(FEET_BODIES))
    have = collision_bodies(m, robot_bodies)
    if have != groups:
        raise RuntimeError(
            f"link groups != collision bodies: {have ^ groups}")
    assert set(CONTACT_OBS_BODIES) <= groups
    grip = set(LEFT_ARM_GRIP_BODIES) | set(RIGHT_ARM_GRIP_BODIES)
    assert grip <= set(CONTACT_OBS_BODIES)
