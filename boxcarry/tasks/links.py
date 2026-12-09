"""Robot link groups for box contact. Definition and rationale: docs/walkthrough.md (links.py).

Bodies with collision geoms in g1.xml (18) = HAND + NONHAND + FEET; asserted by check_links().
"""

from __future__ import annotations

import mujoco

# Rubber hand capsule (wrist_yaw) and distal-forearm/wrist capsule (wrist_pitch).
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
    "left_shoulder_yaw_link", "left_elbow_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
)
RIGHT_ARM_GRIP_BODIES = (
    "right_shoulder_yaw_link", "right_elbow_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
)


def collision_bodies(m: mujoco.MjModel, robot_bodies: set[str]) -> set[str]:
    out = set()
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            b = m.body(m.geom_bodyid[g]).name
            if b in robot_bodies:
                out.add(b)
    return out


def check_links(m: mujoco.MjModel, robot_bodies: set[str]) -> None:
    groups = set(HAND_BODIES) | set(NONHAND_BODIES) | set(FEET_BODIES)
    assert len(groups) == len(HAND_BODIES) + len(NONHAND_BODIES) + len(FEET_BODIES)
    have = collision_bodies(m, robot_bodies)
    if have != groups:
        raise RuntimeError(f"link groups != collision bodies: {have ^ groups}")
    assert set(CONTACT_OBS_BODIES) <= groups
    assert set(LEFT_ARM_GRIP_BODIES) | set(RIGHT_ARM_GRIP_BODIES) <= set(CONTACT_OBS_BODIES)
