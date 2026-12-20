"""G1 29-DOF joint and body order of the motion npz files (MuJoCo order of g1.xml)."""

from __future__ import annotations

G1_JOINTS = tuple(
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
G1_BODIES = ("pelvis",) + tuple(
    "torso_link" if j == "waist_pitch_joint" else j.replace("_joint", "_link")
    for j in G1_JOINTS
)
