"""Live-demo kitchen layout: where the fridge, box and robot go.

Frames: K = kitchen world (RoboCasa layout frame, metres). F = fridge skill
frame (hinge axis origin, door front toward +x). C = box clip frame (the
DiPLO clip's own world frame). A pose is (x, y, yaw) on the floor plane.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np

SYSTEM2 = Path(__file__).resolve().parents[2]
S2 = SYSTEM2.parent
SYSTEM1 = S2 / "system1"
KITCHEN_DIR = SYSTEM2 / "scene" / "out" / "live_l3_s3"


def _ckpt(env_var: str, default: Path) -> Path:
    """Checkpoint path from env_var if set, else default."""
    return Path(os.environ[env_var]) if os.environ.get(env_var) else default


FRIDGE_CKPT = _ckpt("S2_FRIDGE_CKPT", SYSTEM1 / (
    "skills/fridge/logs/rsl_rl/fridge_g1_teacher/"
    "2026-12-14_13-55-44_M2-train-003/model_47997.pt"))
BOX_CKPT = _ckpt("S2_BOX_CKPT", SYSTEM1 / (
    "skills/boxcarry/logs/rsl_rl/boxcarry_g1_teacher/"
    "2026-12-19_18-44-18_M3-train-007b/model_55000.pt"))
# Walk policies live outside this repository (mjlab and PLUTO training logs).
WALK_CKPT = _ckpt("S2_MJLAB_WALK_CKPT", Path.home() / (
    "mjlab/logs/rsl_rl/g1_velocity/2026-05-07_16-53-26/model_59999.pt"))
PLUTO_WALK_CKPT = _ckpt("S2_PLUTO_WALK_CKPT", Path.home() / (
    "projects25/src/logs/rsl_rl/pluto_g1_velocity_identified/"
    "2026-09-22_08-01-20/model_32000.pt"))

# Train-split clips, 100% success in the trainclips evals
# (system1/evals/results/*__trainclips*).
FRIDGE_CLIP = "s46_1830"
BOX_CLIP = "sub3_largebox_003_original"

# Fridge front-face plane: RoboCasa fridge front minus this (into the housing).
FRIDGE_FRONT_INSET_M = 0.0
# Box clip placement: the clip's final box position lands here, carry
# heading (clip +x) along BOX_CARRY_YAW.
BOX_END_XY = (3.45, -3.15)
BOX_CARRY_YAW = 0.0
ROBOT_SPAWN = (1.2, -3.9, 0.0)


@dataclasses.dataclass(frozen=True)
class Pose2:
    """Planar rigid transform: p_parent = R(yaw) p_child + (x, y)."""

    x: float
    y: float
    yaw: float

    def apply(self, p) -> np.ndarray:
        """Maps [..., 2|3] points from the child to the parent frame."""
        p = np.asarray(p, dtype=float)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        out = p.copy()
        out[..., 0] = c * p[..., 0] - s * p[..., 1] + self.x
        out[..., 1] = s * p[..., 0] + c * p[..., 1] + self.y
        return out

    def compose(self, other: "Pose2") -> "Pose2":
        """self * other."""
        x, y = self.apply(np.array([other.x, other.y]))
        return Pose2(float(x), float(y), wrap(self.yaw + other.yaw))

    def inverse(self) -> "Pose2":
        """Inverse transform: self.compose(self.inverse()) is the identity."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2(-(c * self.x + s * self.y), s * self.x - c * self.y,
                     -self.yaw)

    def quat(self) -> tuple[float, float, float, float]:
        """wxyz yaw quaternion."""
        return (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2))


def wrap(a: float) -> float:
    """Wraps an angle in radians to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q_wxyz) -> float:
    """Yaw (rad) of a wxyz quaternion."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def front_normal(yaw: float) -> np.ndarray:
    """RoboCasa fixture front normal (local -y)."""
    return np.array([math.sin(yaw), -math.cos(yaw)])


def load_kitchen(kitchen_dir: Path = KITCHEN_DIR) -> dict:
    """Reads the exported kitchen.json (fixture ids, poses, sizes)."""
    return json.loads((kitchen_dir / "kitchen.json").read_text())


def fridge_placement(robocasa_fridge: dict, geometry: dict,
                     inset_m: float = FRIDGE_FRONT_INSET_M) -> Pose2:
    """K <- F: our fridge in the RoboCasa fridge's slot.

    The door face (F x = lower_door max x) sits on the RoboCasa fridge's
    front plane (minus inset_m), the cabinet is centred on its lateral axis
    and F +x points along its front normal.

    Args:
        robocasa_fridge: kitchen.json removed_robocasa_fridge record.
        geometry: fridge_geometry.json (F-frame bounding boxes).
        inset_m: Moves the fridge back into the slot.
    """
    yaw = float(robocasa_fridge["yaw"])
    pos = np.asarray(robocasa_fridge["position"][:2], dtype=float)
    depth = float(robocasa_fridge["size"][1])
    n = front_normal(yaw)
    front = pos + n * (depth / 2 - inset_m)
    face_x = float(geometry["lower_door"]["max"][0])
    body = geometry["body"]
    centre_y = 0.5 * (float(body["min"][1]) + float(body["max"][1]))
    f_yaw = math.atan2(n[1], n[0])
    off = Pose2(0.0, 0.0, f_yaw).apply(np.array([face_x, centre_y]))
    t = front - off
    return Pose2(float(t[0]), float(t[1]), f_yaw)


def box_placement(box_end_clip, end_xy=BOX_END_XY,
                  carry_yaw: float = BOX_CARRY_YAW) -> Pose2:
    """K <- C: the clip's final box position lands on end_xy."""
    off = Pose2(0.0, 0.0, carry_yaw).apply(np.asarray(box_end_clip[:2], float))
    return Pose2(float(end_xy[0] - off[0]), float(end_xy[1] - off[1]),
                 carry_yaw)


def fixture_footprints(kitchen: dict, margin: float = 0.0
                       ) -> list[tuple[np.ndarray, float, float, float]]:
    """Floor footprints (centre xy, yaw, half width, half depth) of fixtures
    that reach the floor (counters, cabinet stacks, appliances, housings)."""
    out = []
    for f in kitchen["fixtures"]:
        z = float(f["position"][2])
        w, d, h = (float(v) for v in f["size"])
        if w <= 0 or d <= 0 or z - h / 2 > 0.3:
            continue
        out.append((np.asarray(f["position"][:2], dtype=float),
                    float(f["yaw"]), w / 2 + margin, d / 2 + margin))
    return out
