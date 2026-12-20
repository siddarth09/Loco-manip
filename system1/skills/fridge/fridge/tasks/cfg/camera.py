"""Head depth camera at the G1's D435 mount.

Mount from the Unitree g1_29dof URDF d435_joint (parent torso_link).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor.camera_sensor import CameraSensorCfg

HEAD_DEPTH = "head_depth"
D435_POS = (0.0576235, 0.01753, 0.42987)
# Looks along torso +x, pitched down 0.8308 rad (URDF rpy 0 0.8308 0).
D435_QUAT = (0.659252, 0.255707, -0.255707, -0.659252)
D435_DEPTH_FOVY_DEG = 58.0


def add_head_depth_camera(cfg: ManagerBasedRlEnvCfg, width: int = 160,
                          height: int = 90, rgb: bool = False) -> None:
    """Adds the head camera sensor to cfg.

    The 160x90 default at fovy 58 gives ~89 deg horizontal, close to the D435
    depth FOV (87 x 58).

    Args:
        cfg: Env cfg, modified in place.
        width: Image width in pixels.
        height: Image height in pixels.
        rgb: Also render RGB.
    """
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (
        CameraSensorCfg(
            name=HEAD_DEPTH,
            parent_body="robot/torso_link",
            pos=D435_POS,
            quat=D435_QUAT,
            fovy=D435_DEPTH_FOVY_DEG,
            width=width,
            height=height,
            data_types=("depth", "rgb") if rgb else ("depth",),
        ),
    )
