"""Student observation terms (no privileged fridge state) and the depth sensor.

Reference placement: the teacher's reference is placed by the fridge transform
E. The student's reference is placed by S = E for mid-task starts (robot starts
at E * ref(t0)) and S = env origin for pre-contact starts (robot starts at
ref(0) + origin), i.e. the reference is anchored to the robot's own start pose.
Terms built from S carry no information about E.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import ObjRef, RayCastSensorCfg
from mjlab.sensor.camera_sensor import CameraSensorCfg
from mjlab.sensor.raycast_sensor import PinholeCameraPatternCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_mul,
    subtract_frame_transforms,
)

from fridge.tasks.cfg.camera import (
    D435_DEPTH_FOVY_DEG,
    D435_POS,
    D435_QUAT,
    HEAD_DEPTH,
)
from fridge.tasks.mdp import cmd, rot6

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def start_frame_ref_anchor_w(
    env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference anchor pose placed by S (see module doc): [n, 3], [n, 4]."""
    command = cmd(env)
    frame = command.gidx
    anchor = command.motion_anchor_body_index
    pos = command.m_body_pos[frame, anchor]
    quat = command.m_body_quat[frame, anchor]
    mid = command.midtask[:, None]
    identity = torch.zeros_like(command.xf_q)
    identity[:, 0] = 1.0
    s_quat = torch.where(mid, command.xf_q, identity)
    s_pos = torch.where(mid, command.xf_t, env.scene.env_origins)
    return quat_apply(s_quat, pos) + s_pos, quat_mul(s_quat, quat)


def motion_anchor_ori_odom(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference anchor orientation (placed by S) in the robot anchor frame.

    Returns:
        rot6 [n, 6].
    """
    command = cmd(env)
    ref_pos, ref_quat = start_frame_ref_anchor_w(env)
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, ref_pos,
        ref_quat)
    return rot6(ori)


def motion_handle_pose_nominal(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reference handle pose in the reference anchor frame (3 + 6).

    Uses the nominal handle height, i.e. ignores the handle-height DR.
    """
    command = cmd(env)
    handle_pos = command.from_door(command.site_D.expand(env.num_envs, 3),
                                   command.ref_door_angle)
    pos, ori = subtract_frame_transforms(
        command.anchor_pos_w, command.anchor_quat_w, handle_pos,
        command.ref_handle_quat_w)
    return torch.cat([pos, rot6(ori)], -1)


@dataclass
class MountedPinholePatternCfg(PinholeCameraPatternCfg):
    """Pinhole rays in the parent body frame via a fixed mount (-z forward)."""

    mount_pos: tuple[float, float, float] = D435_POS
    mount_quat: tuple[float, float, float, float] = D435_QUAT

    def generate_rays(self, mj_model, device):
        """Ray offsets and directions, rows flipped so row 0 is the image top."""
        offsets, dirs = super().generate_rays(mj_model, device)
        # Flip rows so row 0 is the image top (the base pattern starts at -y).
        n = dirs.shape[0]
        dirs = dirs.view(self.height, self.width, 3).flip(0).reshape(n, 3)
        quat = torch.tensor(self.mount_quat, device=device,
                            dtype=dirs.dtype).expand(n, 4)
        pos = torch.tensor(self.mount_pos, device=device,
                           dtype=dirs.dtype).expand(n, 3)
        return offsets + pos, quat_apply(quat, dirs)


def pinhole_cos(width: int, height: int, fovy_deg: float,
                device) -> torch.Tensor:
    """Per-pixel cos(angle to the optical axis) [H, W], row 0 = top.

    Ray distance * cos = z-depth.
    """
    pattern = PinholeCameraPatternCfg(width=width, height=height,
                                      fovy=fovy_deg)
    _, dirs = pattern.generate_rays(None, device)
    return (-dirs[:, 2]).view(height, width).flip(0)


def head_depth_sensor_cfg(backend: str, width: int, height: int,
                          max_m: float) -> CameraSensorCfg | RayCastSensorCfg:
    """Head depth sensor at the D435 mount.

    Args:
        backend: "camera" (rendered depth) or "raycast" (pinhole rays).
        width: Image width in pixels.
        height: Image height in pixels.
        max_m: Normalisation range; rays are cast to 2 * max_m.

    Raises:
        ValueError: For an unknown backend.
    """
    if backend == "camera":
        return CameraSensorCfg(
            name=HEAD_DEPTH, parent_body="robot/torso_link", pos=D435_POS,
            quat=D435_QUAT, fovy=D435_DEPTH_FOVY_DEG, width=width,
            height=height, data_types=("depth",), use_textures=False)
    if backend == "raycast":
        return RayCastSensorCfg(
            name=HEAD_DEPTH,
            frame=ObjRef(type="body", name="torso_link", entity="robot"),
            pattern=MountedPinholePatternCfg(width=width, height=height,
                                             fovy=D435_DEPTH_FOVY_DEG),
            max_distance=max_m * 2.0, exclude_parent_body=True)
    raise ValueError(f"depth backend {backend!r}")


class HeadDepth(ManagerTermBase):
    """Normalised head z-depth, frame stack [n, K, H, W], newest first.

    params: backend, width, height, min_m, max_m, frames, noise_std_m,
    dropout_prob, ablation (None | zero | freeze).
    Value = clip(z, min_m, max_m) / max_m; no return or z > max_m -> 1;
    dropout holes -> 0. Fresh envs (after reset) fill the whole stack with
    their first frame.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        params = cfg.params
        self.backend = params["backend"]
        self.width = int(params["width"])
        self.height = int(params["height"])
        self.frames = int(params["frames"])
        self.min_m, self.max_m = float(params["min_m"]), float(params["max_m"])
        self.noise = float(params.get("noise_std_m", 0.0))
        self.dropout = float(params.get("dropout_prob", 0.0))
        self.ablation = params.get("ablation")
        shape = (env.num_envs, self.frames, self.height, self.width)
        self.buf = torch.ones(shape, device=env.device)
        self.frozen = torch.ones(shape, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool,
                                device=env.device)
        self.stamp: int | None = None
        self.cos = None
        if self.backend == "raycast":
            self.cos = pinhole_cos(self.width, self.height,
                                   D435_DEPTH_FOVY_DEG, env.device)

    def reset(self, env_ids=None) -> None:
        """Clears per-env buffers of env_ids (all if None)."""
        self.fresh[env_ids if env_ids is not None else slice(None)] = True

    def raw_z(self, env: ManagerBasedRlEnv
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (z-depth [n, H, W] in metres, valid mask)."""
        sensor = env.scene[HEAD_DEPTH]
        if self.backend == "camera":
            z = sensor.data.depth[..., 0]
            return z, z > 0
        dist = sensor.data.distances.view(-1, self.height, self.width)
        return dist * self.cos, dist >= 0

    def frame(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Current normalised frame [n, H, W], with train-time noise."""
        z, valid = self.raw_z(env)
        z = torch.where(valid, z, torch.full_like(z, self.max_m))
        if self.noise > 0:
            z = z + self.noise * torch.randn_like(z)
        x = z.clamp(self.min_m, self.max_m) / self.max_m
        if self.dropout > 0:
            holes = torch.rand_like(x) < self.dropout
            x = torch.where(holes, torch.zeros_like(x), x)
        return x

    def __call__(self, env: ManagerBasedRlEnv, **_) -> torch.Tensor:
        step = env.common_step_counter
        new_step = step != self.stamp
        if new_step or self.fresh.any():
            frame = self.frame(env)
            if new_step:
                if self.frames > 1:
                    self.buf[:, 1:] = self.buf[:, :-1].clone()
                self.buf[:, 0] = frame
            fresh = self.fresh
            if fresh.any():
                self.buf[fresh] = frame[fresh][:, None].expand(
                    -1, self.frames, -1, -1)
                self.frozen[fresh] = self.buf[fresh]
                self.fresh[:] = False
            self.stamp = step
        if self.ablation == "zero":
            return torch.zeros_like(self.buf)
        if self.ablation == "freeze":
            return self.frozen.clone()
        return self.buf.clone()


def hfov_deg(width: int, height: int,
             fovy_deg: float = D435_DEPTH_FOVY_DEG) -> float:
    """Horizontal FOV [deg] of a pinhole image with vertical FOV fovy_deg."""
    half = math.tan(math.radians(fovy_deg) / 2) * width / height
    return math.degrees(2 * math.atan(half))
