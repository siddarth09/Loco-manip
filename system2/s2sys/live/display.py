"""CPU mirror of the active env for the live viewer and mp4 recording.

All live envs share one qpos/mocap layout, so a single CPU MjModel (taken
from one env) shows whichever env is running.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import mujoco
import numpy as np

VIDEO_SIZE = (960, 540)
VIDEO_FPS = 25
ROOM_CENTRE = np.array([2.4, -2.6])


def _hide_terrain(model: mujoco.MjModel) -> None:
    """The kitchen floor is drawn; mjlab's collision plane is hidden."""
    for g in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                 model.geom_bodyid[g]) or ""
        if body == "terrain" or body.startswith("terrain/"):
            model.geom_matid[g] = -1
            model.geom_rgba[g, 3] = 0.0


class Display:
    """Mirrors env state into a CPU MjData; native viewer and/or mp4 frames.

    Args:
        model: CPU MjModel of any live env (copied).
        viewer: "native" (mujoco.viewer passive window), "viser" or "none".
        video: mp4 path, or None.
        realtime: Pace the native viewer to sim time (x speed).
    """

    def __init__(self, model: mujoco.MjModel, viewer: str = "none",
                 video: Path | None = None, realtime: bool = True,
                 speed: float = 1.0, step_dt: float = 0.02):
        self.model = copy.deepcopy(model)
        _hide_terrain(self.model)
        self.model.vis.headlight.diffuse[:] = 0.35
        self.model.vis.headlight.ambient[:] = 0.25
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth,
                                              VIDEO_SIZE[0])
        self.model.vis.global_.offheight = max(
            self.model.vis.global_.offheight, VIDEO_SIZE[1])
        self.data = mujoco.MjData(self.model)
        self.step_dt = step_dt
        self.realtime = realtime
        self.speed = speed
        self.caption = ""
        self.frames: list[np.ndarray] = []
        self.video = video
        self._n = 0
        self._t_wall = None
        self._cam_az = None
        self._pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                         "robot/pelvis")
        self._renderer = None
        if video is not None:
            self._renderer = mujoco.Renderer(self.model, height=VIDEO_SIZE[1],
                                             width=VIDEO_SIZE[0])
        self._viewer = None
        self._viser = None
        if viewer == "native":
            from mujoco import viewer as mj_viewer

            self._viewer = mj_viewer.launch_passive(
                self.model, self.data, show_left_ui=False,
                show_right_ui=False)
            with self._viewer.lock():
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._viewer.cam.trackbodyid = self._pelvis
                self._viewer.cam.distance = 3.5
                self._viewer.cam.elevation = -25.0
                self._viewer.cam.azimuth = 135.0
        elif viewer == "viser":
            self._viser = _ViserMirror(self.model, self.data)

    @property
    def open(self) -> bool:
        """False once the native viewer window is closed."""
        return self._viewer is None or self._viewer.is_running()

    def update(self, env) -> None:
        """Copies env 0's state and pushes a viewer/video frame."""
        sim = env.sim.data
        self.data.qpos[:] = sim.qpos[0].cpu().numpy()
        self.data.qvel[:] = sim.qvel[0].cpu().numpy()
        if self.model.nmocap:
            self.data.mocap_pos[:] = sim.mocap_pos[0].cpu().numpy()
            self.data.mocap_quat[:] = sim.mocap_quat[0].cpu().numpy()
        mujoco.mj_forward(self.model, self.data)
        self._n += 1
        if self._viewer is not None:
            self._viewer.sync()
            self._pace()
        if self._viser is not None:
            self._viser.sync()
            self._pace()
        if self._renderer is not None and self._n % max(
                1, round(1.0 / (VIDEO_FPS * self.step_dt))) == 0:
            self.frames.append(self._render())

    def _pace(self) -> None:
        if not self.realtime:
            return
        now = time.time()
        if self._t_wall is None:
            self._t_wall = now
        self._t_wall += self.step_dt / self.speed
        if self._t_wall > now:
            time.sleep(self._t_wall - now)
        else:
            self._t_wall = now

    def _render(self) -> np.ndarray:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        p = self.data.xpos[self._pelvis]
        d = p[:2] - ROOM_CENTRE
        az = math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(
            d) > 0.5 else 45.0
        if self._cam_az is None:
            self._cam_az = az
        delta = (az - self._cam_az + 180.0) % 360.0 - 180.0
        self._cam_az += 0.03 * delta
        cam.lookat[:] = (p[0], p[1], 0.7)
        cam.azimuth = self._cam_az
        cam.elevation = -32.0
        cam.distance = _inside_room(cam.lookat, self._cam_az, -32.0, 4.0)
        self._renderer.update_scene(self.data, camera=cam)
        img = self._renderer.render()
        return _caption(img, self.caption) if self.caption else img

    def render_view(self, lookat, distance: float, azimuth: float,
                    elevation: float, size=(800, 600)) -> np.ndarray:
        """One free-camera image of the current state (perception views)."""
        w, h = size
        with mujoco.Renderer(self.model, height=h, width=w) as r:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = (distance, azimuth,
                                                        elevation)
            r.update_scene(self.data, camera=cam)
            return r.render()

    def write_video(self) -> Path | None:
        """Writes the recorded frames to the mp4 path; returns it, or None if nothing was recorded."""
        if self.video is None or not self.frames:
            return None
        import imageio

        self.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(self.video, self.frames, fps=VIDEO_FPS,
                        macro_block_size=1)
        return self.video

    def close(self) -> None:
        """Releases the offscreen renderer and the viewer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def _inside_room(lookat, az_deg: float, el_deg: float, dist: float,
                 lo=(0.25, -4.95), hi=(4.95, -0.25)) -> float:
    """Largest orbit distance <= dist keeping the camera inside the walls."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    back = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)])
    for d in np.linspace(dist, 1.0, 31):
        xy = np.asarray(lookat[:2]) + d * back
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]:
            return float(d)
    return 1.0


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=20)
    lines = text.split("\n")
    h = 26 * len(lines) + 10
    draw.rectangle([0, 0, im.width, h], fill=(0, 0, 0))
    for i, line in enumerate(lines):
        draw.text((10, 5 + 26 * i), line, fill=(255, 255, 255), font=font)
    return np.asarray(im)


class _ViserMirror:
    """Browser view through mjlab's viser scene (http://localhost:8080)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        import viser
        from mjviser import ViserMujocoScene

        self.server = viser.ViserServer(label="s2 live")
        self.data = data
        self.scene = ViserMujocoScene(self.server, model, num_envs=1)
        self.scene.create_scene_gui(camera_distance=4.0)

    def sync(self) -> None:
        """Pushes the mirrored MjData to the viser scene."""
        self.scene.update_from_mjdata(self.data)
