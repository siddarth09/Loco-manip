"""MjSpec builders for the live kitchen: static kitchen entity and previews."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from s2sys.live import layout

KITCHEN_XML = layout.KITCHEN_DIR / "kitchen.xml"
_LIGHTS = ((1.5, -1.5, 2.6), (3.5, -1.5, 2.6), (1.5, -3.8, 2.6),
           (3.5, -3.8, 2.6))


def downscale_textures(spec: mujoco.MjSpec, max_side: int) -> int:
    """Replaces file-backed 2D textures larger than `max_side` by in-memory
    downscaled copies. Returns the number of textures changed."""
    changed = 0
    for tex in spec.textures:
        if not tex.file or tex.type != mujoco.mjtTexture.mjTEXTURE_2D:
            continue
        img = Image.open(tex.file).convert("RGB")
        if max(img.size) <= max_side:
            continue
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * scale)),
                          max(1, round(img.height * scale))),
                         Image.Resampling.LANCZOS)
        tex.file = ""
        tex.width, tex.height, tex.nchannel = img.width, img.height, 3
        tex.data = np.asarray(img, dtype=np.uint8).tobytes()
        changed += 1
    return changed


def kitchen_spec(path: Path = KITCHEN_XML,
                 max_texture: int | None = None) -> mujoco.MjSpec:
    """Static fixtures-only RoboCasa kitchen plus ceiling lights.

    Args:
        max_texture: If set, 2D textures are downscaled to this side length
            (RoboCasa ships 2048^2 textures, 336 MB in total).
    """
    spec = mujoco.MjSpec.from_file(str(path))
    if max_texture:
        downscale_textures(spec, max_texture)
    for i, pos in enumerate(_LIGHTS):
        spec.worldbody.add_light(
            name=f"ceiling_{i}", pos=pos, dir=(0, 0, -1),
            diffuse=(0.12, 0.12, 0.12), specular=(0.0, 0.0, 0.0),
            castshadow=i == 0)
    return spec


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def preview_spec(fridge: layout.Pose2, fridge_spec: mujoco.MjSpec,
                 box_spec: mujoco.MjSpec, box_pos, box_yaw: float,
                 door_q: float = 0.0,
                 markers: dict[str, tuple[float, float, float]] | None = None,
                 ) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Kitchen + fridge at `fridge` + box, for CPU rendering and checks.

    Args:
        markers: name -> (x, y, yaw) poses drawn as arrows on the floor.
    """
    spec = kitchen_spec()
    spec.worldbody.add_geom(
        name="floor_plane", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.05), rgba=(0, 0, 0, 0))
    frame = spec.worldbody.add_frame(
        pos=[fridge.x, fridge.y, 0.0], quat=_yaw_quat(fridge.yaw))
    spec.attach(fridge_spec, prefix="fridge/", frame=frame)
    frame = spec.worldbody.add_frame(
        pos=[float(v) for v in box_pos], quat=_yaw_quat(box_yaw))
    spec.attach(box_spec, prefix="box/", frame=frame)
    for name, (x, y, yaw) in (markers or {}).items():
        body = spec.worldbody.add_body(name=f"marker_{name}", pos=[x, y, 0.01],
                                       quat=_yaw_quat(yaw))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.12, 0.005, 0],
                      rgba=(0.1, 0.4, 0.9, 0.8), contype=0, conaffinity=0)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.02, 0.006],
                      pos=[0.12, 0, 0], rgba=(0.9, 0.1, 0.1, 0.9),
                      contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                            "fridge/door_hinge")
    data.qpos[model.jnt_qposadr[jid]] = door_q
    mujoco.mj_forward(model, data)
    return model, data


def render(model: mujoco.MjModel, data: mujoco.MjData, lookat, distance: float,
           azimuth: float, elevation: float, width: int = 960,
           height: int = 720) -> np.ndarray:
    """Free-camera RGB render; collision geom group 3 hidden."""
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        opt = mujoco.MjvOption()
        renderer.update_scene(data, camera=cam, scene_option=opt)
        return renderer.render()
