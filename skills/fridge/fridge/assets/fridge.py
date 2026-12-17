"""Primitive fridge MJCF in frame F (see fridge/data/fridge_geometry.json).

Root body `fridge` (cabinet + upper door, fixed). Child body `door` on hinge
`door_hinge` about +z through the F origin; q > 0 opens (free edge toward +x).
Vertical bar handle on the door front. The seal torque is not in the MJCF:
apply fridge.assets.seal.seal_torque to the hinge dof every step.

    python -m fridge.assets.fridge  # Writes fridge/assets/fridge.xml.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco

ASSETS = Path(__file__).resolve().parent
GEOMETRY_JSON = ASSETS.parent / "data" / "fridge_geometry.json"
DEFAULT_XML = ASSETS / "fridge.xml"

FRIDGE_BODY = "fridge"
DOOR_BODY = "door"
DOOR_JOINT = "door_hinge"
HANDLE_BAR = "handle_bar"
HANDLE_SITE = "handle_grasp"

# Fallback if the json is missing (ParaHome s1 frame 1390).
_GEOM_FALLBACK = {
    "body": {"min": [-0.6007, -0.5373, 0.0038],
             "max": [0.0715, 0.0203, 1.1271]},
    "lower_door": {"min": [-0.0959, -0.5118, 0.0228],
                   "max": [0.0617, 0.0157, 0.7609]},
    "upper_door": {"min": [-0.095, -0.5095, 0.7471],
                   "max": [0.069, 0.0239, 1.1104]},
}


def load_geometry(path: Path = GEOMETRY_JSON) -> dict:
    """Fridge part bounding boxes in F; built-in fallback if path is absent."""
    if path.exists():
        return json.loads(path.read_text())
    return _GEOM_FALLBACK


@dataclass
class FridgeParams:
    """Fridge door, handle and contact parameters (SI units)."""

    # Door.
    door_mass: float = 4.0  # kg
    hinge_damping: float = 1.0  # N*m*s/rad
    hinge_frictionloss: float = 0.5  # N*m
    hinge_armature: float = 0.01  # kg*m^2
    hinge_range_deg: tuple[float, float] = (0.0, 110.0)
    limit_solref: tuple[float, float] = (0.01, 1.0)  # 2*dt at dt=0.005
    # Handle (door frame == F at q=0), m.
    handle_center_z: float = 0.60
    handle_length: float = 0.30  # Bar length.
    handle_gap: float = 0.08  # Clear gap, door face -> bar surface.
    handle_bar_radius: float = 0.015
    handle_dist: float = 0.47  # Bar axis distance from the hinge along -y.
    handle_standoff_inset: float = 0.02  # Standoff centre from the bar end.
    handle_standoff_size: float = 0.01  # Standoff half-size (y, z).
    grasp_z: float = 0.67  # handle_grasp site height.
    # Clearances, m.
    body_door_clearance: float = 0.004  # Cabinet front behind the door back.
    door_upper_clearance: float = 0.004  # Lower door top to upper door bottom.
    # Contact.
    friction: tuple[float, float, float] = (0.8, 0.005, 0.0001)
    geometry: dict = field(default_factory=load_geometry)


def _box(body, name: str, lo, hi, rgba, **kw):
    lo, hi = list(lo), list(hi)
    return body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[(a + b) / 2 for a, b in zip(lo, hi)],
        size=[(b - a) / 2 for a, b in zip(lo, hi)],
        rgba=rgba,
        **kw,
    )


def fridge_spec(p: FridgeParams | None = None) -> mujoco.MjSpec:
    """Builds the fridge MjSpec (cabinet, upper door, hinged door, handle)."""
    p = p or FridgeParams()
    g = p.geometry
    bmin, bmax = g["body"]["min"], g["body"]["max"]
    dmin, dmax = g["lower_door"]["min"], g["lower_door"]["max"]
    umin, umax = g["upper_door"]["min"], g["upper_door"]["max"]

    spec = mujoco.MjSpec()
    spec.modelname = "fridge"
    spec.compiler.degree = False
    white = (0.92, 0.92, 0.9, 1.0)
    grey = (0.75, 0.76, 0.78, 1.0)
    metal = (0.35, 0.35, 0.38, 1.0)
    common = dict(friction=list(p.friction), condim=3)

    fridge = spec.worldbody.add_body(name=FRIDGE_BODY)
    cab_front = dmin[0] - p.body_door_clearance
    _box(fridge, "cabinet", [bmin[0], bmin[1], bmin[2]],
         [cab_front, bmax[1], bmax[2]], grey, mass=60.0, **common)
    u_bot = dmax[2] + p.door_upper_clearance
    _box(fridge, "upper_door", [umin[0], umin[1], u_bot],
         [umax[0], umax[1], umax[2]], white, mass=5.0, **common)

    door = fridge.add_body(name=DOOR_BODY, pos=[0.0, 0.0, 0.0])
    door.add_joint(
        name=DOOR_JOINT,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        pos=[0.0, 0.0, 0.0],
        range=[math.radians(p.hinge_range_deg[0]),
               math.radians(p.hinge_range_deg[1])],
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
        damping=p.hinge_damping,
        frictionloss=p.hinge_frictionloss,
        armature=p.hinge_armature,
        solref_limit=list(p.limit_solref),
    )
    _box(door, "door_panel", dmin, dmax, white, mass=p.door_mass, **common)

    face = dmax[0]
    y = -p.handle_dist
    bar_x = face + p.handle_gap + p.handle_bar_radius
    z0 = p.handle_center_z - p.handle_length / 2
    z1 = p.handle_center_z + p.handle_length / 2
    door.add_geom(
        name=HANDLE_BAR,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[bar_x, y, z0 + p.handle_bar_radius,
                bar_x, y, z1 - p.handle_bar_radius],
        size=[p.handle_bar_radius, 0, 0],
        rgba=metal,
        mass=0.2,
        **common,
    )
    s = p.handle_standoff_size
    for tag, zc in (("bottom", z0 + p.handle_standoff_inset),
                    ("top", z1 - p.handle_standoff_inset)):
        _box(door, f"handle_standoff_{tag}", [face, y - s, zc - s],
             [bar_x, y + s, zc + s], metal, mass=0.05, **common)
    door.add_site(name=HANDLE_SITE, pos=[bar_x, y, p.grasp_z],
                  size=[0.01, 0, 0], rgba=(1, 0, 0, 1))

    spec.add_exclude(bodyname1=FRIDGE_BODY, bodyname2=DOOR_BODY)
    return spec


def handle_geom_names() -> tuple[str, ...]:
    """Geoms of the handle: bar and its two standoffs."""
    return (HANDLE_BAR, "handle_standoff_bottom", "handle_standoff_top")


def hookable_z_range(p: FridgeParams | None = None,
                     hand_radius: float = 0.035) -> tuple[float, float]:
    """z range of a horizontal hand capsule centre between the standoffs."""
    p = p or FridgeParams()
    z0 = (p.handle_center_z - p.handle_length / 2 + p.handle_standoff_inset
          + p.handle_standoff_size)
    z1 = (p.handle_center_z + p.handle_length / 2 - p.handle_standoff_inset
          - p.handle_standoff_size)
    return z0 + hand_radius, z1 - hand_radius


def fridge_xml(p: FridgeParams | None = None) -> str:
    """MJCF XML string of fridge_spec(p)."""
    return fridge_spec(p).to_xml()


def fridge_entity_cfg(p: FridgeParams | None = None,
                      pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
                      rot: tuple[float, float, float, float] = (
                          1.0, 0.0, 0.0, 0.0)):
    """mjlab EntityCfg: fixed (mocap-wrapped) base, unactuated hinge at 0."""
    from mjlab.entity import EntityCfg

    return EntityCfg(
        spec_fn=lambda: fridge_spec(p),
        init_state=EntityCfg.InitialStateCfg(
            pos=pos, rot=rot, joint_pos={DOOR_JOINT: 0.0},
            joint_vel={DOOR_JOINT: 0.0}
        ),
    )


if __name__ == "__main__":
    DEFAULT_XML.write_text(fridge_xml())
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
    print(f"wrote {DEFAULT_XML}  nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom}")
