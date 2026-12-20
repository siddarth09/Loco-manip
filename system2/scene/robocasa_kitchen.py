"""Builds a RoboCasa kitchen with a fridge, renders views and exports scene state.

Outputs PNG views plus a ground-truth ``scene.json`` used as the reference for
the System 2 VLM scene description.

Example:
    MUJOCO_GL=egl system2/.venv-robocasa/bin/python \
        system2/scene/robocasa_kitchen.py --layout 11 --style 34 --seed 0 \
        --out system2/scene/out/l11_s34_seed0
"""

import argparse
import dataclasses
import json
import os
import pathlib
from typing import Any
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import mujoco
import numpy as np
import PIL.Image
import robosuite

import robocasa  # noqa: F401  Registers kitchen envs with robosuite.
from robocasa.environments.kitchen.atomic.kitchen_doors import OpenFridge
from robocasa.models import fixtures
from robocasa.models.fixtures import FixtureType

EYE_HEIGHT_M = 1.25  # Unitree G1 head camera height.
SETTLE_STEPS = 20
COLLISION_GROUP = 0  # robosuite convention; visual meshes are group 1.
WALL_GROUP = 4  # Wall geoms are moved here so views can toggle them.
FOVY_DEG = 60.0  # Wider than MuJoCo's 45 deg default; closer to a head camera.
EXTRA_COUNTER_OBJECTS = 2
BOX_HALF_EXTENTS_M = (0.168, 0.168, 0.170)  # system1 boxcarry diplo.yaml.
BOX_RGBA = (0.62, 0.45, 0.27, 1.0)
BOX_NAME = "s2_box_0"
# Box floor offset from the fridge centre in the fridge frame: (+x lateral, front).
BOX_FRONT_OFFSETS_M = (0.9, 1.1, 1.3)
BOX_LATERAL_OFFSETS_M = (-0.7, 0.7, -0.9, 0.9)
BOX_CLEARANCE_M = 0.10

# Checked in order; first match wins (e.g. Stovetop before Stove, Drawer before Cabinet).
_FIXTURE_CATEGORIES = (
    (fixtures.Fridge, "fridge"),
    (fixtures.Sink, "sink"),
    (fixtures.Stovetop, "stovetop"),
    (fixtures.Stove, "stove"),
    (fixtures.Oven, "oven"),
    (fixtures.Microwave, "microwave"),
    (fixtures.Dishwasher, "dishwasher"),
    (fixtures.CoffeeMachine, "coffee_machine"),
    (fixtures.ToasterOven, "toaster_oven"),
    (fixtures.Toaster, "toaster"),
    (fixtures.Blender, "blender"),
    (fixtures.StandMixer, "stand_mixer"),
    (fixtures.ElectricKettle, "electric_kettle"),
    (fixtures.DishRack, "dish_rack"),
    (fixtures.Hood, "hood"),
    (fixtures.Stool, "stool"),
    (fixtures.Counter, "counter"),
    (fixtures.Drawer, "drawer"),
    (fixtures.OpenCabinet, "shelf"),
    (fixtures.SingleCabinet, "cabinet"),
    (fixtures.HingeCabinet, "cabinet"),
    (fixtures.Window, "window"),
)
_ENCLOSING_CATEGORIES = frozenset(
    {"fridge", "cabinet", "drawer", "microwave", "oven", "dishwasher", "toaster_oven"}
)
_DOOR_CATEGORIES = frozenset(
    {"fridge", "cabinet", "microwave", "oven", "dishwasher", "toaster_oven"}
)


class FridgeKitchen(OpenFridge):
    """OpenFridge scene with extra counter objects; fridge door starts closed.

    With ``with_box=True`` a static cardboard box (box-carry box size) is
    placed on the floor in front of the fridge, clear of fixture footprints.
    """

    def __init__(self, *args, with_box: bool = False, **kwargs):
        self.with_box = with_box
        self.box_pos: np.ndarray | None = None
        super().__init__(*args, **kwargs)

    def _load_model(self, *args, **kwargs):
        super()._load_model(*args, **kwargs)
        if self.with_box:
            self.box_pos = place_box(self)
            add_box_body(self.model.worldbody, self.box_pos)

    def _get_obj_cfgs(self) -> list[dict[str, Any]]:
        cfgs = super()._get_obj_cfgs()
        counter = self.get_fixture(FixtureType.COUNTER, ref=self.fxtr)
        for i in range(EXTRA_COUNTER_OBJECTS):
            cfgs.append(
                dict(
                    name=f"extra_counter_{i + 1}",
                    obj_groups=("fruit", "vegetable", "drink", "dairy"),
                    graspable=True,
                    placement=dict(
                        fixture=counter,
                        sample_region_kwargs=dict(ref=self.fxtr),
                        size=(1.0, 0.50),
                        pos=(None, -1.0),
                        offset=(0.0, 0.10),
                    ),
                )
            )
        return cfgs


def _footprint_hit(xy: np.ndarray, fixture, margin: float) -> bool:
    """True if a box at xy overlaps the fixture's rotated footprint."""
    c, s = np.cos(fixture.rot), np.sin(fixture.rot)
    d = xy - np.asarray(fixture.pos[:2])
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    reach = max(BOX_HALF_EXTENTS_M[:2]) * np.sqrt(2.0) + margin
    return bool(
        abs(local[0]) < fixture.width / 2 + reach
        and abs(local[1]) < fixture.depth / 2 + reach
    )


def place_box(env) -> np.ndarray:
    """First free floor point in front of the fridge, as [x, y, z_centre]."""
    fridge = env.fxtr
    normal = front_normal(fridge.rot)
    lateral = np.array([np.cos(fridge.rot), np.sin(fridge.rot)])
    floor = (fixtures.Wall, fixtures.Floor)
    solid = [
        f
        for f in env.fixtures.values()
        if not isinstance(f, floor) and fixture_category(f) is not None
    ]
    for front in BOX_FRONT_OFFSETS_M:
        for side in BOX_LATERAL_OFFSETS_M:
            xy = np.asarray(fridge.pos[:2]) + front * normal[:2] + side * lateral
            if not any(_footprint_hit(xy, f, BOX_CLEARANCE_M) for f in solid):
                return np.array([*xy, BOX_HALF_EXTENTS_M[2]])
    raise RuntimeError("no free floor spot for the box in front of the fridge")


def add_box_body(worldbody, pos: np.ndarray) -> None:
    """Static visual box (group 1, no contacts) on the floor."""
    body = ET.SubElement(worldbody, "body", name=BOX_NAME, pos=_xml_vec(pos))
    ET.SubElement(
        body,
        "geom",
        name=f"{BOX_NAME}_geom",
        type="box",
        size=_xml_vec(BOX_HALF_EXTENTS_M),
        rgba=_xml_vec(BOX_RGBA),
        group="1",
        contype="0",
        conaffinity="0",
    )


def _xml_vec(values) -> str:
    return " ".join(f"{float(v):.4f}" for v in values)


def export_box(env) -> dict[str, Any]:
    """Ground-truth record for the added box."""
    body_id = env.sim.model.body_name2id(BOX_NAME)
    return {
        "id": "box_0",
        "category": "box",
        "position": _round(env.sim.data.body_xpos[body_id]),
        "on": "floor",
        "relation": "on",
        "size": _round(2 * np.asarray(BOX_HALF_EXTENTS_M)),
        "robocasa_name": BOX_NAME,
        "hidden_behind_door": False,
    }


@dataclasses.dataclass(frozen=True)
class View:
    """Free-camera view in MuJoCo orbit parameters."""

    name: str
    lookat: np.ndarray
    distance: float
    azimuth_deg: float
    elevation_deg: float
    hide_walls: bool = False


def make_env(
    layout: int, style: int, seed: int, width: int, height: int, with_box: bool = False
):
    """Creates and resets the kitchen env without onscreen rendering."""
    env = robosuite.make(
        "FridgeKitchen",
        robots="PandaOmron",
        layout_ids=layout,
        style_ids=style,
        seed=seed,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        camera_heights=height,
        camera_widths=width,
        render_gpu_device_id=0,
        translucent_robot=False,
        with_box=with_box,
    )
    env.reset()
    zero = np.zeros(env.action_dim)
    for _ in range(SETTLE_STEPS):
        env.step(zero)
    return env


def hide_robot(model: mujoco.MjModel) -> None:
    """Makes all robot, base and gripper geoms fully transparent."""
    prefixes = ("robot0_", "mobilebase0_", "gripper0_")
    for geom_id in range(model.ngeom):
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id]
        )
        if body_name and body_name.startswith(prefixes):
            model.geom_rgba[geom_id, 3] = 0.0


def fixture_category(fixture) -> str | None:
    """Maps a RoboCasa fixture to a coarse category, or None to skip it."""
    for cls, category in _FIXTURE_CATEGORIES:
        if isinstance(fixture, cls):
            return category
    return None


def front_normal(yaw: float) -> np.ndarray:
    """World-frame unit vector pointing out of a fixture's front face (-y local)."""
    return np.array([np.sin(yaw), -np.cos(yaw), 0.0])


def assign_fixture_ids(env) -> dict[str, tuple[str, str, Any]]:
    """Returns {robocasa_name: (stable_id, category, fixture)} sorted by name."""
    counts: dict[str, int] = {}
    ids = {}
    for name in sorted(env.fixtures):
        fixture = env.fixtures[name]
        category = fixture_category(fixture)
        if category is None:
            continue
        index = counts.get(category, 0)
        counts[category] = index + 1
        ids[name] = (f"{category}_{index}", category, fixture)
    return ids


def fixture_state(env, fixture, category: str) -> dict[str, Any]:
    """Articulation state for door-bearing fixtures."""
    if category not in _DOOR_CATEGORIES or not fixture.door_joint_names:
        return {}
    return {"door_open": bool(fixture.is_open(env))}


def export_fixtures(env, fixture_ids) -> list[dict[str, Any]]:
    """Serialises fixtures with world pose, size and door state."""
    records = []
    for name, (stable_id, category, fixture) in fixture_ids.items():
        records.append(
            {
                "id": stable_id,
                "category": category,
                "position": _round(fixture.pos),
                "yaw": round(float(fixture.rot), 4),
                "size": _round([fixture.width, fixture.depth, fixture.height]),
                "state": fixture_state(env, fixture, category),
                "robocasa_name": name,
                "robocasa_class": type(fixture).__name__,
            }
        )
    return records


def _placement_fixture_name(env, cfg: dict[str, Any]) -> str | None:
    fixture = cfg.get("placement", {}).get("fixture")
    if fixture is None:
        return None
    if isinstance(fixture, str):
        return fixture if fixture in env.fixtures else None
    for name, candidate in env.fixtures.items():
        if candidate is fixture:
            return name
    return None


def export_objects(env, fixture_ids) -> list[dict[str, Any]]:
    """Serialises sampled objects with settled world position and support fixture."""
    counts: dict[str, int] = {}
    records = []
    for cfg in env.object_cfgs:
        obj = env.objects.get(cfg["name"])
        if obj is None:
            continue
        category = cfg["info"]["cat"]
        index = counts.get(category, 0)
        counts[category] = index + 1
        body_id = env.sim.model.body_name2id(obj.root_body)
        support = fixture_ids.get(_placement_fixture_name(env, cfg))
        record = {
            "id": f"{category}_{index}",
            "category": category,
            "position": _round(env.sim.data.body_xpos[body_id]),
            "on": support[0] if support else None,
            "relation": (
                "in" if support and support[1] in _ENCLOSING_CATEGORIES else "on"
            ),
            "robocasa_name": cfg["name"],
        }
        record["hidden_behind_door"] = bool(
            record["relation"] == "in"
            and support
            and fixture_state(env, support[2], support[1]).get("door_open") is False
        )
        records.append(record)
    return records


def _facing_azimuth(yaw: float) -> float:
    """MuJoCo free-camera azimuth (deg) that looks into a fixture's front face."""
    normal = front_normal(yaw)
    return float(np.degrees(np.arctan2(-normal[1], -normal[0])))


def _counter_view(objects, fixture_ids) -> View | None:
    """Eye-height view looking down onto the counter holding the most objects."""
    by_counter: dict[str, list[list[float]]] = {}
    for obj in objects:
        if obj["relation"] == "on" and obj["on"] not in (None, "floor"):
            by_counter.setdefault(obj["on"], []).append(obj["position"])
    if not by_counter:
        return None
    counter_id = max(by_counter, key=lambda k: len(by_counter[k]))
    fixture = next(f for sid, _, f in fixture_ids.values() if sid == counter_id)
    lookat = np.mean(by_counter[counter_id], axis=0)
    distance = 1.4
    elevation = np.degrees(np.arctan2(lookat[2] - EYE_HEIGHT_M, distance))
    return View("view_counter", lookat, distance, _facing_azimuth(fixture.rot), elevation)


def _mean_azimuth(a_deg: float, b_deg: float) -> float:
    a, b = np.radians(a_deg), np.radians(b_deg)
    return float(np.degrees(np.arctan2(np.sin(a) + np.sin(b), np.cos(a) + np.cos(b))))


def make_views(env, fixture_ids, objects) -> list[View]:
    """Fridge front, fridge+counter wide, counter close-up and wall-less overview.

    The overview looks along the fridge-facing direction so the fridge wall is at the back.
    """
    fridge = env.fxtr
    facing = _facing_azimuth(fridge.rot)
    fridge_target = np.array([*fridge.pos[:2], EYE_HEIGHT_M - 0.3])
    stand_off = 2.6
    front_elev = float(np.degrees(np.arctan2(-0.3, stand_off)))
    views = [View("view_front", fridge_target, stand_off, facing, front_elev)]

    counter = _counter_view(objects, fixture_ids)
    if counter is not None:
        wide_lookat = 0.5 * (fridge_target + counter.lookat)
        wide_azimuth = _mean_azimuth(facing, counter.azimuth_deg)
        views += [
            View("view_wide", wide_lookat, 3.5, wide_azimuth, -15.0),
            counter,
        ]

    centers = np.array([f.pos for _, _, f in fixture_ids.values()], dtype=float)
    kitchen_center = np.array([*centers[:, :2].mean(axis=0), 0.5])
    extent = float(np.ptp(centers[:, :2], axis=0).max())
    views.append(
        View(
            "view_overview",
            kitchen_center,
            max(4.5, 1.0 * extent),
            facing,
            -60.0,
            hide_walls=True,
        )
    )
    return views


def camera_pose(view: View) -> np.ndarray:
    """World position of a free camera given its orbit parameters."""
    az, el = np.radians(view.azimuth_deg), np.radians(view.elevation_deg)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return view.lookat - view.distance * forward


def isolate_walls(env) -> None:
    """Moves wall visual geoms (floor excluded) to WALL_GROUP."""
    model = env.sim.model
    for fixture in env.fixtures.values():
        if isinstance(fixture, fixtures.Wall) and not isinstance(fixture, fixtures.Floor):
            for name in fixture.visual_geoms:
                model._model.geom_group[model.geom_name2id(name)] = WALL_GROUP


def clear_of_walls(model, data, view: View, margin: float = 0.25) -> View:
    """Shortens the orbit distance so the camera stays inside the room's walls."""
    direction = camera_pose(view) - view.lookat
    direction /= np.linalg.norm(direction)
    mask = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
    mask[WALL_GROUP] = 1
    hit = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, view.lookat, direction, mask, 1, -1, hit)
    if hit[0] < 0 or dist > view.distance + margin:
        return view
    return dataclasses.replace(view, distance=max(0.5, dist - margin))


def render_views(env, views, out_dir: pathlib.Path, width: int, height: int):
    """Renders each view to PNG and returns camera records."""
    model, data = env.sim.model._model, env.sim.data._data
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.global_.fovy = FOVY_DEG
    isolate_walls(env)
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    option = mujoco.MjvOption()
    option.geomgroup[COLLISION_GROUP] = 0
    records = []
    try:
        for view in views:
            if not view.hide_walls:
                view = clear_of_walls(model, data, view)
            option.geomgroup[WALL_GROUP] = 0 if view.hide_walls else 1
            camera.lookat[:] = view.lookat
            camera.distance = view.distance
            camera.azimuth = view.azimuth_deg
            camera.elevation = view.elevation_deg
            renderer.update_scene(data, camera=camera, scene_option=option)
            image_name = f"{view.name}.png"
            PIL.Image.fromarray(renderer.render()).save(out_dir / image_name)
            records.append(
                {
                    "name": view.name,
                    "image": image_name,
                    "pos": _round(camera_pose(view)),
                    "lookat": _round(view.lookat),
                    "fovy": FOVY_DEG,
                    "width": width,
                    "height": height,
                    "walls_hidden": view.hide_walls,
                }
            )
    finally:
        renderer.close()
    return records


def _round(values, ndigits: int = 4) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def build_scene(args: argparse.Namespace) -> dict[str, Any]:
    """Builds, renders and exports one kitchen; returns the scene dict."""
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(
        args.layout, args.style, args.seed, args.width, args.height, args.box
    )
    try:
        if args.hide_robot:
            hide_robot(env.sim.model._model)
        fixture_ids = assign_fixture_ids(env)
        scene = {
            "source": "robocasa",
            "layout": int(env.layout_id),
            "style": int(env.style_id),
            "seed": args.seed,
            "frame": "world, metres",
            "task_lang": env.get_ep_meta().get("lang"),
            "robot_visible": not args.hide_robot,
            "fixtures": export_fixtures(env, fixture_ids),
            "objects": export_objects(env, fixture_ids),
        }
        if args.box:
            scene["objects"].append(export_box(env))
        views = make_views(env, fixture_ids, scene["objects"])
        scene["cameras"] = render_views(env, views, out_dir, args.width, args.height)
    finally:
        env.close()
    with open(out_dir / "scene.json", "w") as f:
        json.dump(scene, f, indent=2)
    return scene


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", type=int, default=11, help="RoboCasa layout id.")
    parser.add_argument("--style", type=int, default=34, help="RoboCasa style id.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument(
        "--show-robot",
        dest="hide_robot",
        action="store_false",
        help="Render the PandaOmron instead of making it transparent.",
    )
    parser.add_argument(
        "--box",
        action="store_true",
        help="Add a box-carry-sized cardboard box on the floor near the fridge.",
    )
    return parser.parse_args()


def main() -> None:
    """Builds, renders and exports one kitchen scene."""
    scene = build_scene(parse_args())
    print(
        f"layout={scene['layout']} style={scene['style']} "
        f"fixtures={len(scene['fixtures'])} objects={len(scene['objects'])}"
    )


if __name__ == "__main__":
    main()
