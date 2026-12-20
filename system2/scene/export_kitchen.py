"""Exports a RoboCasa kitchen as static MJCF for the live mjlab scene.

Keeps the kitchen fixtures only: the RoboCasa robot, the sampled objects and
the RoboCasa fridge are removed, every fixture joint is dropped (doors and
drawers are frozen closed), collision meshes and the floor collision box are
disabled (mjlab's terrain plane is the floor) and collision geoms are moved
to a hidden geom group. Asset files stay at their absolute RoboCasa paths.

Writes ``kitchen.xml`` and ``kitchen.json`` (fixture ids, poses, sizes and
the removed RoboCasa fridge pose) to --out.

Example:
    env -u PYTHONPATH MUJOCO_GL=egl system2/.venv-robocasa/bin/python \
        system2/scene/export_kitchen.py --layout 3 --style 3 \
        --out system2/scene/out/live_l3_s3
"""

import argparse
import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import robocasa_kitchen as rk  # noqa: E402

HIDDEN_COLLISION_GROUP = 3
_DROP_BODY_PREFIXES = ("robot0_", "left_eef_target", "right_eef_target")
_DROP_GEOM_TAGS = ("_reg_",)


def _is_collision(geom: ET.Element) -> bool:
    return geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"


def _strip_body(body: ET.Element, floor: bool) -> None:
    """Freezes a fixture body: no joints, hidden primitive-only collisions."""
    for parent in body.iter():
        for child in list(parent):
            if child.tag in ("joint", "freejoint", "inertial", "site"):
                parent.remove(child)
            elif child.tag == "geom":
                name = child.get("name", "")
                if any(tag in name for tag in _DROP_GEOM_TAGS):
                    parent.remove(child)
                    continue
                if not _is_collision(child):
                    continue
                if floor or child.get("type") == "mesh":
                    parent.remove(child)
                    continue
                child.set("group", str(HIDDEN_COLLISION_GROUP))
                child.set("rgba", "0.5 0.5 0.5 0")
                child.attrib.pop("material", None)


def _prune_assets(root: ET.Element) -> None:
    """Drops meshes, materials and textures no kept geom refers to."""
    used_mesh = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    used_mat = {g.get("material") for g in root.iter("geom") if g.get("material")}
    asset = root.find("asset")
    used_tex = {
        m.get("texture")
        for m in asset.findall("material")
        if m.get("name") in used_mat and m.get("texture")
    }
    keep = {"mesh": used_mesh, "material": used_mat, "texture": used_tex}
    for child in list(asset):
        if child.tag in keep and child.get("name") not in keep[child.tag]:
            if child.tag == "texture" and child.get("type") == "skybox":
                continue
            asset.remove(child)


def export_xml(xml: str, fridge_body: str, keep_bodies: set[str]) -> str:
    """Returns the fixtures-only static MJCF."""
    root = ET.fromstring(xml)
    for tag in ("actuator", "sensor", "equality", "contact", "tendon", "keyframe"):
        for el in root.findall(tag):
            root.remove(el)
    worldbody = root.find("worldbody")
    for child in list(worldbody):
        name = child.get("name", "")
        if child.tag == "light":
            worldbody.remove(child)
            continue
        if child.tag != "body":
            continue
        if (name.startswith(_DROP_BODY_PREFIXES) or name == fridge_body
                or name not in keep_bodies):
            worldbody.remove(child)
            continue
        _strip_body(child, floor=name.startswith("floor_"))
    _prune_assets(root)
    root.set("model", "kitchen")
    for el in root.findall("option") + root.findall("size"):
        root.remove(el)
    return ET.tostring(root, encoding="unicode")


def fixture_bodies(env) -> dict[str, str]:
    """Maps fixture name -> its root body name in the robosuite XML."""
    return {name: f"{name}_main" for name in env.fixtures}


def main() -> None:
    """Exports one RoboCasa kitchen as static MJCF plus kitchen.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", type=int, default=3)
    parser.add_argument("--style", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = rk.make_env(args.layout, args.style, args.seed, 64, 48)
    try:
        bodies = fixture_bodies(env)
        fridge = env.fxtr
        fridge_body = bodies[fridge.name]
        ids = rk.assign_fixture_ids(env)
        records = rk.export_fixtures(env, ids)
        fridge_rec = next(r for r in records if r["robocasa_name"] == fridge.name)
        records = [r for r in records if r["robocasa_name"] != fridge.name]
        xml = export_xml(env.sim.model.get_xml(), fridge_body, set(bodies.values()))
    finally:
        env.close()
    (out / "kitchen.xml").write_text(xml)
    meta = {
        "source": "robocasa",
        "layout": args.layout,
        "style": args.style,
        "seed": args.seed,
        "frame": "kitchen world, metres; fixture yaw in rad, front normal "
                 "(sin yaw, -cos yaw)",
        "removed_robocasa_fridge": fridge_rec,
        "fixtures": records,
        "collision": "primitive collision geoms only (group "
                     f"{HIDDEN_COLLISION_GROUP}, invisible); floor collision "
                     "and collision meshes removed; joints removed",
    }
    (out / "kitchen.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/kitchen.xml ({len(xml) / 1e3:.0f} kB), "
          f"{len(records)} fixtures; removed {fridge_rec['robocasa_name']}")


if __name__ == "__main__":
    main()
