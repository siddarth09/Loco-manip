"""Symbolic world state carried between skill calls.

Built from a scene description (examples/*/scene.json schema, also produced
by system2/scene for RoboCasa kitchens). Skill episodes run in their own
sim env, so this state is updated from skill results, not read back from one
shared simulation.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

STANDING = "standing"
FALLEN = "fallen"
FLOOR = "floor"


@dataclasses.dataclass
class Fixture:
    """Static scene element (fridge, counter, table, ...)."""

    id: str
    category: str
    position: list[float]
    yaw: float = 0.0
    state: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class SceneObject:
    """Movable object.

    Attributes:
        id: Unique id, e.g. 'box_0'.
        category: Object category, e.g. 'box'.
        position: [x, y, z] in metres, or None once only a symbolic location
            is known.
        on: Supporting surface id or 'floor'.
        near: Fixture id the object was placed next to, if any.
        held_by: 'robot' while carried.
        injected: Added by the runtime, not present in the source scene.
    """

    id: str
    category: str
    position: list[float] | None
    on: str = FLOOR
    near: str | None = None
    held_by: str | None = None
    injected: bool = False


@dataclasses.dataclass
class Robot:
    """Symbolic robot status."""

    status: str = STANDING
    holding: str | None = None
    near: str | None = None


@dataclasses.dataclass
class WorldState:
    """Fixtures, objects and robot status, keyed by id."""

    source: str
    frame: str
    fixtures: dict[str, Fixture]
    objects: dict[str, SceneObject]
    robot: Robot = dataclasses.field(default_factory=Robot)
    cameras: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    @classmethod
    def from_scene(cls, scene: dict[str, Any]) -> WorldState:
        """Parses a scene description dict.

        Raises:
            ValueError: Missing fields or duplicate ids.
        """
        for key in ("source", "frame", "fixtures", "objects"):
            if key not in scene:
                raise ValueError(f"scene missing {key!r}")
        fixtures = {}
        for f in scene["fixtures"]:
            _check_entry(f, ("id", "category", "position"))
            fixtures[f["id"]] = Fixture(
                id=f["id"], category=f["category"],
                position=[float(v) for v in f["position"]],
                yaw=float(f.get("yaw", 0.0)), state=dict(f.get("state", {})))
        objects = {}
        for o in scene["objects"]:
            _check_entry(o, ("id", "category", "position"))
            if o["id"] in objects or o["id"] in fixtures:
                raise ValueError(f"duplicate id {o['id']!r}")
            objects[o["id"]] = SceneObject(
                id=o["id"], category=o["category"],
                position=[float(v) for v in o["position"]],
                on=o.get("on", FLOOR), injected=bool(o.get("injected", False)))
        if len(fixtures) != len(scene["fixtures"]):
            raise ValueError("duplicate fixture id")
        return cls(source=str(scene["source"]), frame=str(scene["frame"]),
                   fixtures=fixtures, objects=objects,
                   cameras=list(scene.get("cameras", [])))

    @classmethod
    def load(cls, path: str | Path) -> WorldState:
        """Reads a scene.json file."""
        return cls.from_scene(json.loads(Path(path).read_text()))

    def copy(self) -> WorldState:
        """Deep copy."""
        return copy.deepcopy(self)

    def has(self, entity_id: str) -> bool:
        """True if entity_id is a fixture or an object."""
        return entity_id in self.fixtures or entity_id in self.objects

    def inject_object(self, obj: SceneObject) -> None:
        """Adds a runtime object (e.g. the box RoboCasa scenes lack).

        Raises:
            ValueError: The id already exists.
        """
        if self.has(obj.id):
            raise ValueError(f"{obj.id!r} already in the scene")
        obj.injected = True
        self.objects[obj.id] = obj

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return dataclasses.asdict(self)

    def to_text(self) -> str:
        """Compact, deterministic text for the planner."""
        robot = self.robot
        lines = [
            f"frame: {self.frame}",
            f"robot: {robot.status}, holding {robot.holding or 'nothing'}"
            + (f", near {robot.near}" if robot.near else ""),
            "fixtures:",
        ]
        for f in sorted(self.fixtures.values(), key=lambda f: f.id):
            state = ", ".join(f"{k}={_fmt_value(v)}"
                              for k, v in sorted(f.state.items()))
            lines.append(f"- {f.id} ({f.category}) at {_fmt_pos(f.position)}"
                         f" yaw {math.degrees(f.yaw):.0f} deg"
                         + (f"; {state}" if state else ""))
        lines.append("objects:")
        for o in sorted(self.objects.values(), key=lambda o: o.id):
            where = (f"held by {o.held_by}" if o.held_by else
                     f"on {o.on}" + (f" near {o.near}" if o.near else ""))
            pos = (_fmt_pos(o.position) if o.position is not None
                   else "unknown position (symbolic placement)")
            lines.append(f"- {o.id} ({o.category}) at {pos}, {where}"
                         + (" [added by runtime]" if o.injected else ""))
        return "\n".join(lines)


def _check_entry(entry: dict[str, Any], keys: tuple[str, ...]) -> None:
    missing = [k for k in keys if k not in entry]
    if missing:
        raise ValueError(f"scene entry {entry.get('id', entry)} missing "
                         f"{missing}")
    if len(entry["position"]) != 3:
        raise ValueError(f"{entry['id']}: position must be [x, y, z]")


def _fmt_pos(p: list[float]) -> str:
    return "(" + ", ".join(f"{v:.2f}" for v in p) + ")"


def _fmt_value(v: Any) -> str:
    return json.dumps(v) if isinstance(v, (bool, type(None))) else str(v)
