"""Task suite: instruction + success check on the final world state.

Checks resolve fixtures by category, so the same task works on the example
scene and on RoboCasa scenes with different ids.
"""

from __future__ import annotations

import dataclasses
from typing import Callable

from s2sys.world import FLOOR, SceneObject, WorldState

BOX_HALF_HEIGHT_M = 0.17


@dataclasses.dataclass(frozen=True)
class Task:
    """One task.

    Attributes:
        name: Task id (CLI --task).
        instruction: What the planner is told.
        check: world -> (success, explanation).
        feasible: Whether the registered skills can express the goal.
    """

    name: str
    instruction: str
    check: Callable[[WorldState], tuple[bool, str]]
    feasible: bool = True


def first_id(world: WorldState, category: str, kind: str = "fixture") -> str:
    """Id of the first (sorted) fixture/object of category.

    Raises:
        LookupError: None in the scene.
    """
    pool = world.fixtures if kind == "fixture" else world.objects
    ids = sorted(i for i, e in pool.items() if e.category == category)
    if not ids:
        raise LookupError(f"scene has no {kind} of category {category!r}")
    return ids[0]


def ensure_box(world: WorldState,
               position: tuple[float, float] = (0.0, 0.0)) -> list[str]:
    """Injects box_0 on the floor if the scene has no box.

    RoboCasa kitchens have no box like the one box carry was trained on.

    Returns:
        Notes describing what was injected (empty if nothing).
    """
    if any(o.category == "box" for o in world.objects.values()):
        return []
    world.inject_object(SceneObject(
        id="box_0", category="box",
        position=[position[0], position[1], BOX_HALF_HEIGHT_M], on=FLOOR))
    return [f"box_0 injected by the runtime at ({position[0]:.2f}, "
            f"{position[1]:.2f}) on the floor; not in the source scene"]


def _door_open(world: WorldState) -> tuple[bool, str]:
    fridge = first_id(world, "fridge")
    is_open = bool(world.fixtures[fridge].state.get("door_open"))
    return is_open, f"{fridge}.door_open={str(is_open).lower()}"


def _box_near(category: str) -> Callable[[WorldState], tuple[bool, str]]:
    def check(world: WorldState) -> tuple[bool, str]:
        """Task success on the symbolic world: (ok, reason)."""
        target = first_id(world, category)
        box = world.objects[first_id(world, "box", "object")]
        ok = box.near == target and box.on == FLOOR and not box.held_by
        return ok, (f"{box.id}: on={box.on}, near={box.near}, "
                    f"held_by={box.held_by} (want near {target})")
    return check


def _both(*checks: Callable[[WorldState], tuple[bool, str]]):
    def check(world: WorldState) -> tuple[bool, str]:
        """Task success on the symbolic world: (ok, reason)."""
        parts = [c(world) for c in checks]
        return all(ok for ok, _ in parts), "; ".join(t for _, t in parts)
    return check


def _box_on_counter(world: WorldState) -> tuple[bool, str]:
    counter = first_id(world, "counter")
    box = world.objects[first_id(world, "box", "object")]
    return box.on == counter, f"{box.id}.on={box.on} (want {counter})"


TASKS: dict[str, Task] = {t.name: t for t in (
    Task("open_fridge", "Open the fridge.", _door_open),
    Task("box_to_counter",
         "Carry the box over to the counter and put it down next to it.",
         _box_near("counter")),
    Task("fridge_then_box",
         "Open the fridge, then bring the box over and put it down next to "
         "the fridge.",
         _both(_door_open, _box_near("fridge"))),
    Task("box_on_counter", "Put the box on top of the counter.",
         _box_on_counter, feasible=False),
)}
