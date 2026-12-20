"""Planner tools for the live kitchen and their dispatch onto LiveKitchen.

Tool results are plain dicts (JSON-serialisable). Preconditions are checked
from sim state before a policy runs; a rejected call does not touch the sim.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from typing import Any, Callable

FRIDGE_ID = "fridge_0"
BOX_ID = "box_0"
START_TOL_M = 0.20
START_TOL_DEG = 15.0

TOOLS: list[dict[str, Any]] = [
    {
        "name": "find_objects",
        "description": (
            "Look around the kitchen and list the fridge and the box with "
            "their ids and positions. Call this first; the other tools take "
            "the ids it returns. Positions come from a vision model when one "
            "is available; the result says which source was used."),
        "parameters": {"type": "object", "properties": {},
                       "additionalProperties": False},
    },
    {
        "name": "walk_to",
        "description": (
            "Walk the robot to the start pose of the skill that acts on "
            "target_id: in front of the fridge's handle for a fridge, behind "
            "the box for a box. Must be called right before "
            "open_fridge_door or carry_box on the same id. Fails if the robot "
            "falls or cannot reach the pose."),
        "parameters": {"type": "object", "properties": {
            "target_id": {"type": "string",
                          "description": "Id from find_objects."}},
            "required": ["target_id"], "additionalProperties": False},
    },
    {
        "name": "open_fridge_door",
        "description": (
            "Open the fridge door by hooking a hand behind the handle and "
            "pulling, then stepping back. The robot must already be at the "
            "fridge (walk_to the fridge first). Succeeds when the door is at "
            "60 deg or more and the robot is upright with its hand clear."),
        "parameters": {"type": "object", "properties": {
            "fridge_id": {"type": "string"}},
            "required": ["fridge_id"], "additionalProperties": False},
    },
    {
        "name": "carry_box",
        "description": (
            "Pick the box up from the floor with both arms, carry it and put "
            "it down. The robot must already be behind the box (walk_to the "
            "box first). The put-down spot is fixed by the recorded motion: "
            "about 1.4 m ahead of where the box starts, which in this "
            "kitchen is next to the fridge. You cannot choose where the box "
            "goes."),
        "parameters": {"type": "object", "properties": {
            "box_id": {"type": "string"}},
            "required": ["box_id"], "additionalProperties": False},
    },
]
TOOL_NAMES = tuple(t["name"] for t in TOOLS)


@dataclasses.dataclass
class SkillOutcome:
    """Result of one low-level skill execution."""

    success: bool
    category: str
    reason: str
    sim_s: float
    wall_s: float
    metrics: dict[str, Any]


@dataclasses.dataclass
class CallRecord:
    """One dispatched tool call."""

    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    wall_s: float


def validate(name: str, args: Any) -> str | None:
    """Schema check against TOOLS; returns an error message or None."""
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if tool is None:
        return f"unknown tool {name!r}; tools: {', '.join(TOOL_NAMES)}"
    if not isinstance(args, dict):
        return f"{name} arguments must be an object"
    schema = tool["parameters"]
    extra = set(args) - set(schema["properties"])
    if extra:
        return f"{name}: unexpected arguments {sorted(extra)}"
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return f"{name}: missing arguments {missing}"
    bad = [k for k, v in args.items() if not isinstance(v, str)]
    if bad:
        return f"{name}: arguments {bad} must be strings"
    return None


class LiveSkills:
    """Dispatches planner tool calls onto a LiveKitchen.

    Args:
        kitchen: Built LiveKitchen with reset_world() done.
        perceive: Callable returning the find_objects result dict; None uses
            ground truth.
        on_call: Called with (name, args) before a skill runs (captions).
    """

    def __init__(self, kitchen, perceive: Callable[[], dict] | None = None,
                 on_call: Callable[[str, dict], None] | None = None):
        self.k = kitchen
        self.perceive = perceive
        self.on_call = on_call
        self.found: dict[str, dict] = {}
        self.calls: list[CallRecord] = []

    def ground_truth(self) -> dict[str, Any]:
        """find_objects result built from simulation state."""
        f = self.k.fridge_pose
        box, z = self.k.box_pose()
        return {
            "source": "ground truth (simulation state)",
            "objects": [
                {"id": FRIDGE_ID, "category": "fridge",
                 "position": [round(f.x, 2), round(f.y, 2), 0.0],
                 "door_open": self.k.door_deg() >= 60.0},
                {"id": BOX_ID, "category": "box",
                 "position": [round(box.x, 2), round(box.y, 2), round(z, 2)],
                 "on": "floor" if z < 0.25 else "lifted"},
            ]}

    def call(self, name: str, args: Any) -> dict[str, Any]:
        """Validates and runs one planner tool call.

        Args:
            name: Tool name.
            args: Tool arguments as parsed from the planner reply.

        Returns:
            Result dict with "ok" and, on failure, "error" and "reason".
        """
        t0 = time.time()
        err = validate(name, args)
        if err is not None:
            result = {"ok": False, "error": "invalid_params", "reason": err}
        else:
            if self.on_call is not None:
                self.on_call(name, args)
            result = getattr(self, f"_{name}")(**args)
        self.calls.append(CallRecord(name, dict(args) if isinstance(
            args, dict) else {}, result, time.time() - t0))
        return result

    # Tools.

    def _find_objects(self) -> dict[str, Any]:
        truth = self.ground_truth()
        out = truth
        if self.perceive is not None:
            try:
                out = self.perceive()
            except Exception as e:  # noqa: BLE001  Report and fall back.
                out = dict(truth)
                out["source"] = (f"ground truth (simulation state); vision "
                                 f"model failed: {type(e).__name__}: {e}")
        self.found = {o["id"]: o for o in out["objects"]}
        return {"ok": True, **out}

    def _check_id(self, obj_id: str, category: str) -> str | None:
        if not self.found:
            return "call find_objects first"
        if obj_id not in self.found:
            return (f"no object {obj_id!r}; known: "
                    f"{', '.join(sorted(self.found))}")
        if self.found[obj_id]["category"] != category:
            return f"{obj_id} is a {self.found[obj_id]['category']}, not a " \
                   f"{category}"
        return None

    def _robot_ok(self) -> str | None:
        if self.k.fallen():
            return "the robot has fallen; no skill can run"
        return None

    def _walk_to(self, target_id: str) -> dict[str, Any]:
        if target_id not in self.found:
            err = self._check_id(target_id, "")
            return {"ok": False, "error": "precondition", "reason": err}
        err = self._robot_ok()
        if err:
            return {"ok": False, "error": "precondition", "reason": err}
        category = self.found[target_id]["category"]
        if category == "fridge":
            goal = self.k.fridge_start()
        elif category == "box":
            if self._box_lifted():
                return {"ok": False, "error": "precondition",
                        "reason": "the box is not on the floor"}
            goal = self.k.box_start()
        else:
            return {"ok": False, "error": "precondition",
                    "reason": f"no skill acts on a {category}"}
        out = self.k.walk_to(goal)
        return self._result(out)

    def _open_fridge_door(self, fridge_id: str) -> dict[str, Any]:
        err = (self._check_id(fridge_id, "fridge") or self._robot_ok()
               or self._at_start(fridge_id, self.k.fridge_start()))
        if err is None and self.k.door_deg() >= 60.0:
            err = f"{fridge_id} door is already open"
        if err:
            return {"ok": False, "error": "precondition", "reason": err}
        out = self.k.open_fridge()
        return self._result(out)

    def _carry_box(self, box_id: str) -> dict[str, Any]:
        err = self._check_id(box_id, "box") or self._robot_ok()
        if err is None and self._box_lifted():
            err = "the box is not on the floor"
        err = err or self._at_start(box_id, self.k.box_start())
        if err:
            return {"ok": False, "error": "precondition", "reason": err}
        out = self.k.carry_box()
        return self._result(out)

    # Helpers.

    def _box_lifted(self) -> bool:
        return self.k.box_pose()[1] > 0.25

    def _at_start(self, obj_id: str, start) -> str | None:
        pose = self.k.robot_pose()
        d = math.hypot(start.x - pose.x, start.y - pose.y)
        yaw = math.degrees(abs(math.remainder(start.yaw - pose.yaw, 2 * math.pi)))
        if d > START_TOL_M or yaw > START_TOL_DEG:
            return (f"the robot is {d:.2f} m / {yaw:.0f} deg from the start "
                    f"pose for {obj_id}; call walk_to({obj_id!r}) first")
        return None

    def _result(self, out) -> dict[str, Any]:
        pose = self.k.robot_pose()
        box, z = self.k.box_pose()
        res = {
            "ok": bool(out.success),
            "reason": out.reason,
            "sim_s": round(out.sim_s, 2),
            "metrics": out.metrics,
            "world": {
                "robot": {"x": round(pose.x, 2), "y": round(pose.y, 2),
                          "yaw_deg": round(math.degrees(pose.yaw)),
                          "fallen": self.k.fallen()},
                "fridge_door_deg": round(self.k.door_deg()),
                "box": {"x": round(box.x, 2), "y": round(box.y, 2),
                        "z": round(z, 2)},
            },
        }
        if not out.success:
            res["error"] = out.category
        return res


def to_json(result: dict[str, Any]) -> str:
    """Serializes a tool result; numpy and torch scalars become numbers."""
    return json.dumps(result, default=jsonable)


def jsonable(v: Any) -> Any:
    """json.dumps default: scalars with .item() to numbers, anything else to str."""
    if hasattr(v, "item"):
        return v.item()
    return str(v)
