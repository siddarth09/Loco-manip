"""carry_box: a bear-hug box-carry teacher (selected in s2sys.skills)."""

from __future__ import annotations

import math
from typing import Any

from s2sys.skills.teacher_skill import TeacherSkill, entity_checks
from s2sys.world import FLOOR, WorldState


# Lowest box corner below this at the clip end = put down (not part of the
# eval's success definition; reported only).
PLACED_LOW_Z_M = 0.05


class CarryBox(TeacherSkill):
    """Lifts a box off the floor with a bear hug, carries it, puts it down."""

    name = "carry_box"
    description = (
        "Pick up a large box (0.34 m cube) from the floor with a whole-body "
        "bear hug, carry it and put it down on the floor next to a "
        "destination fixture. Needs the robot standing with both hands free "
        "and the box on the floor. The policy replays one human reference "
        "motion per call: it starts from that motion's pose near the box, "
        "and in simulation the carry distance and put-down spot come from "
        "the motion, not from destination_id. The destination is recorded "
        "symbolically on success (box on the floor near it). It cannot put "
        "the box on top of a counter or table, or inside a fridge. Measured "
        "success: {measured} on {clips} motions. Failure categories: approach (never touched the box), lift "
        "(touched, box never left the floor), hold (lifted, never held "
        "steadily on the reference path), carry_place (held, then dropped "
        "it, fell or lost tracking before a clean put-down). A fall leaves "
        "the robot fallen and ends the task. A retry runs a new episode, "
        "usually with a different reference motion; on failure the box "
        "stays where it was."
    )
    params_schema = {
        "type": "object",
        "properties": {
            "box_id": {"type": "string",
                       "description": "Id of the box object."},
            "destination_id": {
                "type": "string",
                "description": "Fixture id to put the box down next to."},
        },
        "required": ["box_id", "destination_id"],
        "additionalProperties": False,
    }
    failure_categories = ("approach", "lift", "hold", "carry_place")
    start_distribution = (
        "Earliest pre-grasp frame of a DiPLO clip from the selected pool "
        "(held-out: 16 directions, 2 clips x 8 D4 variants; or the training "
        "clips), box offset randomisation on, nominal physics (no DR "
        "events, actuator delay 0); not the shared neutral stance.")
    timeout_s = 120.0
    eval_report = "system1/skills/boxcarry/README.md and system1/evals"
    metric_keys = ("touched", "off_floor", "success_hold",
                   "max_box_low_z_m", "lifted_s", "final_box_pos_err_m",
                   "final_box_low_z_m", "box_mass_kg", "start_box_pos",
                   "end_box_pos")

    def __init__(self, runner, teacher: str, clips: str, measured: str):
        """Args: runner; teacher label; clip pool ("eval"/"train"); result."""
        super().__init__(runner)
        pool = "held-out" if clips == "eval" else "training"
        self.description = type(self).description.format(
            measured=measured, clips=pool)
        self.teacher, self.clips = teacher, clips
        self.eval_report = (f"{type(self).eval_report} ({teacher}, "
                            f"{pool} clips: {measured})")

    def preconditions(self, world: WorldState,
                      params: dict[str, Any]) -> list[str]:
        """See base class."""
        box_id, dest = params["box_id"], params["destination_id"]
        out = entity_checks(world, box_id, "box", "object")
        if not out:
            box = world.objects[box_id]
            if box.held_by:
                out.append(f"{box_id} is held by {box.held_by}")
            elif box.on != FLOOR:
                out.append(f"{box_id} is on {box.on}; the skill only lifts "
                           "boxes from the floor")
        if dest not in world.fixtures:
            known = ", ".join(sorted(world.fixtures)) or "none"
            out.append(f"destination {dest!r} is not a fixture (known "
                       f"fixtures: {known})")
        return out + self.robot_preconditions(world)

    def reason(self, record: dict[str, Any]) -> str:
        """See base class."""
        lift = f"box lowest corner max {record['max_box_low_z_m']:.2f} m"
        moved = _sim_displacement(record)
        if moved is not None:
            lift += f", box moved {moved:.2f} m in sim"
        low = record.get("final_box_low_z_m")
        if low is not None:
            placed = "on the floor" if low < PLACED_LOW_Z_M else \
                f"still {low:.2f} m up"
            lift += f", box {placed} at the clip end"
        if record["success"]:
            return f"eval success: box lifted and tracked to the clip end " \
                   f"({lift})"
        phase = record["fail_phase"]
        if phase == "approach":
            return f"never touched the box ({lift})"
        if phase == "lift":
            return f"touched the box but never lifted it off the floor " \
                   f"({lift})"
        if phase == "hold":
            return f"lifted the box but never held it steadily on the " \
                   f"reference path ({lift})"
        return (f"held the box, then the episode failed ({record['term']}) "
                f"before a clean put-down ({lift})")

    def apply_success(self, world: WorldState, params: dict[str, Any],
                      record: dict[str, Any]) -> list[str]:
        """See base class."""
        box_id, dest = params["box_id"], params["destination_id"]
        box = world.objects[box_id]
        box.on, box.near, box.position, box.held_by = FLOOR, dest, None, None
        world.robot.near = dest
        return [f"{box_id}.on={FLOOR}", f"{box_id}.near={dest} (symbolic)",
                f"robot.near={dest}"]


def _sim_displacement(record: dict[str, Any]) -> float | None:
    """Horizontal box displacement in the skill's own episode [m]."""
    start, end = record.get("start_box_pos"), record.get("end_box_pos")
    if start is None or end is None:
        return None
    return math.hypot(end[0] - start[0], end[1] - start[1])
