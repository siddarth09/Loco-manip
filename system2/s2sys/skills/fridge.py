"""open_fridge_door: the fridge-door teacher (M2-train-003)."""

from __future__ import annotations

from typing import Any

from s2sys.skills.teacher_skill import TeacherSkill, entity_checks
from s2sys.world import WorldState

TRACKING_TERMS = ("anchor_pos", "anchor_ori", "ee_body_pos")
FALL_TERMS = ("fall_height", "fall_orientation")


class OpenFridgeDoor(TeacherSkill):
    """Pulls a fridge door open with a hooked rubber hand."""

    name = "open_fridge_door"
    description = (
        "Open the door of a fridge by hooking one hand behind the handle and "
        "pulling, then stepping back. Use when a task needs the fridge open. "
        "Needs the robot standing with both hands free. The door counts as "
        "open at 60 deg or more with the robot upright and its hand out of "
        "the handle. The policy replays one human reference motion per call "
        "and starts from that motion's pose in front of the fridge (there is "
        "no separate walking skill). Measured success: 366/500 = 73.2% on "
        "held-out motions. Failure categories: approach (never touched the "
        "handle), hook (touched, never hooked), pull (hooked, door never "
        "reached 60 deg), after_open (door opened, then the robot fell, lost "
        "tracking or did not finish cleanly). A fall leaves the robot "
        "fallen and ends the task. Retrying after a non-fall failure runs a "
        "new episode, usually with a different reference motion."
    )
    params_schema = {
        "type": "object",
        "properties": {
            "fridge_id": {"type": "string",
                          "description": "Id of the fridge fixture."},
        },
        "required": ["fridge_id"],
        "additionalProperties": False,
    }
    failure_categories = ("approach", "hook", "pull", "after_open")
    start_distribution = (
        "Frame 0 of one of 11 held-out ParaHome reference clips (pre-contact, "
        "door closed), nominal fridge placement; not the shared neutral "
        "stance.")
    timeout_s = 120.0
    eval_report = (
        "system1/skills/fridge (held-out 366/500 = 73.2% [69.2, 76.9], "
        "M2-train-003 model_47997)")
    metric_keys = ("door_max_deg", "door_final_deg", "touched", "hooked",
                   "opened", "end_upright", "end_retreat", "time_to_open_s")

    def preconditions(self, world: WorldState,
                      params: dict[str, Any]) -> list[str]:
        """See base class."""
        fridge_id = params["fridge_id"]
        out = entity_checks(world, fridge_id, "fridge", "fixture")
        if not out and world.fixtures[fridge_id].state.get("door_open"):
            out.append(f"{fridge_id} door is already open")
        return out + self.robot_preconditions(world)

    def reason(self, record: dict[str, Any]) -> str:
        """See base class."""
        door = (f"door max {record['door_max_deg']:.0f} deg, final "
                f"{record['door_final_deg']:.0f} deg")
        if record["success"]:
            return f"door opened ({door}), robot upright, hand clear"
        phase = record["fail_phase"]
        if phase == "approach":
            return f"never touched the handle ({door})"
        if phase == "hook":
            return f"touched the handle but never hooked it ({door})"
        if phase == "pull":
            return f"hooked the handle but the door stayed below 60 deg " \
                   f"({door})"
        fired = set(record["terms_fired"].split("|"))
        if fired & set(FALL_TERMS):
            cause = "the robot fell"
        elif fired & set(TRACKING_TERMS):
            cause = "the robot lost track of the reference motion"
        else:
            cause = ("an end check failed (door >= 60 deg, upright, hand "
                     "clear of the handle)")
        return f"door reached 60 deg, then {cause} ({door})"

    def apply_success(self, world: WorldState, params: dict[str, Any],
                      record: dict[str, Any]) -> list[str]:
        """See base class."""
        fridge_id = params["fridge_id"]
        world.fixtures[fridge_id].state["door_open"] = True
        world.robot.near = fridge_id
        return [f"{fridge_id}.door_open=true", f"robot.near={fridge_id}"]
