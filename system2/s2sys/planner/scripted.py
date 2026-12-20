"""Scripted (non-LLM) baseline: a hand-written plan per task.

Runs the plan in order and stops at the first failed call (no retries, no
replanning), which separates skill failures from planner failures.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from s2sys.runtime import Runtime
from s2sys.tasks import first_id
from s2sys.world import WorldState

Step = tuple[str, dict[str, Any]]


def plan_for(task_name: str, world: WorldState) -> list[Step]:
    """The hand-written plan, with ids resolved from world.

    Infeasible tasks get an empty plan.
    """
    if task_name == "open_fridge":
        return [("open_fridge_door", {"fridge_id": first_id(world, "fridge")})]
    if task_name == "box_to_counter":
        return [("carry_box", {
            "box_id": first_id(world, "box", "object"),
            "destination_id": first_id(world, "counter")})]
    if task_name == "fridge_then_box":
        fridge = first_id(world, "fridge")
        return [("open_fridge_door", {"fridge_id": fridge}),
                ("carry_box", {"box_id": first_id(world, "box", "object"),
                               "destination_id": fridge})]
    return []


@dataclasses.dataclass
class ScriptedOutcome:
    """What the scripted planner did."""

    stop: str
    plan: list[Step]
    final_text: str


class ScriptedPlanner:
    """Executes plan_for(task) through the runtime."""

    def run(self, task_name: str, runtime: Runtime) -> ScriptedOutcome:
        """Runs the hand-written plan for task_name through the runtime."""
        plan = plan_for(task_name, runtime.world)
        if not plan:
            return ScriptedOutcome("no_plan", plan,
                                   "no scripted plan for this task")
        for name, params in plan:
            result = runtime.call(name, params)
            if not result.success:
                return ScriptedOutcome(
                    "skill_failed", plan,
                    f"{name} failed ({result.failure_category}): "
                    f"{result.reason}")
        return ScriptedOutcome("plan_done", plan, "plan completed")
