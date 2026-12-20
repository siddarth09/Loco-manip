"""Executes skill calls one at a time and enforces the task limits."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import time
import traceback
from typing import Any

import jsonschema

from s2sys import contract, honesty
from s2sys.contract import SkillResult
from s2sys.registry import SkillRegistry
from s2sys.runlog import RunLog
from s2sys.world import WorldState

STEP_LIMIT = "step_limit"
WALL_LIMIT = "wall_limit"
UNKNOWN_SKILL = "unknown_skill"


@dataclasses.dataclass(frozen=True)
class Limits:
    """Per-task limits, enforced by the runtime (not the planner).

    Attributes:
        max_calls: Skill calls allowed (rejected calls count too).
        max_wall_s: Task wall-clock budget, from runtime creation.
    """

    max_calls: int = 8
    max_wall_s: float = 1800.0


class Runtime:
    """Validates, checks preconditions, runs and logs skill calls."""

    def __init__(self, registry: SkillRegistry, world: WorldState,
                 log: RunLog, base_seed: int = 0,
                 limits: Limits = Limits(),
                 video_dir: str | Path | None = None):
        """Creates a runtime for one task.

        Args:
            registry: Available skills.
            world: World state; mutated by successful calls.
            log: Run log; every call is written to it.
            base_seed: Call i runs its episode with seed base_seed + i.
            limits: Call and wall-clock limits.
            video_dir: Record each episode to <video_dir>/<i>_<skill>.mp4.
        """
        self.registry = registry
        self.world = world
        self.log = log
        self.base_seed = base_seed
        self.limits = limits
        self.video_dir = Path(video_dir) if video_dir else None
        self.results: list[SkillResult] = []
        self.t0 = time.time()

    @property
    def calls(self) -> int:
        """Number of skill calls made so far."""
        return len(self.results)

    def elapsed_s(self) -> float:
        """Wall-clock seconds since the runtime started."""
        return time.time() - self.t0

    def exhausted(self) -> str:
        """'' while within limits, else STEP_LIMIT or WALL_LIMIT."""
        if self.calls >= self.limits.max_calls:
            return STEP_LIMIT
        if self.elapsed_s() >= self.limits.max_wall_s:
            return WALL_LIMIT
        return ""

    def call(self, name: str, params: dict[str, Any]) -> SkillResult:
        """Runs one skill call to success, failure or timeout.

        Never raises for skill-side problems: they come back as a failed
        SkillResult with a runtime failure category.
        """
        index = self.calls
        limit = self.exhausted()
        if limit:
            result = self._reject(name, params, limit,
                                  f"task {limit.replace('_', ' ')} reached")
        elif name not in self.registry:
            result = self._reject(
                name, params, UNKNOWN_SKILL,
                f"unknown skill; available: {self.registry.names()}")
        else:
            result = self._run(index, self.registry.get(name), params)
        self.results.append(result)
        self.log.write("skill_call", index=index, seed=self.base_seed + index,
                       result=result.to_dict(), world=self.world.to_dict(),
                       sim_note=honesty.EPISODE_NOTE)
        return result

    def _run(self, index: int, skill: contract.Skill,
             params: dict[str, Any]) -> SkillResult:
        try:
            jsonschema.validate(params, skill.params_schema)
        except jsonschema.ValidationError as e:
            return self._reject(skill.name, params, contract.INVALID_PARAMS,
                                e.message)
        violations = skill.preconditions(self.world, params)
        if violations:
            return self._reject(skill.name, params, contract.PRECONDITION,
                                "; ".join(violations))
        remaining = self.limits.max_wall_s - self.elapsed_s()
        video = (str(self.video_dir / f"{index:02d}_{skill.name}.mp4")
                 if self.video_dir else None)
        try:
            return skill.run(self.world, params,
                             seed=self.base_seed + index,
                             timeout_s=min(skill.timeout_s, remaining),
                             video_path=video)
        except Exception as e:  # noqa: BLE001  Reported to the planner.
            self.log.write("skill_exception", index=index, skill=skill.name,
                           traceback=traceback.format_exc())
            return self._reject(skill.name, params, contract.RUNTIME_ERROR,
                                f"{type(e).__name__}: {e}")

    def _reject(self, name: str, params: dict[str, Any], category: str,
                reason: str) -> SkillResult:
        """A failed result for a call that did not run a policy."""
        return SkillResult(skill=name, params=dict(params), success=False,
                           failure_category=category, reason=reason,
                           end_state=self.world.to_text())
