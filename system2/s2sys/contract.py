"""Skill contract and the result a skill call returns."""

from __future__ import annotations

import abc
import dataclasses
from typing import Any, ClassVar

from s2sys.world import WorldState

# Runtime-level failure categories; skills add their own eval phases.
PRECONDITION = "precondition"
INVALID_PARAMS = "invalid_params"
TIMEOUT = "timeout"
RUNTIME_ERROR = "runtime_error"


@dataclasses.dataclass
class SkillResult:
    """Outcome of one skill call.

    Attributes:
        skill: Skill name.
        params: Call arguments.
        success: The skill's own success detector (from sim state).
        failure_category: '' on success; else a skill eval phase (e.g.
            'hook', 'lift') or a runtime category from this module.
        reason: One-line human/planner-readable explanation.
        duration_s: Wall time of the call (excludes env construction).
        sim_steps: Policy steps simulated.
        metrics: Skill metrics from the eval recorder (door angle, lift
            height, clip, terminations, ...).
        effects: Symbolic world changes applied, as 'id.field=value'.
        end_state: World summary after the call (what the planner sees).
        video: Episode mp4 path, if recorded.
        construct_s: Env construction time if this call built the env.
    """

    skill: str
    params: dict[str, Any]
    success: bool
    failure_category: str = ""
    reason: str = ""
    duration_s: float = 0.0
    sim_steps: int = 0
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    effects: list[str] = dataclasses.field(default_factory=list)
    end_state: str = ""
    video: str | None = None
    construct_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form for logs and tool results."""
        return dataclasses.asdict(self)

    def planner_text(self) -> str:
        """Compact tool_result text for the planner."""
        lines = [f"{self.skill}: {'SUCCESS' if self.success else 'FAILED'}"]
        if not self.success:
            lines.append(f"failure_category: {self.failure_category}")
        if self.reason:
            lines.append(f"reason: {self.reason}")
        if self.effects:
            lines.append("effects: " + ", ".join(self.effects))
        if self.end_state:
            lines.append("world after call:\n" + self.end_state)
        return "\n".join(lines)


class Skill(abc.ABC):
    """A registrable skill.

    Subclasses set the class attributes and implement preconditions, run
    and end_state_summary.

    Attributes:
        name: Tool name the planner calls.
        description: Planner-facing: what it does, when to use it, what can
            go wrong.
        params_schema: JSON schema of the arguments (strict: every object
            has additionalProperties false and lists all properties as
            required).
        failure_categories: The skill's failure taxonomy (eval phases).
        start_distribution: The states the policy was trained to start from.
        timeout_s: Wall-clock budget per call.
        eval_report: Where the skill's 500-episode eval lives, and the
            headline number.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    params_schema: ClassVar[dict[str, Any]]
    failure_categories: ClassVar[tuple[str, ...]]
    start_distribution: ClassVar[str]
    timeout_s: ClassVar[float]
    eval_report: ClassVar[str]

    @abc.abstractmethod
    def preconditions(self, world: WorldState,
                      params: dict[str, Any]) -> list[str]:
        """Violations that block the call (empty list = OK to run)."""

    @abc.abstractmethod
    def run(self, world: WorldState, params: dict[str, Any], *,
            seed: int, timeout_s: float,
            video_path: str | None = None) -> SkillResult:
        """Runs the skill and applies its effects to world on success."""

    @abc.abstractmethod
    def apply_success(self, world: WorldState, params: dict[str, Any],
                      record: dict[str, Any]) -> list[str]:
        """Applies the symbolic effect of a successful call to world.

        Returns:
            Effects as 'id.field=value' strings.
        """

    def close(self) -> None:
        """Releases sim resources (default: none)."""

    def end_state_summary(self, world: WorldState) -> str:
        """What the runtime reports back after a call."""
        return world.to_text()
