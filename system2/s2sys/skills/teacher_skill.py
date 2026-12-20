"""Base class for skills that run a System 1 teacher for one episode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from s2sys import contract
from s2sys.contract import SkillResult
from s2sys.world import FALLEN, STANDING, WorldState

COMMON_METRICS = ("clip", "term", "terms_fired", "episode_s", "success")


class EpisodeRunner(Protocol):
    """What a teacher skill needs from teacher_runner.TeacherRunner."""

    construct_s: float | None

    @property
    def built(self) -> bool:
        """True once the env is built."""

    def build(self, seed: int = 0) -> float:
        """Builds the env and policy; returns build seconds."""

    def run_episode(self, seed: int, max_wall_s: float,
                    video: Path | None = None) -> Any:
        """Runs one episode; returns its eval record."""

    def close(self) -> None:
        """Releases the env."""


class TeacherSkill(contract.Skill):
    """Runs a teacher episode and maps the eval record to a SkillResult.

    Subclasses define the contract attributes, apply_success, metric_keys
    and reason(record).
    """

    metric_keys: tuple[str, ...] = ()

    def __init__(self, runner: EpisodeRunner):
        self.runner = runner

    def close(self) -> None:
        """Releases the runner's env."""
        self.runner.close()

    def robot_preconditions(self, world: WorldState) -> list[str]:
        """Shared checks: robot standing, hands free."""
        out = []
        if world.robot.status != STANDING:
            out.append(f"robot is {world.robot.status}, not standing "
                       "(no skill can get it up)")
        if world.robot.holding:
            out.append(f"robot is holding {world.robot.holding}")
        return out

    def reason(self, record: dict[str, Any]) -> str:
        """Human-readable failure reason for an eval record."""
        raise NotImplementedError

    def run(self, world: WorldState, params: dict[str, Any], *,
            seed: int, timeout_s: float,
            video_path: str | None = None) -> SkillResult:
        """See base class."""
        construct_s = None
        if not self.runner.built:
            construct_s = self.runner.build(seed)
        outcome = self.runner.run_episode(
            seed, timeout_s, Path(video_path) if video_path else None)
        record = outcome.record
        metrics = {k: record[k] for k in COMMON_METRICS + self.metric_keys
                   if k in record}
        metrics["seed"] = seed
        effects: list[str] = []
        if outcome.timed_out:
            category = contract.TIMEOUT
            reason = f"wall-clock budget {timeout_s:.0f} s ran out"
        elif record["success"]:
            category = ""
            reason = self.reason(record)
            effects = self.apply_success(world, params, record)
        else:
            category = record["fail_phase"]
            reason = self.reason(record)
        if outcome.fell:
            world.robot.status = FALLEN
            effects.append(f"robot.status={FALLEN}")
        return SkillResult(
            skill=self.name, params=dict(params),
            success=bool(record["success"]) and not outcome.timed_out,
            failure_category=category, reason=reason,
            duration_s=outcome.wall_s, sim_steps=outcome.steps,
            metrics=metrics, effects=effects,
            end_state=self.end_state_summary(world),
            video=str(outcome.video) if outcome.video else None,
            construct_s=construct_s)


def entity_checks(world: WorldState, entity_id: str, category: str,
                  kind: str) -> list[str]:
    """Violations unless entity_id is a fixture/object of category.

    Args:
        world: World state.
        entity_id: Id to check.
        category: Required category.
        kind: "fixture" or "object".
    """
    pool = world.fixtures if kind == "fixture" else world.objects
    if entity_id not in pool:
        known = ", ".join(sorted(pool)) or "none"
        return [f"no {kind} with id {entity_id!r} (known {kind}s: {known})"]
    if pool[entity_id].category != category:
        return [f"{entity_id} is a {pool[entity_id].category}, not a "
                f"{category}"]
    return []
