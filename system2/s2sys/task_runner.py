"""Runs one task end to end: scene -> world -> planner + runtime -> summary."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import time
from typing import Any

from s2sys import contract, honesty
from s2sys.perception.overlay import draw_overlays
from s2sys.perception.vlm import score_scene
from s2sys.planner import prompts
from s2sys.planner.claude_planner import ClaudePlanner, PlannerConfig
from s2sys.planner.mock import MockClient, plan_responder
from s2sys.planner.scripted import ScriptedPlanner, plan_for
from s2sys.registry import SkillRegistry
from s2sys.runlog import RunLog
from s2sys.runtime import Limits, Runtime
from s2sys.tasks import TASKS, ensure_box
from s2sys.world import FALLEN, WorldState

PLANNERS = ("scripted", "mock", "claude")
FALL_EFFECT = f"robot.status={FALLEN}"
SUCCESS_BASIS = (
    "symbolic world state after the calls; skill effects are applied on "
    "each skill's own sim success detector (see notes.episodes)")
_RUNTIME_CATEGORIES = (contract.PRECONDITION, contract.INVALID_PARAMS,
                       "unknown_skill")
_PERCEPTION_ERRORS = (RuntimeError, ValueError, KeyError,
                      json.JSONDecodeError)


@dataclasses.dataclass(frozen=True)
class TaskConfig:
    """Inputs of one task run.

    Attributes:
        task: Key of tasks.TASKS.
        planner: 'scripted', 'mock' (Claude loop, MockClient) or 'claude'.
        scene_path: Ground-truth scene description.
        out_dir: Run directory (run_log.jsonl, summary.json, videos); must
            not already hold a run.
        seed: Base seed; skill call i uses seed + i.
        limits: Runtime limits.
        box_xy: Floor position for an injected box (scenes without one).
        video: Record each skill episode.
        planner_config: Claude request settings.
        mock_retries: Mock planner only: failed calls it re-issues in total.
    """

    task: str
    planner: str
    scene_path: Path
    out_dir: Path
    seed: int = 0
    limits: Limits = Limits()
    box_xy: tuple[float, float] | None = None
    mock_retries: int = 0
    video: bool = False
    planner_config: PlannerConfig = PlannerConfig()


def attribute_failure(task_ok: bool, results: list[contract.SkillResult],
                      planner_stop: str) -> str:
    """Failure attribution of a task: planner, skill, handoff or timeout.

    Returns '' if the task succeeded.

    A fall ends the task, so it is blamed even if rejected calls follow.
    A run whose last call succeeded (or that made no failed call) is a
    planner failure. Handoff failures cannot occur: every call is a
    separate episode.
    """
    if task_ok:
        return ""
    for r in results:
        if FALL_EFFECT in r.effects:
            return f"skill ({r.skill}: {r.failure_category or 'success'}, " \
                   "robot fell)"
    if not results or results[-1].success:
        return f"planner ({planner_stop}; calls did not achieve the goal)"
    last = results[-1]
    if last.failure_category == contract.TIMEOUT:
        return "timeout"
    if last.failure_category in ("step_limit", "wall_limit"):
        return f"timeout ({last.failure_category})"
    if last.failure_category in _RUNTIME_CATEGORIES:
        return f"planner ({last.failure_category})"
    return f"skill ({last.skill}: {last.failure_category})"


def grading_world(truth: WorldState, results: list[contract.SkillResult],
                  registry: SkillRegistry,
                  id_map: dict[str, str]) -> tuple[WorldState, list[str]]:
    """Replays the calls' symbolic effects on the ground-truth world.

    Used when the planner acted on a VLM scene: ids are mapped to ground
    truth; a successful call naming an unmatched id has no effect.

    Returns:
        (graded world, notes on effects that were not counted).
    """
    world = truth.copy()
    notes = []
    for r in results:
        if FALL_EFFECT in r.effects:
            world.robot.status = FALLEN
        if not r.success:
            continue
        unmatched = [v for v in r.params.values() if v not in id_map]
        if unmatched:
            notes.append(f"{r.skill}({r.params}): {unmatched} match no "
                         "ground-truth entity; effect not counted")
            continue
        mapped = {k: id_map[v] for k, v in r.params.items()}
        registry.get(r.skill).apply_success(world, mapped, r.metrics)
    return world, notes


def _injected_box(world: WorldState, truth_scene: dict[str, Any],
                  box_xy: tuple[float, float] | None) -> list[str]:
    if box_xy is None:
        cams = truth_scene.get("cameras") or []
        box_xy = tuple(cams[0]["pos"][:2]) if cams else (0.0, 0.0)
    return ensure_box(world, box_xy)


def _check(task_name: str, world: WorldState) -> tuple[bool, str]:
    try:
        return TASKS[task_name].check(world)
    except LookupError as e:
        return False, f"check failed: {e}"


def run_task(cfg: TaskConfig, registry: SkillRegistry, client: Any = None,
             vlm: Any = None) -> dict[str, Any]:
    """Runs the task and writes run_log.jsonl and summary.json.

    Args:
        cfg: Task inputs.
        registry: Skills (real teachers or test doubles).
        client: Anthropic client for planner 'claude'.
        vlm: Optional scene describer (perception.vlm). The planner then
            acts on its scene, which is scored against the ground truth;
            task success is graded on the ground truth.

    Returns:
        The summary dict.

    Raises:
        FileExistsError: out_dir already holds a run.
    """
    task = TASKS[cfg.task]
    if (cfg.out_dir / "run_log.jsonl").exists():
        raise FileExistsError(f"{cfg.out_dir} already holds a run")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(cfg.out_dir / "run_log.jsonl")
    log.write("run_start", task=cfg.task, instruction=task.instruction,
              planner=cfg.planner, scene=str(cfg.scene_path), seed=cfg.seed,
              limits=dataclasses.asdict(cfg.limits), notes=honesty.notes())
    t0 = time.time()
    truth_scene = json.loads(cfg.scene_path.read_text())
    truth = WorldState.from_scene(truth_scene)
    notes = _injected_box(truth, truth_scene, cfg.box_xy)
    summary: dict[str, Any] = {
        "task": cfg.task, "instruction": task.instruction,
        "task_feasible_with_skills": task.feasible,
        "planner": cfg.planner, "seed": cfg.seed,
        "skills": {name: registry.get(name).eval_report
                   for name in registry.names()},
        "scene": {"path": str(cfg.scene_path),
                  "source": truth_scene["source"], "notes": notes},
        "vlm_score": None,
    }
    world, scene_note, id_map = truth.copy(), prompts.SCENE_EXACT, None
    if vlm is not None:
        try:
            images = [cfg.scene_path.parent / c["image"]
                      for c in truth_scene.get("cameras", [])]
            scene = vlm.describe(images, truth_scene.get("cameras", []))
            score = score_scene(scene, truth_scene)
            world = WorldState.from_scene(scene)
        except _PERCEPTION_ERRORS as e:
            log.write("vlm_error", error=f"{type(e).__name__}: {e}")
            return _finish(cfg, log, t0, summary, [], False,
                           f"perception failed: {type(e).__name__}: {e}",
                           "perception", {"stop": "perception_failed"},
                           truth)
        overlays = {}
        if any(e.get("detections") for e in scene["fixtures"]
               + scene["objects"]):
            overlays = draw_overlays(scene, truth_scene["cameras"],
                                     cfg.scene_path.parent, cfg.out_dir)
        log.write("vlm", scene=scene, score=score, usage=vlm.last_usage,
                  raw=getattr(vlm, "last_raw", None), overlays=overlays)
        summary["vlm_score"] = score
        summary["vlm_usage"] = vlm.last_usage
        id_map = {**score["fixtures"]["id_map"], **score["objects"]["id_map"]}
        if notes:
            _injected_box(world, truth_scene, cfg.box_xy)
        id_map.update({i: i for i, o in truth.objects.items()
                       if o.injected and i in world.objects})
        scene_note = prompts.SCENE_VLM
    log.write("world_init", world=world.to_dict(), notes=notes)
    runtime = Runtime(registry, world, log, base_seed=cfg.seed,
                      limits=cfg.limits,
                      video_dir=cfg.out_dir if cfg.video else None)
    try:
        planner_info = _plan(cfg, registry, client, log, runtime,
                             task.instruction, scene_note)
    except LookupError as e:
        planner_info = {"stop": "scene_lookup_error", "final_text": str(e)}

    graded, grading_notes = world, []
    if id_map is not None:
        graded, grading_notes = grading_world(truth, runtime.results,
                                              registry, id_map)
    ok, why = _check(cfg.task, graded)
    summary["grading_notes"] = grading_notes
    attribution = attribute_failure(ok, runtime.results, planner_info["stop"])
    return _finish(cfg, log, t0, summary, runtime.results, ok, why,
                   attribution, planner_info, graded)


def _plan(cfg: TaskConfig, registry: SkillRegistry, client: Any,
          log: RunLog, runtime: Runtime, instruction: str,
          scene_note: str) -> dict[str, Any]:
    """Runs the configured planner; returns its summary entry."""
    if cfg.planner == "scripted":
        out = ScriptedPlanner().run(cfg.task, runtime)
        return {"stop": out.stop, "final_text": out.final_text,
                "plan": out.plan, "fallback": "scripted planner"}
    if cfg.planner == "mock":
        client = MockClient(plan_responder(plan_for(cfg.task, runtime.world),
                                           retries=cfg.mock_retries))
    planner = ClaudePlanner(client, registry, log, cfg.planner_config)
    out = planner.run(instruction, runtime, scene_note)
    info = {**dataclasses.asdict(out),
            "prompt_version": prompts.PROMPT_VERSION,
            "effort": cfg.planner_config.effort}
    if cfg.planner == "mock":
        info["fallback"] = ("MockClient replaying the scripted plan; no LLM, "
                            "tokens and cost are zero")
    return info


def _finish(cfg: TaskConfig, log: RunLog, t0: float, summary: dict[str, Any],
            results: list[contract.SkillResult], ok: bool, why: str,
            attribution: str, planner_info: dict[str, Any],
            final_world: WorldState) -> dict[str, Any]:
    """Completes and writes summary.json and the run_end log line."""
    summary.update({
        "task_success": ok, "task_check": why,
        "task_success_basis": SUCCESS_BASIS,
        "failure_attribution": attribution,
        "n_calls": len(results),
        "calls": [{k: v for k, v in r.to_dict().items() if k != "end_state"}
                  for r in results],
        "planner_result": planner_info,
        "env_construct_s": {r.skill: r.construct_s for r in results
                            if r.construct_s is not None},
        "wall_s": time.time() - t0,
        "final_world": final_world.to_dict(),
        "notes": honesty.notes(),
    })
    (cfg.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    log.write("run_end", task_success=ok, task_check=why,
              failure_attribution=attribution, wall_s=summary["wall_s"])
    return summary
