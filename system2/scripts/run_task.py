"""Runs one System 2 task with the real System 1 teachers.

    scripts/run.sh scripts/run_task.py --task fridge_then_box \
        --planner scripted [--scene PATH] [--vlm mock] [--seed 0] [--video]

--planner claude and --vlm claude call the Anthropic API and need
--allow-api-spend plus credentials (`ant auth login` or ANTHROPIC_API_KEY).
--vlm ollama uses a local model served by `ollama serve` (no API spend).
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from s2sys.perception.vlm import (OLLAMA_HOST, OLLAMA_MODEL, ClaudeVLM,
                                  MockVLM, OllamaVLM)
from s2sys.planner.claude_planner import PlannerConfig
from s2sys.runtime import Limits
from s2sys.task_runner import PLANNERS, TaskConfig, run_task
from s2sys.tasks import TASKS

SYSTEM2 = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = SYSTEM2 / "examples/kitchen_basic/scene.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--planner", required=True, choices=PLANNERS)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--vlm", choices=("none", "mock", "claude", "ollama"),
                        default="none",
                        help="none: planner reads the ground-truth scene")
    parser.add_argument("--vlm-model", default=OLLAMA_MODEL,
                        help="Ollama model tag for --vlm ollama")
    parser.add_argument("--vlm-host", default=OLLAMA_HOST)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path,
                        help="default system2/runs/<time>_<task>_<planner>")
    parser.add_argument("--max-calls", type=int, default=Limits.max_calls)
    parser.add_argument("--max-wall-s", type=float,
                        default=Limits.max_wall_s)
    parser.add_argument("--effort", default=PlannerConfig.effort,
                        choices=("low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--box-xy", type=float, nargs=2,
                        help="floor xy of the injected box (scenes without "
                             "one); default: first camera xy, else 0 0")
    parser.add_argument("--mock-retries", type=int, default=0,
                        help="mock planner: failed calls re-issued in total")
    parser.add_argument("--box-teacher", choices=("run6", "run4", "run7b"),
                        default="run6")
    parser.add_argument("--box-clips", choices=("eval", "train"),
                        default="eval",
                        help="carry_box clip pool: held-out or training")
    parser.add_argument("--video", action="store_true",
                        help="record every skill episode to mp4")
    parser.add_argument("--allow-api-spend", action="store_true",
                        help="required for --planner claude / --vlm claude")
    return parser.parse_args()


def main() -> None:
    """Runs one task end to end."""
    args = _parse_args()
    uses_api = args.planner == "claude" or args.vlm == "claude"
    if uses_api and not args.allow_api_spend:
        raise SystemExit("--planner/--vlm claude make paid API calls; "
                         "pass --allow-api-spend")
    client = None
    if uses_api:
        import anthropic

        client = anthropic.Anthropic()
    vlm = None
    if args.vlm == "mock":
        vlm = MockVLM(json.loads(args.scene.read_text()))
    elif args.vlm == "claude":
        vlm = ClaudeVLM(client, effort=args.effort)
    elif args.vlm == "ollama":
        vlm = OllamaVLM(model=args.vlm_model, host=args.vlm_host)

    from s2sys.skills import teacher_registry

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = args.out or SYSTEM2 / "runs" / f"{stamp}_{args.task}_{args.planner}"
    cfg = TaskConfig(
        task=args.task, planner=args.planner, scene_path=args.scene.resolve(),
        out_dir=out, seed=args.seed,
        limits=Limits(max_calls=args.max_calls, max_wall_s=args.max_wall_s),
        box_xy=tuple(args.box_xy) if args.box_xy else None, video=args.video,
        mock_retries=args.mock_retries,
        planner_config=PlannerConfig(effort=args.effort))
    registry = teacher_registry(render=args.video,
                                box_teacher=args.box_teacher,
                                box_clips=args.box_clips)
    try:
        summary = run_task(cfg, registry, client, vlm)
    finally:
        registry.close()
    for i, call in enumerate(summary["calls"]):
        status = ("SUCCESS" if call["success"]
                  else f"FAILED ({call['failure_category']})")
        print(f"[{i}] {call['skill']}({call['params']}): {status} "
              f"{call['duration_s']:.1f} s; {call['reason']}")
    print(f"task {args.task}: success={summary['task_success']} "
          f"({summary['task_check']}) attribution="
          f"{summary['failure_attribution'] or '-'} "
          f"wall={summary['wall_s']:.1f} s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
