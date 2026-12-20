"""Live kitchen demo: type a task, a local LLM plans it, the G1 executes it.

One simulated G1 in the RoboCasa layout 3 / style 3 kitchen (our trained
fridge in the RoboCasa fridge slot). A local VLM (Ollama) finds the fridge
and the box in room-camera renders; a local LLM (Ollama) turns the typed
task into skill calls; the walk, fridge and box-carry RL policies execute
them. Run logs go to --out.

Examples:
    system2/scripts/live.sh                      # native viewer, asks for a task
    system2/scripts/live.sh --task "open the fridge, then bring the box next to it" \
        --viewer none --video runs/live/live.mp4
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2sys.live import display, layout, ollama_planner, perception  # noqa: E402
from s2sys.live import sim, skills  # noqa: E402

HONESTY = (
    "All results are in simulation. Skills and the planner use privileged "
    "simulation state (object poses, articulation states) not available on "
    "hardware without perception. Student policies were distilled in "
    "simulation only. No hardware validation performed.")


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", help="Task text; omit to type it at a prompt.")
    p.add_argument("--viewer", default="native",
                   choices=("native", "viser", "none"))
    p.add_argument("--video", help="Record an mp4 here.")
    p.add_argument("--perception", default="vlm", choices=("vlm", "gt"),
                   help="find_objects: local VLM (falls back to ground truth "
                        "per object, labelled) or ground truth only.")
    p.add_argument("--model", default=ollama_planner.DEFAULT_MODEL,
                   help="Ollama planner model.")
    p.add_argument("--ollama-url", default=ollama_planner.DEFAULT_URL)
    p.add_argument("--walker", default="pluto", choices=("pluto", "mjlab"))
    p.add_argument("--speed", type=float, default=1.0,
                   help="Viewer playback speed (x real time).")
    p.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                   default=layout.ROBOT_SPAWN)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--max-texture", type=int, default=None, metavar="PX",
                   help="Downscale kitchen textures to this side (e.g. 512) "
                        "to save GPU memory; default keeps RoboCasa's.")
    p.add_argument("--out", help="Run dir (default system2/runs/live/<time>).")
    return p.parse_args()


def main() -> None:
    """Builds the kitchen and runs typed tasks until an empty line or EOF."""
    args = parse_args()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(args.out) if args.out else layout.SYSTEM2 / "runs/live" / stamp
    out.mkdir(parents=True, exist_ok=True)
    print("[live] building kitchen + walk/fridge/box policies ...", flush=True)
    kitchen = sim.LiveKitchen(walker=args.walker,
                              max_texture=args.max_texture)
    build_s = kitchen.build()
    print(f"[live] built in {build_s:.0f} s", flush=True)
    disp = display.Display(kitchen.env["fridge"].sim.mj_model,
                           viewer=args.viewer,
                           video=Path(args.video) if args.video else None,
                           realtime=args.viewer != "none", speed=args.speed,
                           step_dt=kitchen.step_dt)
    kitchen.on_step = disp.update
    kitchen.reset_world(tuple(args.spawn))
    if args.viewer == "viser":
        print("[live] viser viewer at http://localhost:8080", flush=True)

    task_no = 0
    tasks = [args.task] if args.task else None
    while True:
        if tasks is not None:
            if not tasks:
                break
            task = tasks.pop(0)
        else:
            try:
                task = input("\n[live] task (empty to quit, 'reset' to reset "
                             "the kitchen)> ").strip()
            except EOFError:
                break
            if not task:
                break
            if task == "reset":
                kitchen.reset_world(tuple(args.spawn))
                continue
        task_no += 1
        run_task(task, kitchen, disp, args, out / f"task_{task_no:02d}")
    if args.video:
        path = disp.write_video()
        print(f"[live] video: {path}", flush=True)
    if args.viewer == "native" and disp.open:
        print("[live] close the viewer window to exit", flush=True)
        while disp.open:
            time.sleep(0.2)
    disp.close()
    kitchen.close()


def run_task(task: str, kitchen: sim.LiveKitchen, disp: display.Display,
             args: argparse.Namespace, out: Path) -> None:
    """Plans and executes one task; writes run.json and transcript.json to out.

    Args:
        task: The typed task.
        kitchen: Built kitchen with the walk, fridge and box envs.
        disp: Viewer / video mirror.
        args: Parsed command line.
        out: Task run directory.
    """
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[task] {task}", flush=True)

    def caption(name, call_args):
        disp.caption = (f"task: {task}\nstep: {name}("
                        f"{', '.join(f'{k}={v}' for k, v in call_args.items())})")

    sk = skills.LiveSkills(kitchen, on_call=caption)

    def on_event(kind, payload):
        if kind == "assistant":
            print(f"[planner] {payload}", flush=True)
        elif kind == "call":
            name, call_args = payload
            print(f"[plan] -> {name}({json.dumps(call_args)})", flush=True)
        elif kind == "result":
            name, res = payload
            status = "OK" if res.get("ok") else f"FAILED ({res.get('error')})"
            print(f"[skill] {name}: {status}: {res.get('reason', '')}",
                  flush=True)
            if name == "find_objects" and res.get("ok"):
                print(f"[skill]   source: {res.get('source')}", flush=True)
                for o in res.get("objects", []):
                    print(f"[skill]   {o['id']} ({o['category']}) at "
                          f"{o['position']} [{o.get('position_source', '')}]",
                          flush=True)

    planner = ollama_planner.OllamaPlanner(
        sk.call, ollama_planner.OllamaConfig(model=args.model,
                                             url=args.ollama_url),
        on_event=on_event)
    if args.perception == "vlm":
        sk.perceive = perception.VlmPerceiver(sk, disp, out / "views",
                                              before=planner.unload)
    t0 = time.time()
    outcome = planner.run(task, max_steps=args.max_steps)
    disp.caption = f"task: {task}\ndone ({outcome.stop})"
    world = {"robot": vars(kitchen.robot_pose()),
             "door_deg": round(kitchen.door_deg(), 1),
             "box": vars(kitchen.box_pose()[0]),
             "fallen": kitchen.fallen()}
    record = {
        "task": task, "planner_model": args.model,
        "prompt_version": ollama_planner.PROMPT_VERSION,
        "perception": args.perception, "walker": args.walker,
        "fridge_clip": layout.FRIDGE_CLIP, "box_clip": layout.BOX_CLIP,
        "stop": outcome.stop, "error": outcome.error,
        "final_text": outcome.final_text, "turns": outcome.turns,
        "tokens": outcome.tokens, "llm_s": round(outcome.llm_s, 1),
        "wall_s": round(time.time() - t0, 1),
        "calls": [{"tool": c.name, "args": c.args, "result": c.result,
                   "wall_s": round(c.wall_s, 1)} for c in sk.calls],
        "world_end": world, "honesty": HONESTY,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2,
                                             default=skills.jsonable))
    (out / "transcript.json").write_text(json.dumps(
        planner.transcript, indent=2, default=skills.jsonable))
    print(f"[task] stop={outcome.stop} turns={outcome.turns} "
          f"llm={outcome.llm_s:.0f}s wall={record['wall_s']:.0f}s "
          f"door={world['door_deg']} deg log={out}", flush=True)
    if outcome.error:
        print(f"[task] error: {outcome.error}", flush=True)


def _install_sigint() -> None:
    """First Ctrl-C raises KeyboardInterrupt; a second one exits at once."""
    pressed = []

    def handler(signum, frame):
        del signum, frame
        if pressed:
            _exit_now(130)
        pressed.append(True)
        print("\n[live] interrupt: stopping (Ctrl-C again to force)",
              flush=True)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)


def _exit_now(code: int) -> None:
    # Skip interpreter teardown: the passive viewer thread and CUDA contexts
    # block a normal exit after an interrupt.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    _install_sigint()
    try:
        main()
    except KeyboardInterrupt:
        print("\n[live] interrupted", flush=True)
        _exit_now(130)
    except Exception:  # pylint: disable=broad-except
        traceback.print_exc()
        _exit_now(1)
    _exit_now(0)
