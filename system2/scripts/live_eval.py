"""Scripted-plan evaluation of the live kitchen chain over random spawns.

Plan per episode: find_objects (ground truth) -> walk_to(fridge_0) ->
open_fridge_door -> walk_to(box_0) -> carry_box; stops at the first failure.
Also runs the teacher-only checks (robot placed at the clip start state).
Writes episodes.jsonl and summary.json to --out.

Example:
    system2/scripts/live.sh eval --episodes 10 --out system2/runs/live_eval/x
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2sys.live import display, layout, nav, sim, skills  # noqa: E402

PLAN = (("find_objects", {}), ("walk_to", {"target_id": skills.FRIDGE_ID}),
        ("open_fridge_door", {"fridge_id": skills.FRIDGE_ID}),
        ("walk_to", {"target_id": skills.BOX_ID}),
        ("carry_box", {"box_id": skills.BOX_ID}))
SPAWN_LO = (0.8, -4.7)
SPAWN_HI = (2.8, -1.4)


def sample_spawn(kitchen: sim.LiveKitchen, rng: np.random.Generator,
                 max_tries: int = 10000) -> tuple[float, float, float]:
    """Samples a robot spawn (x, y, yaw) on free floor inside the spawn box.

    Args:
        kitchen: Built kitchen; its obstacles define the free floor.
        rng: Random generator.
        max_tries: Rejection-sampling attempts before giving up.

    Returns:
        (x, y, yaw) in the kitchen frame, metres and radians.

    Raises:
        RuntimeError: No free cell found in max_tries samples.
    """
    grid = nav.Grid(kitchen.obstacles(), inflate=0.5)
    for _ in range(max_tries):
        x, y = rng.uniform(SPAWN_LO, SPAWN_HI)
        if grid.free([x, y]):
            return (float(x), float(y), float(rng.uniform(-math.pi, math.pi)))
    raise RuntimeError(f"no free spawn in {SPAWN_LO}..{SPAWN_HI}")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson 95% interval [lo, hi] for k successes in n trials."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main() -> None:
    """Runs the scripted chain for --episodes spawns and writes episodes.jsonl and summary.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-s", type=float, default=0.5)
    parser.add_argument("--walker", default="pluto", choices=("pluto", "mjlab"))
    parser.add_argument("--video-first", action="store_true",
                        help="Record episode 0 to <out>/episode_000.mp4.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    kitchen = sim.LiveKitchen(walker=args.walker, settle_s=args.settle_s)
    build_s = kitchen.build()
    model = kitchen.env["fridge"].sim.mj_model
    rng = np.random.default_rng(args.seed)

    teacher = {}
    for name in ("open_fridge_door", "carry_box"):
        kitchen.reset_world()
        o = (kitchen.open_fridge(teleport=True) if name == "open_fridge_door"
             else kitchen.carry_box(teleport=True))
        teacher[name] = {"success": o.success, "category": o.category,
                         "reason": o.reason}
        print(f"teacher-only {name}: {o.success} {o.reason}", flush=True)

    rows = []
    with open(out / "episodes.jsonl", "w") as f:
        for ep in range(args.episodes):
            disp = None
            if args.video_first and ep == 0:
                disp = display.Display(model, video=out / "episode_000.mp4",
                                       realtime=False)
                kitchen.on_step = disp.update
            spawn = sample_spawn(kitchen, rng)
            kitchen.reset_world(spawn)
            sk = skills.LiveSkills(kitchen)
            if disp is not None:
                sk.on_call = lambda n, a, d=disp: setattr(
                    d, "caption", f"{n}({', '.join(a.values())})")
            t0 = time.time()
            steps = []
            for name, call_args in PLAN:
                res = sk.call(name, call_args)
                steps.append({"tool": name, "args": call_args,
                              "ok": res["ok"], "error": res.get("error", ""),
                              "reason": res.get("reason", ""),
                              "metrics": res.get("metrics", {})})
                if not res["ok"]:
                    break
            row = {"episode": ep, "spawn": [round(v, 3) for v in spawn],
                   "success": all(s["ok"] for s in steps)
                   and len(steps) == len(PLAN),
                   "failed_at": next((f"{s['tool']}({','.join(s['args'].values())})"
                                      for s in steps if not s["ok"]), ""),
                   "steps": steps, "sim_s": round(kitchen.sim_time, 1),
                   "wall_s": round(time.time() - t0, 1)}
            rows.append(row)
            f.write(json.dumps(row, default=skills.jsonable) + "\n")
            f.flush()
            print(f"episode {ep}: success={row['success']} "
                  f"failed_at={row['failed_at'] or '-'} spawn={row['spawn']} "
                  f"wall={row['wall_s']}s", flush=True)
            if disp is not None:
                disp.write_video()
                disp.close()
                kitchen.on_step = None

    def stage(tool, target=None):
        ran = [s for r in rows for s in r["steps"] if s["tool"] == tool
               and (target is None or target in s["args"].values())]
        k = sum(s["ok"] for s in ran)
        return {"k": k, "n": len(ran), "ci95": wilson(k, len(ran))}

    n_ok = sum(r["success"] for r in rows)
    summary = {
        "episodes": len(rows), "seed": args.seed, "walker": args.walker,
        "settle_s": args.settle_s,
        "fridge_clip": layout.FRIDGE_CLIP, "box_clip": layout.BOX_CLIP,
        "teacher_only": teacher,
        "full_task": {"k": n_ok, "n": len(rows), "ci95": wilson(n_ok, len(rows))},
        "stages": {"walk_to_fridge": stage("walk_to", skills.FRIDGE_ID),
                   "open_fridge_door": stage("open_fridge_door"),
                   "walk_to_box": stage("walk_to", skills.BOX_ID),
                   "carry_box": stage("carry_box")},
        "build_s": round(build_s, 1),
        "note": "Deterministic nominal physics; episodes differ only in the "
                "robot spawn pose (uniform in the open floor, seeded).",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    kitchen.close()


if __name__ == "__main__":
    main()
