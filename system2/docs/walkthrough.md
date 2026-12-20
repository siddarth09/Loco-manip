# System 2 walkthrough

A short tour of how System 2 works and how to check each piece yourself.

## The idea in one paragraph

You give the robot an instruction, like "open the fridge, then bring the box next to it". A
**planner** decides which skill to call next. The **runtime** checks the call is sensible and
runs it. The **skill** runs one of your trained teachers in simulation and reports success or the
failure phase. A **world state** remembers what changed (the fridge is now open), and the
planner sees that before deciding the next step.

## One honest caveat first

Both teachers replay a mocap clip. They can't be told "go to the counter", they start from
their clip's own pose, and there's no walking skill to get the robot from the fridge to the box.
So every skill call is its **own fresh simulation episode** in that skill's eval scene, and the
world state between calls is just bookkeeping: "fridge_0.door_open = true", "box_0 is on the
floor next to fridge_0". The box carry puts the box down wherever its clip puts it. The
"next to fridge_0" part is only recorded, never simulated. Every log and summary says this.

## Walking through a run

`scripts/run.sh scripts/run_task.py --task fridge_then_box --planner scripted --video`

1. **Scene → world** (`s2sys/world.py`). The scene file lists fixtures (fridge_0, counter_0),
   objects (box_0) and cameras. `WorldState.from_scene` turns it into Python objects.
   `world.to_text()` is the short text the planner reads. RoboCasa scenes have no box, so
   `tasks.ensure_box` adds one and marks it `[added by runtime]`.
2. **Planner** (`s2sys/planner/`). Three options:
   - `scripted.py`: a hand-written plan per task. It stops at the first failure. This is the
     baseline that separates "the skill failed" from "the planner chose badly".
   - `claude_planner.py`: the real loop. It sends Claude the scene and instruction with the
     skills as tools, runs whatever skill Claude calls, sends the result back, and repeats until
     Claude says it's done.
   - `mock`: the same Claude loop, but `mock.py` plays Claude's part by replaying the scripted
     plan. This tests the loop without spending money.
3. **Runtime** (`s2sys/runtime.py`). For each call it runs four checks in order:
   - Does the skill exist?
   - Do the arguments match the skill's JSON schema exactly?
   - Do the preconditions hold? For example: is the fridge already open, is the robot fallen,
     is the box on the floor?
   - Are we inside the call limit and the time limit?

   If any check fails, the skill **doesn't run**, and the planner gets an error explaining why.
   Otherwise the skill runs with a seed of `--seed + call number`. Every call is written to
   `run_log.jsonl`.
4. **Skill** (`s2sys/skills/fridge.py`, `boxcarry.py`). Each holds the planner-facing
   description (what it does, when to use it, what goes wrong, its measured success rate), the
   argument schema and the preconditions. `teacher_skill.py` has the shared part: run one
   episode, turn the eval record into a `SkillResult`, apply the effect on success, mark the
   robot fallen if a fall termination fired.
5. **Teacher episode** (`s2sys/sim/teacher_runner.py`). This builds the skill's eval env exactly
   like `system1/evals` does, with the same cfg, the same recorder and the same success and
   failure labels, so nothing is re-implemented. It adds one thing on top: start and end
   positions of the robot (and the box), so the result can say "box moved 1.6 m in sim". The env
   is built once per skill and reset for every call. Build times are logged as `construct_s`
   on the first call of each skill and as `env_construct_s` in `summary.json`.
6. **Result** (`s2sys/contract.py`, `SkillResult`). It holds success, failure category, a
   one-line reason, duration, sim steps, metrics (door angle, lift height, clip name), the
   effects applied and the world afterwards. `planner_text()` is what Claude would read.
7. **Summary** (`s2sys/task_runner.py`). It checks the task's success condition on the final
   world (`tasks.py`), attributes a failure to the skill, the planner or a timeout, and writes
   `summary.json`.

## How to check each piece

| piece | check |
|---|---|
| world, registry, runtime, planners, VLM scorer | `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests` |
| real teachers wired correctly | `scripts/run.sh tests/gpu_smoke.py` (one episode each, exit 0) |
| what the robot actually did | `--video`, then watch `runs/<id>/00_open_fridge_door.mp4` |
| what the planner saw and said | `runs/<id>/run_log.jsonl`: `planner_turn` lines hold the content, `skill_call` lines hold result + world |
| all runs at a glance | `python scripts/report_runs.py` |

## The Claude request, briefly

Tools (one per skill, `strict: true`) and the system prompt come first and are cached. The
scene and instruction come after, because they change every task. Claude may call one tool per
turn (`disable_parallel_tool_use`). A failed skill comes back with `is_error: true`, so Claude
can retry or give up. Thinking is adaptive with effort `high`. If a safety classifier declines,
the request falls back server-side (`fallbacks="default"`). The runtime, not Claude, enforces
the limits. Nothing here has called the real API yet: you need `ant auth login` and
`--allow-api-spend`.

## Perception (VLM)

`perception/vlm.py` sends the rendered RoboCasa views (`scene/out/<name>/view_*.png`) to Claude
and asks for a scene JSON in the same format, using a strict output schema. `score_scene`
compares it with the ground truth: per-category recall and precision with a 1 m match radius,
mean position error, and "was the fridge found". `MockVLM` returns the ground truth, so
`--vlm mock` tests the plumbing and scores 100% by construction.

### Local VLM (`--vlm ollama`)

`OllamaVLM` sends each view separately to a model served by `ollama serve` (default
`qwen3-vl:4b`) and asks for categories, a 2D box per item (Qwen's 0..1000 convention, converted
to pixels as `bbox_px`), door state and support. The JSON is parsed tolerantly (fences, prose,
and Ollama's habit of putting qwen3-vl output in the `thinking` field). A 4B model cannot give
metric world positions: asking it for them, with all four views in one request, returned every
entry at about (0.7, -0.5, 0) and no boxes. So each box's bottom centre is projected onto the
floor (or a 0.91 m counter-top plane for objects not on the floor) using the camera pose in
`scene.json`, and same-category detections within 0.6 m across views are fused. Fixture
positions land on the front face, not the base centre, so expect ~half the depth in error.
`overlay.py` writes `overlay_<view>.png` into the run directory; `view_run.py` shows them at the
top of the page with the parsed scene and its score. The model is unloaded after the call to
free VRAM for the skill episodes. Check it: `tests/test_perception.py` (fake HTTP responder) and
`runs/kitchen_vlm_seed0/index.html`.

The VLM sees the RoboCasa kitchen; the skills still run in their own training scenes. The robot
is not in the kitchen.

## What to change to improve System 2

- **Skill descriptions** (`skills/*.py`) and **example plans** (`planner/prompts.py`): this is
  how the planner learns. Bump `PROMPT_VERSION` when you change the prompt.
- **New skill**: subclass `TeacherSkill` (or `Skill`), fill in the contract fields, and register
  it in `skills/__init__.py`. The registry refuses it if a field is missing or the schema isn't
  strict.
