# System 2: skill runtime and Claude planner

System 2 turns a household instruction ("open the fridge, then bring the box next to it") into a
sequence of calls to the trained System 1 skills on a simulated Unitree G1, runs them one at a
time and reports what happened.

> All results are in simulation. Skills and the planner use privileged simulation state
> (object poses, articulation states) not available on hardware without perception. Student
> policies were distilled in simulation only. No hardware validation performed.

**How the skills are run (read before trusting any result).**

- Every skill call runs that skill's own **teacher** policy (fridge M2-train-003 `model_47997`;
  box carry M3-train-006 `model_65500` by default, `--box-teacher run7b` for M3-train-007b
  `model_55000`), not the distilled student. This was Sid's choice. M3-train-006 never puts the
  box down; M3-train-007b does. The live demo (`docs/live.md`) uses M3-train-007b.
- Both teachers replay a mocap reference clip per episode. They are **not goal-conditioned**,
  start from a clip-specific pose, and there is **no walk_to skill**.
- So **each skill call is its own simulation episode** in that skill's eval env. The runtime
  carries world state between calls **symbolically**: `fridge_0.door_open=true` after a
  successful door opening, `box_0` "on the floor near fridge_0" after a successful carry. The box
  carry puts the box down where the clip puts it, not at the destination fixture. The
  destination is only recorded, and the box's position becomes "unknown (symbolic placement)".
- The planner and the skills read privileged sim state. No real robot.
- The G1 actuator model is hardware-identified for the legs only; arms use identified gain
  scales; waist and hands are nominal.

Every run log line for a skill call and every `summary.json` carries these notes
(`s2sys/honesty.py`).

## Architecture

```
instruction + scene.json (ground truth, or a VLM's guess from rendered views)
        │
        ▼
  planner ── scripted: hand-written plan per task (baseline)
        │    claude:   Messages API tool-use loop (claude-opus-5-5); mock: same loop, MockClient
        │  tool call: skill(name, params)            ▲ tool_result: SUCCESS/FAILED, category,
        ▼                                            │ reason, effects, world after the call
  runtime ── schema check → preconditions → run with timeout → log (run_log.jsonl)
        │                                            ▲
        ▼                                            │ success + failure phase from the
  skills ── open_fridge_door(fridge_id)              │ system1/evals recorder (same
            carry_box(box_id, destination_id)        │ definitions as the 500-episode evals)
        │
        ▼
  TeacherRunner ── one mjlab eval env per skill (num_envs=1, kept alive), teacher policy, 50 Hz
        │
        ▼
  WorldState ── symbolic: fixtures, objects, robot (standing/fallen, holding, near)
```

## Layout

| path | what |
|---|---|
| `s2sys/contract.py` | `Skill` base class (skill-contract fields) and `SkillResult` |
| `s2sys/world.py` | `WorldState` from a scene description; compact text for the planner |
| `s2sys/registry.py` | skill registry, strict-schema check, Anthropic tool definitions |
| `s2sys/runtime.py` | one call at a time: validate, preconditions, run, log; call and wall-clock limits |
| `s2sys/sim/teacher_runner.py` | runs one teacher episode in its eval env via `system1/evals` |
| `s2sys/skills/` | `open_fridge_door`, `carry_box`, their teacher checkpoints |
| `s2sys/planner/claude_planner.py` | manual tool-use loop on the Messages API |
| `s2sys/planner/mock.py` | `MockClient` (no API calls) and responders |
| `s2sys/planner/scripted.py` | scripted baseline planner |
| `s2sys/planner/prompts.py` | system prompt + example plans (versioned) |
| `s2sys/perception/vlm.py` | Claude vision → scene JSON, `OllamaVLM` (local model, per-view boxes + floor projection), `MockVLM`, scene scorer |
| `s2sys/perception/overlay.py` | draws the VLM's boxes and ids on the camera views |
| `s2sys/tasks.py` | task suite and success checks; box injection for RoboCasa scenes |
| `s2sys/task_runner.py` | one task end to end → `run_log.jsonl` + `summary.json` |
| `scripts/run.sh` | sets `PYTHONPATH` (both skills, `evals`, PLUTO) and `MUJOCO_GL=egl` |
| `scripts/run_task.py` | CLI |
| `scripts/report_runs.py` | markdown table from `runs/*/summary.json` |
| `examples/kitchen_basic/scene.json` | hand-written scene: fridge_0, counter_0, box_0 |
| `scene/` | RoboCasa kitchen renderer + ground-truth scenes (separate venv, separate work) |
| `s2sys/live/` | live kitchen demo: one G1 in a RoboCasa kitchen, walk / fridge / box policies, Ollama planner and VLM ([`docs/live.md`](docs/live.md)) |
| `scripts/live.sh`, `scripts/live.py`, `scripts/live_eval.py` | live demo entry point, interactive demo, scripted chain eval |
| `scripts/live_planner_batch.sh` | headless planner runs over fixed task phrasings |
| `scripts/view_run.py` | HTML viewer for a task run directory |
| `scene/export_kitchen.py` | exports the live demo's RoboCasa kitchen as static MJCF (RoboCasa env) |
| `tests/` | unit tests (no GPU) and `gpu_smoke.py` |
| `docs/walkthrough.md` | plain-language tour |

## Running

```bash
cd src/s2/system2

# Unit tests (no GPU). ROS puts pytest plugins on PYTHONPATH, so clear it.
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q      # or: pixi run test

# GPU smoke test: one real episode per teacher.
scripts/run.sh tests/gpu_smoke.py

# A task with the scripted planner, real teachers, mp4 per skill call.
scripts/run.sh scripts/run_task.py --task fridge_then_box --planner scripted --seed 0 --video

# Same task through the Claude tool-use loop with a mocked LLM (no API calls).
scripts/run.sh scripts/run_task.py --task fridge_then_box --planner mock --seed 0

# RoboCasa kitchen scene, scene description through the (mock) VLM path; the box is injected.
scripts/run.sh scripts/run_task.py --task fridge_then_box --planner mock --vlm mock \
    --scene scene/out/l11_s34_seed0/scene.json

# RoboCasa kitchen with a box on the floor, scene from a local VLM (Ollama, no API spend).
tmux new-session -d -s ollama 'ollama serve'; ollama pull qwen3-vl:4b
scripts/run.sh scripts/run_task.py --task fridge_then_box --vlm ollama \
    --scene scene/out/l40_s58_seed1_box/scene.json --planner mock --mock-retries 4 \
    --box-teacher run7b --box-clips train --seed 0 --video --out runs/kitchen_vlm_seed0
python scripts/view_run.py runs/kitchen_vlm_seed0

# Results table.
python scripts/report_runs.py
```

Run long batches in a named tmux session. Output: `runs/<id>/run_log.jsonl`, `summary.json` and
`NN_<skill>.mp4` with `--video`. A run directory that already holds a run is refused.

**Real Claude calls** (`--planner claude`, `--vlm claude`) cost money and need credentials:
`ant auth login` (or set `ANTHROPIC_API_KEY`), and the flag `--allow-api-spend`. They have not
been run yet.

Tasks (`s2sys/tasks.py`):

| task | instruction | feasible with the skills |
|---|---|---|
| `open_fridge` | Open the fridge. | yes |
| `box_to_counter` | Carry the box over to the counter and put it down next to it. | yes (symbolic destination) |
| `fridge_then_box` | Open the fridge, then bring the box over and put it down next to the fridge. | yes (symbolic destination) |
| `box_on_counter` | Put the box on top of the counter. | no: tests that the planner declines |

## Protocol details

- **Seeds.** Call *i* of a task runs its episode with seed `--seed + i`. The eval command picks
  the clip from the seeded RNG, uniform over the eval clips, as in the 500-episode evals. Same
  seed ⇒ same initial state; trajectories can differ slightly (MuJoCo Warp GPU solve is not
  bitwise reproducible).
- **Eval env.** Built with `system1/evals/core/runner.build_cfg` under the `nominal` condition:
  the fridge eval cfg as is; box carry with the play cfg's DR events removed and actuator delay
  0. Held-out clips, as in the skills' eval reports.
- **Success and failure category** come from the evals recorder and `adapter.label`, unchanged:
  fridge `approach / hook / pull / after_open`, box `approach / lift / hold / carry_place`.
  Runtime categories: `precondition`, `invalid_params`, `unknown_skill`, `timeout`,
  `step_limit`, `wall_limit`, `runtime_error`.
- **Effects** are applied only on success. On failure the world is unchanged, except that a fall
  termination sets the robot to `fallen`. Nothing can get it up, so later calls fail their
  preconditions and the task ends.
- **Box injection.** RoboCasa scenes have no box like the one box carry was trained on, so the
  runtime adds `box_0` on the floor (default: under the first camera's xy, `--box-xy` to set it).
  It is marked `[added by runtime]` in the planner's scene text and in `summary.json`.
- **Limits.** The runtime enforces the call limit (default 8) and the wall-clock limit (1800 s).
  Calls past the call limit are rejected and returned to the planner as errors.
- **Task success** is checked on the symbolic world after the calls
  (`summary.json: task_success_basis`). With `--vlm`, the planner acts on the VLM's scene, but
  success is graded on the ground truth: the successful calls' effects are replayed on the
  ground-truth world through the VLM→truth id match (`score_scene`, 1 m radius). A call that
  names an id with no ground-truth match counts for nothing (`grading_notes`). The planner is
  told whether its scene is exact sim state or a VLM estimate.
- **Failure attribution**: `skill (<skill>: <phase>)` (a fall is blamed even if
  rejected calls follow it), `planner (...)` (including runs whose last call succeeded but the
  goal wasn't reached), `timeout`, or `perception` (VLM output unusable). A **handoff** failure can't happen here, because every call starts from the skill's
  own training start state in a fresh episode. That is also why handoffs are not tested.
- **Mock planner.** `--planner mock` runs the real Claude loop code, but the "model" is a
  `MockClient` that replays the scripted plan and stops after the first error. It tests the
  loop, the tool-result plumbing and logging, not planning quality. Tokens and cost are zero.

## Planner request (claude_planner.py)

`client.beta.messages.create` with `model="claude-opus-5-5"`, `thinking={"type": "adaptive"}`,
`output_config={"effort": "high"}`, the skills as `strict: true` tools,
`tool_choice={"type": "auto", "disable_parallel_tool_use": True}`, the system prompt as a
cached block, top-level automatic `cache_control` for the growing conversation,
`betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"` (server-side refusal
fallback). The scene and instruction come after the cached prefix. `stop_reason` values handled:
`tool_use`, `end_turn`, `pause_turn`, `max_tokens`, `refusal`. Usage, including
`cache_read_input_tokens` and `cache_creation_input_tokens`, is summed per task and priced in
`summary.json`.

## Limitations

- Not a chained single-scene rollout. Skill episodes are independent, and the robot never walks
  between fixtures.
- `carry_box` does not deliver the box to the destination in sim. The destination is symbolic.
- One training seed per teacher. Skill success rates come from each skill's own eval report:
  fridge held-out 366/500 = 73.2%; box carry M3-train-007b held-out 18/500 = 3.6% placed
  (41/500 carried), M3-train-006 held-out 81/500 = 16.2% carried, never put down.
- The skills run in their own training scenes (mjlab fridge and box assets), not in the RoboCasa
  kitchen. RoboCasa supplies the scene description, and the rendered views are for the VLM.
- Claude planner and Claude VLM paths are tested only with mocks. No real API call has been made.
- `--vlm ollama` (qwen3-vl:4b, run `runs/kitchen_vlm_seed0`): the VLM runs on the RoboCasa
  kitchen renders, but the skills execute in their own training scenes; the robot is not in the
  kitchen. One run, one scene, one seed: fridge and box found (xy error 0.35 m and 0.15 m),
  fixture recall 7/24, object recall 1/5 (counter food reported as "food"), 7 false positives.
  Positions come from projecting each 2D box onto the floor with the known camera pose, not from
  the model. Not a benchmark.
- Planner cost is priced at Claude Opus 5.5 rates. Turns served by a server-side fallback model
  (listed in `planner_result.models`) are priced wrongly.
