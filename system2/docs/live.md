# Live kitchen demo: typed task -> local LLM -> G1 RL policies in a RoboCasa kitchen

All results are in simulation. Skills and the planner use privileged simulation state (object poses, articulation states) not available on hardware without perception. Student policies were distilled in simulation only. No hardware validation performed.

One simulated G1 in the RoboCasa **layout 3 / style 3** (L-shaped) kitchen. You type a task,
a local LLM (Ollama) turns it into skill calls, a local VLM (Ollama) finds the fridge and the
box in rendered room views, and our RL policies execute the calls: walk to the fridge, open
it with the fridge teacher, walk to the box, carry it with the box-carry teacher.
No Anthropic API calls.

## Run it

```sh
cd ~/projects25/src/s2/system2
scripts/live.sh                    # native MuJoCo viewer; asks for a task at the prompt
scripts/live.sh --task "open the fridge, then bring the box next to it"
scripts/live.sh --task "..." --viewer none --video runs/live/live.mp4   # headless mp4
scripts/live.sh --viewer viser     # browser view at http://localhost:8080
scripts/live.sh --perception gt    # skip the VLM; find_objects returns sim ground truth
scripts/live.sh eval --episodes 30 --seed 1 --out runs/live_eval/<name>   # scripted chain eval
scripts/live_planner_batch.sh runs/live/<name>                           # 5 planner runs
```

With pixi, from the repository root: `pixi run live`, `pixi run live-video --task "..."`,
`pixi run live-eval ...` (see the top-level README). Without pixi, set `PYTHON` to an interpreter
that has mjlab installed (default: `python` on `PATH`). Checkpoint paths come from
`s2sys/live/layout.py` and can be overridden with `S2_FRIDGE_CKPT`, `S2_BOX_CKPT`,
`S2_PLUTO_WALK_CKPT` and `S2_MJLAB_WALK_CKPT`. Ctrl-C stops the run; a second Ctrl-C exits
immediately.

Needs the Ollama server running (`ollama serve`) with `qwen3:4b-instruct` (planner) and
`qwen3-vl:4b` (VLM) pulled. At the interactive prompt, `reset` puts the kitchen back to its start
state and an empty line quits. Each task writes `run.json` (calls, results, tokens, end state),
`transcript.json` (the planner messages) and `views/` (VLM input images and output) under
`runs/live/<time>/task_NN/`. The viewer camera tracks the pelvis; press Esc in the viewer to free it.

## What is in the scene

| Part | What it is |
|---|---|
| Kitchen | RoboCasa layout 3 / style 3, fixtures only, exported by `scene/export_kitchen.py` (runs in `.venv-robocasa`) to `scene/out/live_l3_s3/kitchen.xml`. The RoboCasa robot, the sampled counter objects and **the RoboCasa fridge are removed**. All fixture joints are dropped (doors and drawers are frozen shut). Only primitive collision geoms are kept (collision meshes removed); they are invisible (group 3). The floor collision is mjlab's plane; the RoboCasa floor is visual. |
| Fridge | **Our trained fridge model** (`system1/skills/fridge/fridge/assets/fridge.py`, the one M2-train-003 was trained on), placed in the RoboCasa fridge's slot: door face on the RoboCasa fridge's front plane, cabinet centred on its lateral axis, facing the same way (-x). RoboCasa's tall housing cabinet stays around it; our fridge is smaller than RoboCasa's. |
| Box | The box-carry DiPLO box (0.336 x 0.336 x 0.34 m, 3 kg nominal), on the floor. Its start pose is chosen so the carry clip's put-down point lands at (3.45, -3.15), about 0.9 m from the fridge's handle side, with the carry heading +x. |
| Robot | 29-DoF G1 with rubber hands, spawned standing at (1.2, -3.9) facing +x by default (`--spawn X Y YAW`). |

Placement checks (renders read before use): top-down, fridge front and an oblique door-open view;
with the door forced to 60, 100 and 110 deg there are no fridge-kitchen contacts. The door swings
toward the front wall (0.8 m of floor between the housing and the wall), so it clears the counters;
the fridge clip's robot start (0.75 m in front of the hinge) is on open floor. The box clip's
1.4 m carry path is on open floor, 1 m or more from the counters.

## Policies and clips

| Skill | Policy | Notes |
|---|---|---|
| walk | PLUTO velocity policy on the identified G1: `~/projects25/src/logs/rsl_rl/pluto_g1_velocity_identified/2026-09-22_08-01-20/model_32000.pt`, task `Pluto-Velocity-Flat-G1-Identified-DR` (play cfg, no delay) | Identified **leg** actuators (PLUTO sysID); arms, waist and wrists are the upstream mjlab actuators. Not the stock mjlab policy; see "Walking" below. |
| open_fridge_door | Fridge teacher M2-train-003 `model_47997.pt`, task `Fridge-G1-Teacher` (train clips), nominal eval cfg | Clip **s46_1830** (train split, 14/14 in the trainclips eval). |
| carry_box | Box-carry teacher M3-train-007b `model_55000.pt`, task `Boxcarry-G1-Teacher` (train clips), nominal eval cfg, actuator delay 0 | Clip **sub3_largebox_003_original** (train split; 4/4 in the trainclips_placed eval, and all 8 of its D4 variants at 100%). |

The clips were selected, not sampled: both are train clips with 100% success in the trainclips
evals; the box clip also because its box path (1.44 m) fits the open floor. The teachers use the identified G1 with the identified
per-joint arm gains (legs identified, arms identified gain scales, waist and hands nominal).

## How the chain works (`s2sys/live/`)

| File | What |
|---|---|
| `layout.py` | Frames, poses, checkpoints, clip choices, fridge and box placement. |
| `scene.py` | Kitchen MjSpec (plus ceiling lights) and a CPU preview builder. |
| `envs.py` | Three mjlab env cfgs (walk, fridge teacher, box teacher), num_envs = 1, each with the entities robot, fridge, box, kitchen in the same order. The teacher cfgs are the evals' nominal play cfgs (`evals.core.runner.build_cfg`, same recorder and success definition) with the motion command subclassed so the reference is anchored to the object's pose in the kitchen instead of the env origin. |
| `sim.py` | `LiveKitchen`: builds the envs and policies and runs `walk_to`, `open_fridge`, `carry_box` on one shared world state (qpos, qvel, mocap), copied into whichever env runs the next skill. |
| `nav.py` | Occupancy grid (fixture footprints, fridge, open door, box; inflated 0.32 m), A* with line-of-sight shortcutting, and the velocity-command controller. |
| `skills.py` | The 4 planner tools, schema validation, preconditions, results. |
| `perception.py` | `find_objects` with the VLM. |
| `ollama_planner.py` | Tool-calling loop on Ollama `/api/chat`. |
| `display.py` | CPU mirror of the active env for the native / viser viewer and the mp4. |

**Handover.** A teacher episode resets its env (writes the clip's start state, places the
reference at the object), then the actual world state is written over it. The robot therefore
starts the clip at its first frame (fridge) or the pre-grasp window start (box) from wherever
walking left it, standing still. The box reference is anchored to the box's *actual* pose at
that moment (choosing the 90 deg yaw symmetry closest to the planned carry heading). Walking ends
with 0.5 s of standing (`settle_s`). No blending, no teleport. `teleport=True` (teacher-only checks)
instead starts the robot exactly at the clip's start state.

**Walking.** Phases: follow the A* path to a point 0.6 m behind the skill's start pose, turn in
place to the start heading, walk straight onto the start point, turn in place again, stand. The
walk_to targets are the clips' start poses relative to the object (pelvis xy and yaw).

Both walking policies ignore small commands, measured in the kitchen (mean body velocity over
2-3 s of a constant command, from standing):

| Command (vx, vy, wz) | stock mjlab G1 policy | PLUTO identified policy |
|---|---|---|
| (0.6, 0, 0) | 0.53 m/s | not measured |
| (0.3, 0, 0) | not measured | 0.235 m/s |
| (0.25, 0, 0) | about 0 | 0.165 m/s |
| (0.15, 0, 0) | about 0 | about 0 |
| (0.1, 0, 0) | about 0 | not measured |
| (0, 0.2, 0) | not measured | 0.014 m/s lateral |
| (0, 0, 0.2) | not measured | 0.10 rad/s |
| (0, 0, 0.5) | 0.026 rad/s | 0.24 rad/s |

The identified-actuator variant of the stock policy tracked worse than the stock one.

The stock mjlab policy (`~/mjlab/logs/rsl_rl/g1_velocity/2026-05-07_16-53-26/model_59999.pt`)
cannot turn in place or creep, and stopped 0.26 m short of the fridge start pose (60 s timeout).
The PLUTO identified policy can, so it is the default (`--walker mjlab` still selects the stock
one). The controller uses a minimum command (0.25 m/s forward, 0.5 rad/s turn) and no lateral
motion for that reason.

**Perception.** Two fixed room cameras (from the doorway side, 2.2 m high, not aimed at the
objects) are rendered and sent to `s2sys.perception.vlm.OllamaVLM` (qwen3-vl:4b). Positions come
from projecting the 2D box bottoms onto the floor. Each sim object (fridge_0, box_0) takes the
nearest VLM detection of its category within 1.5 m; a missed object falls back to ground truth
and is labelled so in the tool result. **The skills always act on simulation state**
(the fridge pose, the box pose and the clip start poses), not on the VLM positions. The planner
model is unloaded before the VLM call so both fit in 8 GB next to the sim (about 2.4 GB).

**Planner.** `qwen3:4b-instruct` (Ollama, temperature 0, `think: false`), prompt version
`live-v1`. Tools: `find_objects`, `walk_to(target_id)`, `open_fridge_door(fridge_id)`,
`carry_box(box_id)`. One call is run per turn (extra calls in a turn get a "not run" result); a
JSON call written in text instead of a tool call is parsed and run. Limits enforced by the loop:
12 calls, 900 s. Preconditions are checked from sim state (find_objects first, robot at the
skill's start pose within 0.20 m / 15 deg, door not already open, box on the floor, robot not
fallen). **The box's destination is set by the clip, not the planner**; the tool description says
so. `qwen3-vl:4b` and `qwen3:4b` were too slow as planners: both are thinking models and spent about
1200 tokens reasoning per turn even with `think: false` and `/no_think` (about 40 s and 17 s per
turn). `qwen3:4b-instruct` made a direct tool call in about 4 s.

**GPU memory (8 GB card).** The planner model is unloaded (keep_alive 0) before every skill
call and when the task ends; it reloads for the next turn, which takes a few seconds. The VLM
unloads itself after `describe`. RoboCasa's textures total 336 MB per compiled model (2048 px
sides), and every compiled model (three envs and the viewer mirror) carries them; `--max-texture 512` downscales
them to 92 MB per model at load time.

## Results

Deterministic nominal physics (no DR, no noise, no actuator delay). Teacher-only checks are
therefore single deterministic episodes (repeat runs gave the same outcome to 0.1 deg / 3 mm).
Chain episodes differ only in the robot's spawn pose, uniform on the open floor
(x 0.8-2.8, y -4.7 to -1.4, any yaw), seeded.

| Check | Result |
|---|---|
| Fridge teacher alone in the kitchen (robot at the clip start state) | success; door max 110 deg (hinge limit), final 108 deg |
| Box teacher alone in the kitchen | success; put down 0.09 m from the clip end point |
| Scripted chain, seed 0 (`runs/live_eval/2026-12-20_chain10`) | full task 10/10 [0.722, 1.0] |
| Scripted chain, seed 1 (`runs/live_eval/2026-12-20_chain30_seed1`) | full task 30/30 [0.886, 1.0]; every stage 30/30 |
| Handover error, seed 1 (pelvis at teacher start vs clip start) | fridge: median 2.4 cm, max 6.3 cm, max 7.8 deg; box: median 9.3 cm, max 10.5 cm, max 7.9 deg |
| Planner + VLM, `runs/live/test2` (spawn default) | VLM found both objects; 5/5 calls OK; final answer after 6 turns; wall 58 s |
| Planner + VLM, `runs/live/2026-12-20_planner5/run_0` ("open the fridge, then bring the box next to it") | VLM found both; 5/5 calls OK; door 110 deg, box put down 0.08 m from the clip end; 6 turns, llm 12 s, wall 92 s |
| Planner, `runs/live/test1` | VLM request failed (CUDA OOM, before the planner-unload fix); labelled ground-truth fallback; 5/5 calls OK |

Brackets are Wilson 95% intervals. The 5-phrasing planner batch (`scripts/live_planner_batch.sh`) was
stopped after run_0 to free the GPU; runs 1-4 have no result. Planner behaviour on other phrasings
(including the out-of-scope "put the box inside the fridge") is untested. 40/40 chain episodes succeeding is a result about this one
fixed layout, two fixed clips and nominal physics; it says nothing about other kitchens,
placements, clips or randomized physics. The teachers' own 500-episode evals are the measure of
the skills (fridge held-out 366/500 = 73.2%, box train clips 433/500 = 86.6%).

## Limitations

- Each skill runs in its own env with its own robot actuator config (walk: PLUTO identified legs
  + upstream arms; teachers: identified legs + identified arm gains). The MJCF, joints and bodies
  are the same, and the full state is copied at every handover, but the actuator model changes
  between walking and the teachers.
- One clip per skill, chosen as above. The box always goes to the same spot relative to its start.
- The fridge door reaches its 110 deg hinge limit in this clip.
- No fall recovery; a fall ends the task.
- The VLM's positions are only reported; skills use privileged poses.
- Kitchen doors and drawers are frozen; collision meshes are removed (primitives only).
- The native viewer (`--viewer native`) and the viser fallback have not been verified end to end; all checked
  runs were headless with `--video`. A native-viewer run on the 8 GB card hit a Warp out-of-memory
  error while a second headless run and an Ollama model were on the GPU.
