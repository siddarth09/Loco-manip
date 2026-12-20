# evals — per-skill evaluation harness (boxcarry, fridge)

Runs a trained skill policy in its held-out **play/eval** env, **one episode per env** from a
fixed seed, labels every failed episode with exactly one phase, and writes raw per-episode CSV +
a summary JSON with Wilson 95% CIs. Conditions add object-pose perception corruption (noise,
delay, freeze, zero) or held-out physics. Nothing under `skills/`, mjlab or PLUTO is
modified; the harness imports the skills and edits only the env cfg object before env creation.

All results are in simulation. Skills and the planner use privileged simulation state
(object poses, articulation states) not available on hardware without perception. Student
policies were distilled in simulation only. No hardware validation performed.

## Running

From a skill folder with pixi (recommended):

```bash
cd system1/skills/fridge                       # or system1/skills/boxcarry
pixi run eval --ckpt <model_N.pt>      # held-out clips, 500 episodes
pixi run sweep <model_N.pt>            # all conditions + report
```

Or directly from the s2 root with any Python that has the stack installed:

```bash
BC=<path to box-carry model_N.pt>
FR=<path to fridge model_N.pt>

evals/run.sh boxcarry --ckpt $BC --condition nominal          # 500 envs by default
evals/run.sh fridge   --ckpt $FR --condition noise:0.02
evals/sweep.sh boxcarry $BC                                    # all conditions + report
evals/sweep.sh fridge   $FR --start-dist train                 # extra args go to every run
python evals/report.py fridge                                  # rebuild report.md + pngs
```

`run.sh` sets `PYTHONPATH` exactly as the skill's `play.sh` (sources its `env.sh`) and uses
`python` unless `PYTHON` is set. Options of `evals/run.py`:

| option | meaning |
|---|---|
| `--condition` | see below; parts combine with `+` (e.g. `noise:0.02+delay:60`, `seal:1.4,1.6+damping:2.5,3.5`) |
| `--num-envs` | episodes (default 500) |
| `--seed` | eval seed (default 20261213) |
| `--task` | default `Boxcarry-G1-Teacher-Eval` / `Fridge-G1-Teacher-Eval` |
| `--start-dist train` | the skill's training *pre-contact* start noise (see "Start distribution") |
| `--actuator-delay play` | boxcarry only: keep the play cfg's random 0-4 physics-step actuator delay |
| `--check-obs N` | write `obs_check.csv`: per obs term, max abs(obs - clean recomputed value), first N steps |
| `--tag`, `--force` | result dir name (default `<ckpt id>__<condition>[__start-train][__actdelay-play]`), overwrite |

Output: `evals/results/<skill>/<tag>/{episodes.csv, summary.json[, obs_check.csv]}`, and
`evals/results/<skill>/report.md`, `report_noise.png`, `report_delay.png` (committed).
Only numbers from these files go into write-ups.

## Protocol

- Env = the task's play cfg (`load_env_cfg(task, play=True)`), policy loaded actor-only as in
  `play.py`. Seed set on the env cfg and again right before the explicit `reset()` that starts the
  counted episodes.
- One episode per env: a recorder metrics term (`core/recorder.py`) runs inside `env.step()`
  after terminations and rewards and before the auto-reset, so it reads the terminal state and
  which termination terms fired. It records the first episode of each env; later episodes
  (auto-reset) are ignored. The loop stops when every env has a record; a step cap of
  (longest clip + free phase + 10) force-records any env still running (`term = step_cap`, counted
  in `checks.episodes_hit_step_cap`; none so far).
- `summary.json.checks`: one record per env, every episode started pre-contact, exactly one phase
  label per failure, step-cap hits.
- **Pre-contact starts.** Verified per episode at reset (`start_precontact` column):
  - boxcarry: no carry start, no robot-box contact force > 1 N on any sensed link, reference
    robot-box clearance > the pre-grasp margin. Play cfg starts at the clip's earliest pre-grasp
    frame with the box offset randomisation still on (x, y, yaw, "away" shift).
  - fridge: not a mid-task start, no active-hand/bar or robot/door contact, door at 0.
- **Nominal physics.**
  - fridge: the eval cfg already has no events, no obs noise, actuator delay 0, no placement
    offset, no velocity noise (asserted).
  - boxcarry: the play cfg is *not* DR-free. It keeps the mjlab tracking startup events
    `base_com`, `encoder_bias`, `foot_friction` and the random 0-4 physics-step (0-20 ms) actuator
    delay. The harness removes those events and sets the actuator delay to 0 (same as the fridge
    eval). `--actuator-delay play` keeps the random delay. Box mass = 3.0 kg nominal (inside the
    1.3-5.3 kg training range, `box.mass_range_kg`), box friction = asset default.
- Clip choice is uniform over the eval clips per episode. Per-clip success is in
  `summary.json.per_clip`.

### Start distribution (read before trusting a CI)

- fridge nominal: every episode starts at frame 0 of one of 11 eval clips with no placement
  offset and no velocity noise. Episodes on the same clip are near-identical, so 500 episodes are
  effectively 11 initial conditions repeated. The Wilson CI assumes independent trials and is too
  narrow for this case. `--start-dist train` adds the training pre-contact start noise
  (fridge placement ±5 cm / ±6° since run 3, root velocity noise) and still starts before contact.
- boxcarry nominal: 16 eval dirs (2 held-out sub7 clips × 8 D4 variants) plus the box offset
  randomisation, so episodes differ, but they come from 2 underlying human demonstrations.
  `--start-dist train` adds root velocity noise and a random pre-grasp start frame.
- Corruption conditions (noise / delay / freeze / zero) start from the **same initial states as
  nominal** (same seed, noise has its own RNG), so they are paired comparisons. Physics conditions
  add events that use the global RNG, so their initial states differ.
- Not bitwise reproducible: two identical runs give the same initial states, but trajectories can
  differ slightly (MuJoCo Warp GPU solve). Observed: fridge `--start-dist train` gave 76/500 and
  then 75/500 on a rerun.

## Success and failure labels

### Box carry (`adapters/boxcarry.py`)

- `success_hold` = the skill's `success_bonus` latch (box lifted and within 0.15 m of the
  reference box for 1 s). This is the training `success` metric.
- `success_carry` = `success_hold` **and** the episode ended at the clip end (`motion_end`)
  with no failure termination (fall_height, fall_orientation, box_dropped, box_lost, anchor_pos,
  anchor_ori, ee_body_pos). This was the primary `success` before 2026-12-19.
- `placed` = at the `motion_end` step, with no failure termination, the box's lowest corner is
  below 0.05 m and its horizontal distance to the reference box end position is at most 0.15 m.
- `success` (primary, since 2026-12-19) = `success_carry` **and** `placed`. Summaries written
  before 2026-12-19 have no `success_definition` key; their `success` is `success_carry`
  (carry-only, put-down not checked).
- Phases, by the furthest milestone reached:
  - `approach`: no robot-box contact force > 1 N (box contact sensor: all collision links except feet).
  - `lift`: contact, but the box's **lowest corner** never above 0.10 m (`box_off_floor`).
  - `hold`: off the floor, but the hold latch never fired (includes boxes carried but kept more than
    0.15 m from the reference; see `min_box_pos_err_lifted_m`).
  - `carry_place`: hold latched, then a failure termination or no clean clip end.
- Also recorded: arms-only successes (successes with 0 non-hand links in contact while lifted;
  spec category (e)), max lowest-corner / centre height, non-hand links while lifted, times to
  touch / off-floor / success, final box error, box mass.

### Fridge (`adapters/fridge.py`)

- `success` = the skill's `success_components()["success"]` on the last step: clip + free-phase
  end reached, door ≥ 60°, upright (pelvis z > 0.55 m, tilt < 30°), active hand out of the handle gap.
- Phases (from the command's own episode tracker `touched / hooked / door_max`):
  `after_open` (door_max ≥ 60°), else `pull` (hooked), else `hook` (touched the bar), else `approach`.
- `after_open_cause`, from the termination terms that fired on the last step: `fall`
  (fall_height or fall_orientation; falls take priority), `tracking` (anchor_pos, anchor_ori or
  ee_body_pos, all clip-gated), `end_condition` (motion_end with a success component failing, broken
  down in `after_open_end_condition_failed`). `after_open_tracking_upright_at_cutoff` = the
  fraction of tracking cut-offs where the skill's `upright()` was still true at the cut-off
  (`end_pelvis_z_m`, `end_upright_now` columns).
- `skill_category` = the skill's own `metrics.m_failure` category (a–g + fell_after_open) for
  cross-reference with training logs.

`term` = the highest-priority fired termination term; `terms_fired` lists them all.

## Perception corruption (`core/corruption.py`)

Applied only to the **actor** terms a real robot would get from perception:
boxcarry `box_pose_b`; fridge `handle_pose_b`, `door_angle`. Reference terms
(`motion_box_pose_b`, `motion_handle_pose_b`, `motion_door_angle`), proprioception and the whole
critic group are untouched. `--check-obs` verifies this: only the wrapped actor terms differ from
their clean values.

The term func in the env cfg is replaced by a class term that computes the clean value, then
noise, then a ring buffer for delay. Order: clean → noise → delay.

| condition | meaning |
|---|---|
| `noise:<s>` | i.i.d. per step and env. Position + N(0, s² I₃) [m]. Rotation: R ← exp([w]×) R, w ~ N(0, σ_rot² I₃), **σ_rot = 1° per cm of s** (s = 0.01/0.02/0.05/0.10 m → 1/2/5/10° per axis; RMS total angle = √3 σ_rot). The 6D obs is rotated as a matrix, not perturbed per component. Fridge door angle: + N(0, (s / r)²) rad with r = handle distance from the hinge (0.47 m), i.e. the same position error at the handle expressed as hinge angle (0.01 m → 0.0213 rad = 1.22°). |
| `delay:<ms>` | fixed delay of ms / step_dt control steps (step_dt = 20 ms: 20/60/100/200 ms = 1/3/5/10 steps). Per-env ring buffer refilled with the first value after each reset. |
| `freeze` | the value seen at the episode's first step, held for the whole episode. |
| `zero` | the term is all zeros (the 6D rotation is zeros too, not identity). |

## Held-out physics

Added as env-cfg events (the skills' own DR functions), outside the training ranges:

| skill | training range | sweep conditions |
|---|---|---|
| boxcarry box mass (`mass:lo,hi`, log-uniform via `pseudo_inertia`, startup) | 1.3-5.3 kg (`box.mass_range_kg: [1.3, 5.3]`) | `mass:0.75,1.25`, `mass:5.5,6.5` |
| fridge seal breakaway torque (`seal:lo,hi`, × TAU_MAX, `seal_tau`, reset) | 0.6-1.35 (`dr.seal_tau_scale: [0.6, 1.35]`) | `seal:1.4,1.6` |
| fridge hinge damping (`damping:lo,hi`, × MJCF damping, `dr.joint_damping`, reset) | 0.5-2.4 (`dr.hinge_damping_scale: [0.5, 2.4]`) | `damping:2.5,3.5`, combined with seal |

Sampled values are in the CSV (`box_mass_kg`, `seal_tau_scale`, `hinge_damping_scale`).

## Honesty notes

- One training seed per evaluated teacher (fridge M2-train-003; box carry M3-train-004,
  M3-train-005b, M3-train-006 and M3-train-007b). The s2 protocol asks for ≥ 2; pooled / per-seed results are not possible yet.
- Simulation only, privileged object state (exact box / handle pose, exact hinge angle). The
  corruption conditions approximate perception error; they are not a perception model.
- The fridge handle is a widened sim handle (skill spec); results don't transfer to real handles.
- The robot model is hardware-identified for the legs only; arms use identified gain scales;
  waist and hands are nominal.
- See "Start distribution" for why the fridge nominal CI overstates the precision.

## Files

| file | role |
|---|---|
| `run.sh`, `run.py` | CLI, one condition |
| `sweep.sh` | nominal + noise + delay + freeze + zero + held-out physics, then report |
| `report.py` | markdown table + success-vs-noise / delay plots from summaries (no sim imports) |
| `core/runner.py` | cfg build, policy load, episode loop, CSV/JSON |
| `core/recorder.py` | first-episode recorder (metrics term), adapter hook interface |
| `core/corruption.py` | noise / delay / freeze / zero obs wrapper |
| `core/conditions.py` | condition-string parser |
| `core/obs_check.py` | obs-vs-clean diff used by `--check-obs` |
| `core/stats.py` | Wilson interval |
| `adapters/boxcarry.py`, `adapters/fridge.py` | per-skill cfg changes, recorder latches, labels, summary |

## fridge_student (depth student, skills/fridge S1)

`evals/run.sh fridge_student --ckpt <student model_N.pt> [--start-dist train] [--condition C]`.
Same protocol and outputs as `fridge`; task `Fridge-G1-Student-Eval`; policy loaded by the adapter's
`load_policy` (train_student.py checkpoint). `freeze` / `zero` act on the depth input (depth
ablation); `noise:` / `delay:` are rejected (no object-pose obs). The nominal eval has no fridge
placement offset, so use `--start-dist train` to test whether the student uses depth.
`evals/sweep.sh fridge_student <ckpt> --start-dist train` runs nominal, freeze, zero and the physics ranges.
