# Experiment log

One entry per run ID: date, config diff from baseline, seed, iterations, outcome.
Baseline for M1 = PLUTO's `Pluto-Mimic-Dance17-G1-DR` as registered in
`pluto/mimic/__init__.py`.

---

## M1-smoke-001 -- PLUTO tracking task runs unmodified

- **Date:** 2026-12-05
- **Purpose:** confirm PLUTO's tracking task trains in this env before building on it.
- **Command** (cwd `~/projects25/src`):
  ```bash
  env -u PYTHONPATH PYTHONPATH=/home/sid/projects25/src MUJOCO_GL=egl \
    /home/sid/bheema_rl_env/bin/python -m pluto.mimic.train Pluto-Mimic-Dance17-G1-DR \
    --env.scene.num-envs 256 --agent.max-iterations 10 --agent.logger tensorboard \
    --agent.run-name M1-smoke-001 --log-root /home/sid/projects25/src/boxcarry/logs/smoke
  ```
- **Config diff from baseline:** num_envs 256 (PLUTO trains with 4096, set by
  `pluto/mimic/train.sh:10`; the registered task cfg itself defaults to
  `num_envs=1`, `mjlab/scene/scene.py:28`), max_iterations 30000 -> 10,
  logger wandb -> tensorboard, log root moved into this repo. Env, rewards, DR,
  policy unchanged.
- **Seed:** 42 (mjlab default).
- **Iterations:** 10 of 10 (iterations 0-9 logged).
- **Outcome:** exit 0. Final logged iteration 9: mean reward -0.82, mean episode
  length 10.28 steps. Checkpoints `model_0.pt`, `model_9.pt` and an ONNX export
  written to `logs/smoke/pluto_g1_mimic_dance17/2026-12-05_14-15-33_M1-smoke-001/`.
  Console log: `logs/smoke_M1-smoke-001.log`. This is a plumbing check only; 10
  iterations say nothing about learning.
- **Known issue in the baseline, measured not fixed:** in this task every actuator's
  kp/kd is randomised over ~0.75-1.25 (the waist range), not legs +-5 % / arms
  0.92-1.06 as PLUTO intended. See `check_pluto_dr_scope.py` in walkthrough.md.

## M1-vram-001 -- VRAM benchmark

- **Date:** 2026-12-05 (stamp 2026-12-05_14-12-01)
- **Command / diff / results:** `docs/vram_benchmark.md`. Same task as M1-smoke-001,
  50 iterations per size, seed 42, separate process per size, entry point
  `boxcarry/scripts/_bench_train.py` (= `pluto.mimic.train` + torch peak dump).
- **Outcome:** 256/512/1024/2048 all completed 50/50 iterations, exit 0, no OOM.
  Peak process memory 412 / 504 / 716 / 1118 MiB. Chosen num_envs: 2048.
- **Re-run 2026-12-05_14-23-52** after the review fix to `vram_benchmark.py`
  (fallback peak source, peak > 0 required): same command, same peaks
  412 / 504 / 716 / 1118 MiB, all `peak source = proc`. This is the run the
  table in `docs/vram_benchmark.md` now shows; the 14-12-01 run is superseded.

(An earlier 3-iteration, 256-env trial of the benchmark script, stamp
2026-12-05_14-11-32, was a script test only; its logs are kept, its numbers are not
used.)

---

## M2-data-001 / M2-data-002 -- DiPLO dataset build

- **Date:** 2026-12-06
- **Command:** `$BC -m boxcarry.data.build_dataset` (config `boxcarry/data/diplo.yaml`).
- **M2-data-001 (superseded):** 112 dirs kept / 120 dropped, 88 of them for robot-floor
  penetration. Diagnosis: the floor check counted the hand capsules, which are known to
  be oversized vs the DiPLO hand (see `docs/data_report.md`). Fix: hand geoms excluded
  from the robot-floor check (hand-box penetration is checked separately by wrist_yaw
  origin depth). Disclosed in the generated report.
- **M2-data-002 (current):** 128 kept / 104 dropped (non-hand box penetration 48, robot
  floor 40, joint limit 16, box floor 16). Split: train 112 dirs, eval 16 (subject sub7
  held out; only 2 original clips survive for sub7). Full numbers, per-subject counts and
  contact distribution: `docs/data_report.md`; split: `boxcarry/data/split.yaml`.

## M3 baseline config (Boxcarry-G1-Teacher)

- **Date:** 2026-12-06
- **Config:** `boxcarry/tasks/config/boxcarry.yaml` as of this date is the baseline;
  future runs list their diff against it. Robot: `boxcarry/tasks/config/robot.yaml`
  (arm gain DR widened to cover shift-0/shift-1 slopes +-5 %, left_wrist_roll
  0.60-1.05, decided 2026-12-06).
- **Reward weights (untuned first guesses for the box terms; tracking terms as mjlab):**
  motion_global_root_pos 1.0 (std 0.3), motion_global_root_ori 0.5 (0.4),
  motion_body_pos 1.0 (0.3), motion_body_ori 1.0 (0.4), motion_body_lin_vel 1.0 (1.0),
  motion_body_ang_vel 1.0 (3.14), action_rate_l2 -0.1, joint_limit -10,
  self_collisions -10 (thr 10 N), box_height_progress 2.0 (max_rate 1.0),
  box_target_distance 1.0 (std 0.15), multi_link_contact 0.5 (min_links 2),
  base_stability -0.05, energy -2e-4, success_bonus 20 (hold 1.0 s, tol 0.15 m),
  fall -10.

## M3 check runs (no training)

- **Date:** 2026-12-06
- `check_robot` -> ALL CHECKS PASSED. `check_dr_scope` -> DR SCOPE CHECK PASSED
  (`logs/check_dr_scope.log`; delay unit = physics steps, so 0-4 = 0-20 ms).
  `check_reset` -> `logs/check_reset.log`. `render_reference` -> `logs/videos/`.
- **M3-plumbing (scratch):** 256 envs, 3 iterations, exit 0, log root in the session
  scratchpad (not in this repo); used only to test `check_tb_tags` and params copying.
  No numbers from it are used.

## M3-vram-001 -- VRAM benchmark on Boxcarry-G1-Teacher

- **Date:** 2026-12-06 (stamp 2026-12-06_20-45-06)
- **Command / results:** `docs/vram_benchmark.md` (M3 section). 50 iterations, seed 42.
- **Outcome:** 1024 / 2048 / 4096 all completed, exit 0, no OOM. Peak process memory
  828 / 1324 / 2356 MiB. Default num_envs set to **4096**.
- Aborted earlier attempt 2026-12-06_20-43-17 (killed after a reset-logic change);
  superseded, logs kept.

## M3-smoke-001 -- task smoke test

- **Date:** 2026-12-06
- **Command:** `boxcarry/scripts/train.sh --run-id M3-smoke-001 --max-iters 50`
- **Config diff from baseline:** max_iterations 30000 -> 50. num_envs 4096, seed 42.
- **Iterations:** 50 of 50 (0-49 logged).
- **Outcome:** exit 0. Run dir
  `logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_20-52-26_M3-smoke-001/` with `model_0.pt`,
  `model_49.pt`, params (`env.yaml`, `agent.yaml`, `boxcarry.yaml`, `robot.yaml`,
  `split.yaml`). `check_tb_tags`: 57 scalar tags, all 16 reward terms and the contact
  metrics present, no NaN/Inf, TB CHECK PASSED (`logs/M3-smoke-001_tb_check.log`).
  Console: `logs/M3-smoke-001.log`. ~32k steps/s.
- **Observed (plumbing only, says nothing about learning):** mean reward -2.378 (it 0)
  -> -0.2912 (it 49); mean episode length 12.99 -> 11.41 (it 24) -> 8.45 steps (it 49).
  `Episode_Termination/*` logged values at it 49 (unit as mjlab logs it, not checked): ee_body_pos 266.1, box_dropped 119.3,
  fall_orientation 63.88. Episodes are very short and getting shorter; not diagnosed
  (see open issues in the M3 hand-off).

## M3 fixes B1, B2, success_bonus (critic review) -- 2026-12-06

Config diff from the M3 baseline (this is now the baseline):
- **B1 `fall_orientation`:** was absolute pelvis projected-gravity z > -0.3. Reason: the
  reference pelvis reaches -0.104 (84 deg) on train clips; 80/112 train clips exceed -0.3.
  Now: angle between robot and reference pelvis gravity directions > 1.0 rad, or absolute
  z > 0.2 (backstop). YAML keys `fall_rel_tilt_rad`, `fall_abs_proj_grav_z` replace
  `fall_tilt_proj_grav_z`. `fall` reward reads the same termination, so it is gated too.
- **B2 reset noise:** on starts where the box is touched or off the floor (logged as
  `Metrics/motion/reset_coupled`: 0.8295 / 0.7857 at it 0 / 49 of M3-smoke-002), root pose/velocity noise is applied rigidly to
  robot + box, joint noise off. Reason: arms spawned inside the box.
- **success_bonus:** fires at most once per episode (was: once per new 1 s hold streak).
  Weight unchanged.

Verification (logs in `logs/fix_b1b2/`, critic scripts in the session scratchpad
`critic2/`):
- Teleport rollout (`rollout.py --mode teleport --nodr --nonoise --nooffset --n 512`):
  fall_orientation as cause 0/512 (critic, before: 175/512). Remaining causes:
  box_dropped 290, motion_end 100, survived 122 (not addressed here).
- First-step robot-box force on lifted starts (`rsi.py`, 1024 envs), median/p90/max:
  before 52/620/22912 N; after 30/75/528 N; noise-free reference 31/81/503 N.
- `check_reset` re-run (`logs/check_reset.log`, numbers in walkthrough).

## M3-smoke-002 -- smoke test after fixes

- **Date:** 2026-12-06. **Command:** `boxcarry/scripts/train.sh --run-id M3-smoke-002 --max-iters 50`
- **Config:** baseline after B1/B2/success fixes; num_envs 4096, seed 42, 50 iterations.
- **Outcome:** exit 0, 50/50 iterations, `check_tb_tags`: TB CHECK PASSED, 16 reward
  terms, no NaN (`logs/M3-smoke-002_tb_check.log`). Run dir
  `logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_21-13-04_M3-smoke-002/`.
- **Observed (it 0 / 24 / 49):** mean episode length 14.52 / 11.94 / 10.12 steps; mean
  reward -2.509 / -0.5945 / -0.1586; Episode_Termination fall_orientation 3.583 / 3.792 /
  0.9167 (M3-smoke-001 it 49: 63.88); ee_body_pos 120.7 / 244 / 292.2; box_dropped
  80.67 / 98.67 / 110.7. Episodes are still very short, dominated by ee_body_pos and
  box_dropped; not diagnosed here.
- M3-smoke-001 is superseded (pre-fix config); its logs are kept.

## M3 B3: pre-grasp starts + grip reward -- 2026-12-06

Decided by Sid 2026-12-06 (B3). Reward-structure change: **new term `grip`** (weight 1.0,
force_scale_n 20); reason: with pre-grasp starts nothing paid for holding the box.
Other diffs from the previous baseline (this is now the baseline):
- Start frames only in each clip's pre-grasp window (before the reference's first
  robot-box contact, box at rest). 6 of 14 train originals (48/112 dirs) have no window
  and are not sampled (`drop_clips_without_pregrasp: true`); training uses 8 originals /
  64 dirs. Eval clips both have a window.
- Reset pose noise and joint noise off (velocity noise kept): with them, 13.57 % of
  pre-grasp resets started with arms in the box.
- `box_dropped` requires the box to have been lifted earlier in the episode (latched).
- Delay unchanged at 0-4 physics-step lags = 0-20 ms: Sid's decision, knowing hardware
  lag is 60-80 ms.

Verification:
- `check_reset` (2048 envs): reset_coupled 0/2048; summed robot-box force after step 1
  median 0, p90 0, p99 0, max 203 N, > 1 N on 0.15 % of resets.
- Teleport rollout, no DR / noise / offset, 512 envs, 450 steps
  (`logs/fix_b1b2/teleport_pregrasp_fixedclock.log`): motion_end 127, box_lost 301,
  box_dropped 84, survived 0. The critic's `rollout.py` calls `env.reset(env_ids)` for
  done envs, and mjlab's `reset()` runs `command_manager.compute`, which advances every
  env's reference clock by one frame per call; the run above restores the clocks
  (`scratchpad/b3/rollout_fixed.py`). The unpatched script gave motion_end 119 (at step
  ~120, impossible for 215-422-frame clips), box_lost 393, box_dropped 0
  (`teleport_pregrasp.log`). Earlier rollout numbers from that script (B1 entry) carry the
  same distortion. Training is not affected (auto-reset uses `_reset_idx`).

## M3-smoke-003 -- 300 iterations after B3

- **Date:** 2026-12-06. **Command:** `boxcarry/scripts/train.sh --run-id M3-smoke-003 --max-iters 300`
- **Config:** baseline after B3; num_envs 4096, seed 42.
- **Outcome:** exit 0, 300/300, `check_tb_tags` PASSED (17 reward terms, no NaN),
  `logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_22-39-06_M3-smoke-003/`, table in
  `logs/M3-smoke-003_summary.log`.
- **At it 0 / 100 / 200 / 299:** mean episode length 15.43 / 21.5 / 34.66 / 49.66 steps;
  mean reward -2.429 / 0.546 / 1.569 / 2.608; box_lifted 0 / 0 / 0 / 0; success 0 at all
  four; nonhand_links_in_contact 0.01765 / 0.0297 / 0.0549 / 0.06101; grip reward 0 at
  all four; reset_coupled 0. Episode_Termination: ee_body_pos 165.8 / 183.7 / 111.9 /
  72.96; anchor_pos 6.167 / 3.625 / 3.625 / 4.833; fall_orientation 4.75 / 0.5417 /
  0.04167 / 0.08333; box_lost 0 / 0.04167 / 0.125 / 4.792; box_dropped 0 at all four;
  fall_height <= 0.5417; time_out 4.5 / 0 / 0 / 0.
- **PLUTO baseline** (`Pluto-Mimic-Dance17`, run 2026-09-29_10-22-11, 4096 envs) at the
  same iterations: episode length 10.5 / 7.5 / 33.93 / 60.42; ee_body_pos 327.8 / 520.1 /
  116.7 / 64.92. Same pattern: ee_body_pos dominates early, then falls.
- **Reading:** no lift in 300 iterations; the reference lifts at frame 28-106 (median 45)
  of the simulated segment and episodes now last ~50 steps, so the policy has only just
  reached the lift phase. box_lost starting to rise at it 299 is consistent with that.
  Says nothing yet about whether grip works.

## M3-train-001 -- first long run (no-go)

- **Date:** 2026-12-06 23:01 start. **Command:** `boxcarry/scripts/train.sh --run-id M3-train-001 --wandb --video`
  (max_iterations 250000 in `params/agent.yaml`; stopped by hand). W&B project `boxcarry`.
- **Config:** baseline after B3; num_envs 4096, seed 42.
- **Run dir:** `logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_23-01-55_M3-train-001/`; last TB
  iteration 17946, last checkpoint `model_17500.pt`. (`2026-12-06_23-00-26_M3-train-001/`
  held only `model_0.pt` from an aborted first launch; deleted 2026-12-07 at Sid's request.)
- **TB at it 1000 / 7500 / 17500 / 17946:** mean episode length 97.07 / 114.28 / 122.38 /
  116.46; mean reward 5.836 / 9.780 / 11.14 / 10.55; box_lifted 0.0003 / 0.0014 / 0.0017 /
  0.0016; success 0 at all; grip reward 0 / 0 / 0 / 1.3e-6 (it 17946); multi_link_contact 0
  at all; box_height_progress -0.0401 / -0.0562 / -0.0533 / -0.0549. Episode_Termination
  ee_body_pos 12.17 / 0.5417 / 0 / 0.125; box_lost 20.54 / 24.33 / 21.58 / 22.08;
  motion_end 9.542 / 8.042 / 9.667 / 8.625; box_dropped 0.5833 / 3.125 / 4.292 / 4.125.
- **Outcome:** tracking learned, the box was never lifted. No-go for the box task as configured.
- **Rollout of model_17500** (2026-12-07, training cfg incl. DR, 2048 envs x 400 steps,
  `boxcarry/scripts/rollout_box_lost.py <ckpt> 2048 400`, output `logs/M3-train-001_box_lost_rollout.log`). Terminations: box_lost 4189,
  motion_end 1088, box_dropped 930, ee_body_pos 20, fall_orientation 1. At the step box_lost
  fires (n = 4189): episode step p10/median/p90 55/78/126; reference box centre above rest
  0.525/0.563/0.589 m; box centre above rest 0.046/0.072/0.094 m; box-reference xy error
  0.054/0.136/0.193 m; box tilt 0.579/1.026/1.644 rad; lowest box corner height
  -0.001/-0.000/0.000 m. Fraction with lowest corner > 0.02 m: 0.0019; with tilt > 0.3 rad:
  0.9747. **Reading:** the box is tipped onto an edge/corner, not lifted; the box_lost
  distance is the vertical gap to the lifting reference. A cube tipped onto a corner raises its
  centre by 0.1221 m (> lifted_m 0.10), so `box_lifted` and the `box_dropped` latch can be
  satisfied without the box leaving the floor; the 0.15 % box_lifted in TB is consistent with
  tipping (not verified per step).

## Option B pre-registration (M3-train-002) -- 2026-12-07

> Option B (decided by Sid 2026-12-07 after M3-train-001 no-go: 0 lifts in 17.5k iters).
> Budget: 5000 iterations. GO criterion: at iteration 5000, box_lifted ≥ 5% of steps OR
> success > 0. Otherwise switch to the fallback scope (push recovery) per CLAUDE.md §8. No
> further reward changes before that decision.

### Pre-result amendment to the GO rule (decided by Sid 2026-12-07, before any M3-train-002 result)

The original text above stays as written. It is replaced for the decision by:

> GO iff the mean of Episode_Metrics/box_off_floor over the last 100 iterations of the
> 5000-iteration budget is ≥ 0.05, OR Episode_Metrics/success > 0 at any logged iteration with
> box_off_floor > 0 in that iteration. box_lifted is reported but not used for the decision
> (corner-tipping raises the centre 0.122 m > lifted_m). Note: box_off_floor (>0.10 m lowest
> corner) under-counts early genuine lifts; the criterion is conservative.

- **Reason:** the M3-train-001 rollout above (tipping satisfies box_lifted). No M3-train-002
  result existed when this was decided: the first M3-train-002 launch was stopped at ~it 17716
  for the squeeze bug (G1 below), its run dir deleted, nothing from it was read for the decision.
- **Iterations:** warm start from `model_17500.pt`, so the budget is TB steps 17500 .. 22499;
  "last 100 iterations" = TB steps **22400 .. 22499** (mean of the 100 logged values);
  "any logged iteration" = any TB step 17500 .. 22499.
- **What the metrics are (corrects "% of steps" in the original):** `Episode_Metrics/<m>` with
  reduce "mean" (box_lifted, box_off_floor) is, per TB step, the mean over the env steps of that
  iteration on which episodes ended, of the mean over those ended episodes of the per-episode
  fraction of steps with the condition true (mjlab MetricsManager.reset, then rsl_rl averages the
  per-step entries). It is not a pooled fraction of all steps: short and long episodes count
  equally. `Episode_Metrics/success` (reduce "last") is the same average of the latched
  per-episode success flag, i.e. ~ the fraction of ended episodes that succeeded.

- **How it is read (fixed before launch; superseded by the amendment above):** M3-train-002 warm-starts from M3-train-001
  `model_17500.pt` and rsl_rl continues the iteration counter, so iterations run 17500 ..
  22499; "iteration 5000" = TB step **22499** (last checkpoint `model_22499.pt`).
  box_lifted = `Episode_Metrics/box_lifted` at step 22499; success = `Episode_Metrics/success`
  at step 22499.
- **Reporting addition (actor, flag for Sid; does not change the criterion):**
  `Episode_Metrics/box_off_floor` (lowest box corner > 0.10 m) is reported next to box_lifted.
  If box_lifted ≥ 5 % but box_off_floor is near 0, the "lift" is tipping onto a corner (see the
  rollout above) and the report must say so.
- **Reward-structure change (CLAUDE.md §6), reason = M3-train-001 diagnosis (grip,
  multi_link_contact, success all gated on a lift that never happens; tracking satisfiable with
  hovering hands):**
  1. new `squeeze` (weight 1.0, force_scale_n 20, xy_std_m 0.10, tilt_std_rad 0.5): reference
     grasp phase × tanh(F_L/20) × tanh(F_R/20) × exp(-(e_xy/0.10)²) × exp(-(tilt/0.5)²); not
     gated on the box being lifted.
  2. box-mass curriculum: train subset samples box mass at every reset (was: once at startup)
     from levels [0.4, 0.6] / [0.75, 1.5] / [1.0, 3.0] / [1.5, 4.5] kg; advance when the EMA of
     "box off the floor in the episode" ≥ 0.25 after ≥ 200 iterations at the level, or by
     fallback at iteration 1000 / 2000 / 3000 of this run. Final level = old range.
  3. new `box_height` (weight 3.0, std 0.15): reference box lifted × exp(-|z_low - z_low,ref| /
     0.15), z_low = lowest box corner height. `box_height_progress` weight 2.0 -> 0 (its raw
     value is logged as `Episode_Metrics/box_height_progress`).
  4. termination `box_lost_m` 0.5 -> 0.75. Data (reference only, box left at its start pose,
     `boxcarry/scripts/box_lost_reference_windows.py`, `logs/box_lost_reference_windows.log`):
     frames from the reference box passing +0.10 m to box_lost firing, min / median / max over
     the 48 sampled train dirs where it fires: 11 / 16.5 / 20 at 0.5 m, 30 / 39 / 64 at 0.75 m
     (0.6 m: 16 / 25 / 30; 1.0 m: 55 / 70.5 / 92). box_lost never fires for a box left on the
     floor in 24/112 train dirs at 0.5 m and 32/112 at 0.75 m (start = frame 0 for the 48 dirs
     without a pre-grasp window, which are never sampled); among the 64 sampled dirs, 16/64 at
     both thresholds (the small-lift clips 033/034 and their augmentations, max lift 0.23-0.33 m).
     Those episodes then end by motion_end, not box_lost. The M3-train-001 rollout above agrees
     that box_lost fires on the vertical gap (reference box 0.563 m up, xy error 0.136 m, median).
  New metrics: `box_off_floor`, `squeeze_gate`, `box_height_progress`; curriculum tags
  `Curriculum/box_mass/*`. Nothing else changed (obs, actions, PPO, other weights, DR).

## M3-smoke-004 -- 100-iteration warm-start smoke of the Option B config

- **Date:** 2026-12-07. **Command:** `boxcarry/scripts/train.sh --run-id M3-smoke-004 --max-iters 100
  --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_23-01-55_M3-train-001/model_17500.pt`
- **Config:** Option B config above; num_envs 4096, seed 42; tensorboard, no video.
- **Outcome:** exit 0. Run dir `logs/rsl_rl/boxcarry_g1_teacher/2026-12-07_15-46-46_M3-smoke-004/`
  (deleted 2026-12-07 at Sid's request; the numbers below survive in `logs/M3-smoke-004*.log`); console `logs/M3-smoke-004.log` (loads
  `.../M3-train-001/model_17500.pt`, iterations 17500/17600 .. 17599). `check_tb_tags`:
  19 reward terms, no NaN/Inf, TB CHECK PASSED (`logs/M3-smoke-004_tb_check.log`).
  Obs/action shapes (`logs/M3-smoke-004_obs_dims.log`): checkpoint actor input 202, critic
  input 340, action 29 = env actor 202, critic 340, action 29.
- **At it 17500 / 17549 / 17599** (`logs/M3-smoke-004_summary.log`): squeeze reward 0.00325 /
  0.0122 / 0.0196; squeeze_gate 0.4434 / 0.8136 / 0.8239; box_height reward 0.0002 / 0.0564 /
  0.0543; box_height_progress metric -0.008 / -0.175 / -0.1745; box_lifted 0.0012 / 0.0019 /
  0.0015; box_off_floor 0 / 0 / 0; success 0; grip 0; Curriculum/box_mass level 0 at all
  three, mass_mean_kg 0.4927 / 0.4932 / 0.4944 (min 0.4, max 0.5999-0.6), off_floor_ema 0 /
  0.0012 / 0.0004; mean episode length 16.61 / 141.68 / 149.84 (it 17500 is the random
  initial episode lengths); mean reward 1.584 / 12.04 / 13.29. Episode_Termination: box_lost
  0 / 13.88 / 15.38; motion_end 0 / 8.792 / 6.792; ee_body_pos 0.0417 / 4.625 / 2.5 (M3-train-001
  ended at 0.125); box_dropped 0.0417 / 2.917 / 1.583. Policy mean_std 0.2761 -> 0.2972. Learning
  rate restarts at 1e-5 (adaptive schedule, not restored from the checkpoint), 5.06e-5 by it 17598.
- **Throughput:** 23178 steps/s at it 17599 vs 29944 at the end of M3-train-001 (collection
  3.48 s vs 2.52 s per iteration). Attributed to `set_const` after the per-reset mass event
  (not profiled separately).
- **Superseded:** this config has the squeeze farm (G1 below); the squeeze numbers here were
  measured with the buggy ‖F‖ version.
- **Reading (plumbing only):** all new terms log and are nonzero where expected; box_off_floor
  is 0 while box_lifted is 0.0015, consistent with the tipping reading. 100 iterations say
  nothing about whether lifting will be learned.

## M3-train-002 (first launch, ABORTED) -- squeeze farm

- **Date:** 2026-12-07. **Command** (cwd repo root):
  `nohup setsid boxcarry/scripts/train.sh --run-id M3-train-002 --max-iters 5000 --wandb --video
  --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_23-01-55_M3-train-001/model_17500.pt
  > logs/M3-train-002.log 2>&1 &`
- **Config:** Option B (diff above), num_envs 4096, seed 42, warm start from M3-train-001
  `model_17500.pt`. Iterations 17500 .. 22499; GO/NO-GO read at TB step 22499.
- **Launched:** 2026-12-07 15:55, python PID 100703 (session leader, parent init).
  Run dir `logs/rsl_rl/boxcarry_g1_teacher/2026-12-07_15-55-01_M3-train-002/`; console
  `logs/M3-train-002.log`; W&B run `2026-12-07_15-55-01_M3-train-002` (id `6wcxhnrs`, project
  `boxcarry`). Loaded `.../M3-train-001/model_17500.pt`; console shows iterations
  17500/22500 .. ; ~4.14 s/iteration at start, ETA printed 06:03:51.
- **Outcome:** stopped by the coordinator at ~iteration 17716 after the critic found the
  squeeze farm (G1 below). Run dir, and the local W&B dir for `6wcxhnrs`, deleted at Sid's
  request; console kept as `logs/M3-train-002_aborted_squeeze_bug.log`. No result; nothing from
  it is used. The ID M3-train-002 is reused for the corrected run, which Sid launches.

## G1 fix: squeeze / grip use opposing horizontal compression -- 2026-12-07

- **Bug (critic):** `side_force` summed ‖net contact force‖ per link, so forearms pressing
  *down* on top of an upright box paid full `squeeze` (gate open ~82 % of steps in M3-smoke-004)
  — an anti-lift action. `grip` had the same flaw, and its `box_lifted` gate is satisfied by
  corner tipping.
- **Fix (reward-structure change, run M3-train-002):** per side, the vector sum of the arm
  links' contact forces on the box (sensor netforce is robot link -> box: cos(f, link->box)
  median 0.863, > 0 on 0.999 of 32464 contacts > 5 N, `logs/check_contact_force_sign.log`).
  World z is dropped; u = unit(f_L,h − f_R,h); c_L = max(f_L,h·u, 0), c_R = max(−f_R,h·u, 0).
  squeeze and grip use tanh(c_L/20)·tanh(c_R/20) in place of tanh(‖F_L‖/20)·tanh(‖F_R‖/20).
  grip is now gated on `box_off_floor` (lowest corner > 0.10 m) instead of `box_lifted`.
  Weights, scales and squeeze's other factors unchanged.
- **Check:** `$BC -m boxcarry.scripts.check_squeeze --env` -> SQUEEZE CHECK PASSED
  (`logs/check_squeeze.log`): downward 60 N per side -> 0; downward + same-direction friction ->
  0; opposing 40 N -> 0.929349 (= tanh(2)²); opposing 20/30 N -> 0.689356; opposing diagonal
  30 N -> 0.819293; one-sided 40 N -> 0; same direction 40 N -> 0; in a 16-env task the
  reward functions equal tanh·tanh × (squeeze factors and gate) / × box_off_floor.
- **Not changed (flag):** `multi_link_contact` and `success_bonus` are still gated on
  `box_lifted` (centre height), so tipping can open those gates; success also needs |box − ref|
  < 0.15 m for 1 s, which tipping can only meet on the small-lift clips (033/034, reference lift
  0.23-0.33 m). The amended GO rule requires box_off_floor > 0 alongside success.
- **Also (2026-12-07):** `check_mass_curriculum.py` now asserts untouched envs keep their
  mass exactly (passed, `logs/check_mass_curriculum.log`); `train.sh --video-every-iters N`
  (default 5000).

## Pre-result bug fix #2: squeeze / grip axis from pelvis geometry -- 2026-12-07

- **Bug (critic):** the G1 `bilateral_compression` took u = unit(f_L,h − f_R,h) from the forces,
  so c_L + c_R = |f_L,h − f_R,h| and non-opposing pairs paid: perpendicular 30/30 N 0.618,
  (30,0)/(−5,30) 0.670, 40 N pairs 120° apart 0.882, front + side 0.618 (critic's numbers),
  each with ~40 N net force. M3-smoke-005 below ran with that version.
- **Fix (reward-structure change, run M3-train-002, before any result):** u = normalized
  horizontal projection of pelvis −y (`pelvis_lateral_axis`); c_L = max(f_L,h·u, 0),
  c_R = max(−f_R,h·u, 0). Applies to squeeze and grip. Weights, scales, gates unchanged.
- **Check:** `check_squeeze --env` -> SQUEEZE CHECK PASSED (`logs/check_squeeze.log`): opposing
  40 N 0.929349; opposing 20/30 N 0.689356; opposing diagonal 30 N 0.617665; perpendicular
  (30,0)/(0,30), (30,0)/(−5,30), both +x 60° apart (outward), front + side (−30,0)/(0,30), 40 N
  pair 120° apart, pressing down, one-sided, same direction (forward and lateral): 0; env
  wiring ok. Known remaining case: both arms 40 N at ±30° from forward (inward) pays 0.580026
  with 69.3 N net forward force — not addressed, flagged.
- **Real-contact sign** (`check_squeeze_axis_real.py`): on 4772 env-steps with both arms > 5 N
  horizontal under reference joint targets, f_L·u median 33.81 N (> 0 on 0.970), −f_R·u median
  34.79 N (> 0 on 0.979).
- No new smoke (env check passed; per coordinator). `train.sh`: `--video-every-iters` must be
  a positive integer; warns and is ignored without `--video`.

## M3-smoke-005 -- 100-iteration warm-start smoke after the G1 fix

- **Date:** 2026-12-07. **Command:** `boxcarry/scripts/train.sh --run-id M3-smoke-005 --max-iters 100
  --video --video-every-iters 50 --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_23-01-55_M3-train-001/model_17500.pt`
- **Config:** Option B + G1 fix (force-derived axis, superseded by fix #2 above; squeeze numbers
  below are from that version); num_envs 4096, seed 42; tensorboard; video every 50 iterations
  (to test the interval; console: "1200 env steps (num_steps_per_env 24)").
- **Outcome:** exit 0, iterations 17500 .. 17599. Run dir
  `logs/rsl_rl/boxcarry_g1_teacher/2026-12-07_16-19-05_M3-smoke-005/` (checkpoints
  `model_17500.pt`, `model_17599.pt` deleted after the check to save disk, per Sid; TB
  events, params, videos kept); console `logs/M3-smoke-005.log`. `check_tb_tags`: 19 reward
  terms, no NaN/Inf, TB CHECK PASSED (`logs/M3-smoke-005_tb_check.log`).
- **Videos:** `videos/train/rl-video-step-0.mp4` and `rl-video-step-1200.mp4`, i.e. iteration
  17500 and 17550: the interval counts from the first env step of the process even on resume.
- **At it 17500 / 17549 / 17599** (`logs/M3-smoke-005_summary.log`): squeeze reward 0.0031 /
  0.0085 / 0.0176; squeeze_gate 0.4434 / 0.8059 / 0.8253; grip 0 / 0 / 0; box_height reward
  0.0002 / 0.058 / 0.0548; box_lifted 0.0015 / 0.0026 / 0.0015; box_off_floor 0 / 0 / 0.0001;
  success 0; box_height_progress metric -0.008 / -0.1734 / -0.1672; curriculum level 0,
  mass_mean_kg 0.4927 / 0.4929 / 0.4947; mean episode length 16.61 / 142.01 / 144.31; mean
  reward 1.582 / 12.00 / 12.67; Episode_Termination box_lost 0 / 14.67 / 15.5, motion_end 0 /
  8.792 / 7.042, ee_body_pos 0.0417 / 4.458 / 2.458, box_dropped 0.0417 / 1.917 / 1.875;
  entropy 3.349 -> 5.413, mean_std 0.2762 -> 0.2959; 23222 steps/s at it 17599.
- **Reading (plumbing only):** squeeze is nonzero with the compression version; 100 iterations
  say nothing about lifting.

## M3-train-002 -- Option B run (Sid launches; not started by the actor)

- **Command** (cwd `~/projects25/src/boxcarry`):
  ```bash
  nohup setsid boxcarry/scripts/train.sh --run-id M3-train-002 --max-iters 5000 --wandb --video \
    --video-every-iters 5000 \
    --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-06_23-01-55_M3-train-001/model_17500.pt \
    > logs/M3-train-002.log 2>&1 < /dev/null &
  ```
- **Config:** Option B + G1 fix + fix #2 (pelvis lateral axis), num_envs 4096, seed 42, warm start.
  Iterations 17500 .. 22499; last checkpoint `model_22499.pt`.
- **GO rule (amended):** mean of `Episode_Metrics/box_off_floor` over TB steps 22400 .. 22499
  ≥ 0.05, OR `Episode_Metrics/success` > 0 at any TB step 17500 .. 22499 whose box_off_floor > 0.
- **Video:** one clip at iteration 17500 only (step_count 0 .. 119999 < 120000); an end-of-run
  clip needs a separate render of `model_22499.pt`.
- **Outcome:** not launched yet.

## M3-train-002 — NO-GO (2026-12-08)

Resumed from M3-train-001 model_17500.pt, iters 17500–22499, Option B (pre-grasp starts, grip/squeeze, mass curriculum).

| Pre-registered check | Result | Threshold |
|---|---|---|
| mean `box_off_floor`, steps 22400–22499 | 7.1e-6 | ≥ 0.05 |
| `success` > 0 at a step with `box_off_floor` > 0 (17500–22499) | none (max success 0.0023, always at off_floor = 0) | any |

By window: off_floor 9e-5 (17.5–18k) → 1e-5 (21–22.5k); squeeze reward 0.023 → 0.043; episode length 162 → 267.
The curriculum advanced only by the fallback (3 fallback, 0 performance advances); off_floor EMA stayed ≈ 0.
Render of model_22499 (`videos/play_22499`): the robot tracks the bend, puts its hands on the box sides and stands back up. The box never leaves the floor.
Reading: the policy learned to touch and squeeze the box without lifting it; squeeze pays without lift.
Decision per §8: switch to the fallback scope (push recovery).

## M3-train-003 — box tracked as a body, critic-only contact forces (2026-12-08)

Decided by Sid 2026-12-08, **past the M3-train-002 NO-GO** (§8 fallback was recommended and declined; logged as a run beyond the go/no-go).
Sid's reasoning: keep it a tracking policy, as in PLUTO dance/shuffle tracking, and treat the box like a tracked body. Penalize a box that stays down while the reference carries it; pay more for lifting it.
Note: body tracking (std 0.3 m) barely penalizes 3 cm hand offsets (exp(-(0.03/0.3)^2) = 0.99), so it does not forbid a grip. The M3-train-002 failure is read as no lifting signal, not as tracking forbidding the lift.

Config diff from M3-train-002:
| Item | Before | After |
|---|---|---|
| box_height | 3.0 * ref lifted (center) * exp(-\|z_low - z_low_ref\|/0.15) | 1.0 * [z_low_ref > 0.10] * clip(z_low / 0.10, 0, 1) |
| box_not_lifted (new) | — | -2.0 * [z_low_ref > 0.10] * clip((z_low_ref - z_low) / z_low_ref, 0, 1) |
| box_target_distance std | 0.15 | 0.3 |
| squeeze weight | 1.0 | 0.3 |
| actor obs box_contact_forces (27) | actor + critic | critic only (`observations.actor_contact_forces: false`) |

Warm start: `M3-train-002/model_22499.pt` passed through `boxcarry/scripts/drop_actor_obs.py`, which removes actor obs [175:202] from the first layer, the normalizer and the Adam moments → `2026-12-08_00-00-00_M3-train-003-init/model_22499.pt`. This is equivalent to holding the contact-force input at its running mean.
The mass curriculum restarts at level 0 in the new process.
Smoke: M3-smoke-006 (512 envs, 3 iters) loaded strictly and logged both new terms.
Run: 7000 iters (22499 → 29498), seed 42, 4096 envs, ~8.3 h at 4.28 s/iter.
Check (same rule as M3-train-002): mean `Episode_Metrics/box_off_floor` over the last 100 iterations ≥ 0.05, or success > 0 at a step with box_off_floor > 0.
Critic review 2026-12-08: no bugs. The slice, Adam state and the strict critic load are verified, and every reference clip ends with the box on the floor, so put-down is not penalized.
Read the check alongside `multi_link_x_lifted` and `grip`. At curriculum level 0 (0.4–0.6 kg) the box can be knocked into the air without a grasp; M3-smoke-006 showed off_floor 0.0115 with no lift.
Also watch `box_pos_error`: `box_height` saturates at 0.10 m, so the box may sit ~10 cm up resting on the thighs.

## M3-train-003 — stopped at ~26.7k (2026-12-08)

Ran 22499 → ~26700 (model_26500 kept). The GPU ran at 11.8 s/iter from 01:58 to 13:16, against 4.3 s/iter before and after; the times match NVRM driver events, so the GPU was most likely downclocked while the laptop was idle or locked. It was launched with `--max-iters 170000`.
Result: tracking improved (error_body_pos 0.045 → 0.035, episode length 255 → 270), but the box was not lifted. box_not_lifted sat at its floor (−0.375 → −0.401), box_off_floor ≈ 0 and box_lifted 0.0017 → 0.0006.
Reading: the penalty was paid as a constant, because almost no rollouts contained a lift and PPO had nothing to learn from. A larger weight alone would not change that.

## M3-train-004 — carry-phase starts + single box term (2026-12-08)

Decided by Sid 2026-12-08: one box-height term with more weight, plus carry-phase starts.
Config diff from M3-train-003:
| Item | Before | After |
|---|---|---|
| box_height | 1.0 | 0 (logged only) |
| box_not_lifted | −2.0 | −3.0 |
| motion.carry_start_prob | — (pre-grasp only) | 0.3: start uniform in the reference carry window (ref box center > rest + 0.10 m), robot + box at the reference state |
Pre-grasp-only metrics: `Episode_Metrics/{box_off_floor_pg, success_pg, multi_link_x_lifted_pg}` are 0 in carry-start episodes; divide by `pregrasp_start` (the fraction of pre-grasp-start episodes) for the rate. The mass curriculum EMA counts pre-grasp-start episodes only.
Reset test (all carry starts, 1024 envs, model_26500): no explosive pop (step-1 box speed median 0.9, max 2.1 m/s). The box slides out of the hands within ~0.5 s: off_floor 0.89 at step 1, 0.13 at step 25, 0.008 at step 50. A zero action is similar but faster. 64/64 training clips have a carry window (median 133 frames, min 58).
Warm start: M3-train-003/model_26500.pt (already 175-input actor). Smoke: M3-smoke-007.
Check (amended for carry starts before the run): mean of box_off_floor_pg / pregrasp_start over the last 100 iterations ≥ 0.05, read with multi_link_x_lifted_pg and grip; or success_pg > 0.
Critic review (M3-train-004), 2026-12-08: one bug, fixed. Play mode inherited carry starts; `carry_start_prob` is now 0 when play=True. The M4 eval must also set it to 0.
Clean checks: window indexing, flag timing relative to the mjlab reset order (verified over 48 steps), and the step-1 box speed. The step-1 speed is mostly reference velocity (median 0.67 m/s) plus velocity noise, with a depenetration push of about 1 g at the median.
The smoke run's pregrasp_start 0.817 is a startup transient. Expect it below 0.7 in steady state, because carry episodes end sooner.
Notes: carry starts get no box offset or yaw randomization. Squeeze and grip pay briefly at carry starts. success_bonus is cheap in carry starts, so read only *_pg.

## M3-train-004 result: GO (2026-12-09)

Ran 26500 → 43499 (17000 iters, ~20.4 h, 4.4 s/iter; no slowdown). Training-time metrics with DR and curriculum on; these are not eval results.
| Last 100 iters (pre-grasp starts only, ÷ pregrasp_start 0.70) | Value | Threshold |
|---|---|---|
| box_off_floor_pg (per-step fraction) | 0.374 | ≥ 0.05 → GO |
| success_pg (episode held lifted 1 s near the reference) | 0.520 | — |
| multi_link_x_lifted_pg (≥ 2 non-hand links on the box while lifted, per step) | 0.339 | — |
Trend by window (26–27k → 41–43k): off_floor_pg 0.052 → 0.257, success_pg 0.040 → 0.363, multi_link_x_lifted_pg 0.0001 → 0.233, box_dropped ends 1.87 → 0.40, box_lost 0.86 → 0.20, body pos error 0.041 → 0.032. Gains flattened after ~36k.
Curriculum: performance advances at 27325 / 27524 / 27724 (minimum dwell), level 3 (1.5–4.5 kg) from 27.7k; off_floor EMA 0.63 at the end.
Videos (play cfg, no DR, pre-grasp starts, 1500 steps): `videos/play_model_43499_Boxcarry-G1-Teacher-Eval/` and `play_model_43499_Boxcarry-G1-Teacher/`. Not selected; these are the first and only renders.
Next: the M4 eval (500 episodes, Wilson CIs, failure taxonomy, box-obs ablation, 2nd seed) before any success claim.

## Log cleanup (2026-12-09)

All run directories and log files except M3-train-004 were deleted from `logs/` at Sid's request: M3-train-001/002/003, M3-train-003-init, smoke runs, check logs and reference videos. Paths to them earlier in this file no longer exist; the numbers recorded here are what remains.
M3-train-004's starting checkpoint (M3-train-003/model_26500.pt) is kept as `M3-train-004/init/model_26500.pt`.

## 2026-12-14 — First real eval (evals/, model_43499, 500 episodes, nominal, single seed)

- Held-out subject sub7: 0/500 = 0.000 [0.000, 0.008]. Failures: lift 251, hold 249. Every one of 16 clips at 0%.
- Training clips: 311/500 = 0.622 [0.579, 0.663]. Failures: all lift (189).
- Conclusion: the policy works on training subjects and does not generalise to the held-out subject.
  The training-time "GO" metrics (pre-grasp lift 0.37, success 0.52) were training-clip numbers.
Results: evals/results/boxcarry/.
