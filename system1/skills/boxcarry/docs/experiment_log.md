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

## M3-train-005 — robustness level: playback rate, wider resets, box-pose noise, wider physics (built 2026-12-15, not launched)

Why: model_43499 gets 311/500 on training clips and 0/500 on held-out sub7. sub7 starts the lift later
(1.66 s vs 0.85 s median), lifts higher (0.89 m vs 0.79 m) and walks further; its box placement is inside
the training range. Sid chose the fridge run-3 physics-robustness recipe plus per-episode playback-speed
randomisation, all brought in by a success-gated robustness level L.

Config diff vs M3-train-004 (rewards, obs dims, action space, terminations and success definition unchanged):
| Item | M3-train-004 | M3-train-005 |
|---|---|---|
| motion playback rate r | 1 | U(1 − 0.2L, 1 + 0.25L): 0.8–1.25 at L=1; reference velocities × r |
| box_offset_x/y | ±0.10 m | lerp to ±0.15 m at L=1 |
| box_offset_yaw | ±15° | lerp to ±25° at L=1 |
| box_offset_away | 0–0.15 m | lerp to 0–0.25 m at L=1 |
| actor box_pose_b noise | none | N(0, (0.02 L)²) position, N(0, (0.035 L)²) per rot6 element; critic clean; play none |
| box friction (startup) | 0.4–1.0 | 0.4–1.0 (widening dropped, see amendment) |
| actuator delay (train) | 0–4 physics steps | 0–6 (full range from it 0); play cfg stays 0–4 (`dr.play_delay_steps`) |
| box mass final range | 1.5–4.5 kg | 1.3–5.3 kg |
| mass curriculum levels | [0.4,0.6], [0.75,1.5], [1.0,3.0], [1.5,4.5] | [1.5,4.5], [1.3,5.3] (warm start; all inside the held-out gap 1.25–5.5) |
| robustness curriculum (new) | — | L 0→0.25→0.5→0.75→1; advance when EMA(success, pre-grasp starts) ≥ 0.40 after ≥ 300 it, or after 2000 it; held at 0 until mass is at its last level |
| episode_length_s | 12 | 12 (longest pre-grasp start → clip end at r = 0.8 is 10.54 s) |

Pushes: the mjlab tracking `push_robot` event was already on in training; it is unchanged.
Warm start from M3-train-004/model_43499.pt; the obs layout is identical, so the checkpoint loads strictly.

Checks (2026-12-15, GPU free):
- `check_robustness` (256 envs): passed, all items listed in walkthrough.md. `check_mass_curriculum` and `check_reset` (L=0) passed.
- Replay at fixed rates on training clips, play cfg (no DR, pre-grasp window starts, 3 kg), 512 envs, 1 episode each
  (`boxcarry/scripts/checks/replay_rate.py`; logs `logs/replay_rate_teleport.log`, `logs/replay_rate_policy_43499*.log`):

  Robot written onto the reference every step, box offsets 0:
  | r | box_lost | box_dropped | motion_end | box off floor | 1 s hold |
  |---|---|---|---|---|---|
  | 0.8 | 311 | 77 | 124 | 0.150 | 0.000 |
  | 1.0 | 311 | 77 | 124 | 0.150 | 0.000 |
  | 1.25 | 297 | 91 | 124 | 0.150 | 0.000 |
  The kinematic reference doesn't hold the box at any rate, the same as the M3 B3 teleport result at r = 1
  (box_lost 301 / dropped 84 / motion_end 127). 0.8 and 1.25 are no worse than 1.0, so this test gives no
  reason to narrow the range. It also can't show that the extremes are feasible, because 1.0 already fails.

  model_43499 driving the robot (play cfg box offsets on, as evals nominal):
  | r | hold 1 s and clip end | off floor | non-motion_end terminations |
  |---|---|---|---|
  | 0.5 | 0.238 | 0.631 | box_lost 252, other 14 |
  | 0.65 | 0.555 | 0.646 | 22 |
  | 0.8 | 0.633 | 0.646 | 3 |
  | 1.0 | 0.637 | 0.641 | 2 |
  | 1.1 | 0.619 | 0.641 | 3 |
  | 1.25 | 0.438 | 0.641 | 8 |
  Reading: on training clips the current policy is already insensitive to slowing down to 0.8×; it drops
  at 1.25× (and at 0.5×). The hold at r = 1.25 is limited partly by clip 034 (58 lifted frames < 50 steps × 1.25).
  Uniform slowing to 0.8× doesn't reproduce the sub7 failure, and sub7's lift onset is ~2× later
  (equivalent r ≈ 0.5 for that phase only). So rate randomisation in 0.8–1.25 may not by itself close the sub7 gap.
  Flagged for Sid before launch.
- Smoke: `train.sh --num-envs 64 --max-iters 2 --resume model_43499` ran with exit 0 and loaded the checkpoint, but rsl_rl
  wrote no episode tags. Its logger takes the keys from the first step's `extras["log"]`, which is empty when no
  env resets on that step, as is likely with 64 envs. A 1024-env, 3-iteration smoke logged every
  `Curriculum/robustness/*`, `Curriculum/box_mass/*` and `Metrics/motion/rate` tag. A 4096-env, 12-iteration
  run measured 4.45–4.52 s/iter. All three smoke run dirs were deleted.
- Eval harness: `evals/run.sh boxcarry --ckpt model_43499 --num-envs 64 --tag smoke-robustness --check-obs 5`
  ran with exit 0. Obs-vs-clean diff was 0 on every term, and the result was 0/64 with lift 37 / hold 27, the same kind
  as the 500-episode nominal (0/500, lift 251 / hold 249). The result dir was deleted.

Launch (Sid; cwd `skills/boxcarry`), ~20 h at 4.5 s/iter, iterations 43499 → 59498:
```bash
nohup setsid env PYTHON=/home/sid/bheema_rl_env/bin/python boxcarry/scripts/train.sh --run-id M3-train-005 \
  --max-iters 16000 --wandb --video --video-every-iters 2500 \
  --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-08_14-43-02_M3-train-004/model_43499.pt \
  > logs/M3-train-005.log 2>&1 < /dev/null &
```
Watch: `Curriculum/box_mass/level` should reach 1 at ~200 it. Then `Curriculum/robustness/level` and
`success_ema`, and `success_pg / pregrasp_start` at each level. Fallback advances alone would mean the
policy isn't keeping up.
Outcome: not launched.

### M3-train-005 amendment (2026-12-15, before launch)
- `robustness.rate_dev` [0.2, 0.25] -> [0.5, 0.25]: L=1 playback rate 0.5-1.25x. Reason: replay with model_43499
  gave success 0.633 at r=0.8 vs 0.637 at 1.0 (0.8 already covered); held-out sub7 lifts ~2x later (~0.5x for
  that phase), where model_43499 gets 0.238. Sid chose 0.5-1.25.
- `episode_length_s` 12 -> 18: longest pre-grasp start to clip end at r=0.5 is 16.84 s.
- check_robustness re-run with the new range: passed.
- Critic review (2026-12-15): no blocking bugs. Applied:
  - Box friction widening 0.3-1.1 dropped (back to 0.4-1.0). MuJoCo combines geom friction by max; terrain is
    1.0 (not randomised) and arm geoms 0.4-1.0, so box mu below 0.4 never takes effect and box-floor mu is
    always >= 1.0. Same effect makes foot_friction below 1.0 inert (pre-existing, not changed here).
  - evals/adapters/boxcarry.py: summary `train_mass_range_kg` now read from the checkpoint's params/boxcarry.yaml
    (was the live yaml, which would mislabel M3-train-004 results as 1.3-5.3 kg).
  - Known, not changed: curriculum level/EMA are not saved in checkpoints; resuming M3-train-005 restarts mass at
    [1.5,4.5] and L at 0. Late carry starts cannot latch the 1 s hold at r=1.25; read success_pg, not success.

## M3-train-005b (2026-12-16): smoothness + live reward editing, resumed from M3-train-005/model_53000

Sid saw jerky motion in run 5 and asked to change rewards mid-run. Run 5 cannot pick up changes
(weights are loaded at launch), so it was stopped at iteration 53227 (last checkpoint model_53000) and resumed with:
- `action_rate_l2`: -0.1 -> -0.3
- new `joint_acc_l2` (mjlab mdp.joint_acc_l2, all joints): -1.0e-6. Smoke run (128 envs, from
  model_53000): Episode_Reward/joint_acc_l2 about -0.13 to -0.30 vs action_rate_l2 about -0.5 to -0.9
  (at -2.5e-7 it was about -0.05, too small to matter).
- `--live-rewards` (tasks/live_rewards.py): weights editable in logs/live_rewards/M3-train-005b.yaml;
  smoke run: an edit at iteration 53010 applied at 53018 (poll_s 10), logged to the .log file and
  Curriculum/live_rewards/*.
- Curricula `start_level`: box_mass 1, robustness 4 (both at top, as run 5 reached), so the resume
  does not re-climb (~2.3k iterations in run 5).
- Everything else as M3-train-005. Watch success_pg / pregrasp_start; if it drops more than a few
  points, lower action_rate_l2 live (e.g. -0.2).

### M3-train-005b result (eval 2026-12-17, final ckpt model_59499)

| Checkpoint | Held-out person (500 eps) | Training clips (500 eps) | action_rate (held-out / train) | joint_acc_rms (held-out / train) |
|---|---|---|---|---|
| M3-train-004/model_43499 | 0/500 = 0.0% [0.0, 0.8] | 311/500 = 62.2% [57.9, 66.3] | 0.883 / 0.578 | 88.4 / 67.1 |
| M3-train-005b/model_59499 | 40/500 = 8.0% [5.9, 10.7] | 499/500 = 99.8% [98.9, 100.0] | 0.571 / 0.433 | 69.1 / 60.3 |

Nominal physics, zero actuator delay, seed 20261213. Robustness sweep (noise/delay/freeze/zero) not yet run.

#### M3-train-005b sweep (model_59499, 500 eps each; box-pose corruption only)

| Condition | Held-out person | Training clips |
|---|---|---|
| nominal | 40/500 = 8.0% [5.9, 10.7] | 500/500 = 100.0% [99.2, 100.0] |
| noise 1 / 2 / 5 / 10 cm | 7.8 / 7.2 / 10.0 / 10.6% | 99.8 / 98.4 / 98.0 / 95.6% |
| delay 20 / 60 / 100 / 200 ms | 8.8 / 13.0 / 16.6 / 21.2% | 97.8 / 97.2 / 69.0 / 33.0% |
| freeze box obs | 0/500 = 0.0% | 27/500 = 5.4% |
| zero box obs | 0/500 = 0.0% | 0/500 = 0.0% |
| box mass 0.75-1.25 kg (below train 1.3) | 5.6% | 71.4% |
| box mass 5.5-6.5 kg (above train 5.3) | 4.4% | 99.6% |

Notes: training-clip nominal is 500/500 here vs 499/500 in the earlier trainclips eval (same seed; GPU nondeterminism).
Held-out success RISES with box-pose delay (8.0 -> 21.2%). Unexplained; hypothesis: stale box pose makes the
policy lift later, closer to the held-out subject's late lift. Not investigated.
Freeze/zero collapse => the policy uses the box observation. Light boxes are the physics weak spot.

## M3-train-006 (planned 2026-12-17): box-pose latency robustness

Motivation (M3-train-005b sweep): noise is cheap (95.6% at 10 cm) but box-pose delay is not
(69.0% at 100 ms, 33.0% at 200 ms on training clips).

- New actor term `BoxPoseDelayed` (train only): noisy box pose from d steps ago, d ~ U{0..floor(L*5)}
  per episode (0-100 ms at 50 Hz). `robustness.box_pose_delay_max_s: 0.1`. Obs layout unchanged
  (same `box_pose_b` key, 9 dims), so it resumes from M3-train-005b/model_59499.
- 200 ms delay stays outside training as a held-out condition; mass range unchanged (0.75-1.25 and
  5.5-6.5 kg stay held-out).
- Everything else as M3-train-005b (action_rate -0.3, joint_acc -1e-6, curricula at top, live rewards).
- Does not target the held-out-subject gap (motion style); expect training-clip delay robustness, not
  held-out gains.

### M3-train-006 launched 2026-12-17 06:50

tmux session `boxcarry6`; resumed from M3-train-005b/model_59499; 14,000 iterations
(to 73,499), live rewards in `logs/live_rewards/M3-train-006.yaml`; 22k steps/s, ETA ~17.5 h.
Only change vs 5b: per-episode box-pose delay U{0..L*5} steps (0-100 ms).

### M3-train-006 health check 2026-12-17 07:10 (iteration ~59,850)

- Pre-contact success (success_pg / pregrasp_start, 30-iteration windows): 0.39 -> 0.47 -> 0.56
  -> 0.60 -> 0.63; latest ~0.59-0.63. 5b ended at ~0.715 without the delay. The first ~150
  iterations read low because episode statistics refill after resume; the curve is recovering.
- Falls: fall_height 0, fall_orientation 0.04 per window. box_dropped 0.125 (5b: 0.14).
- Curricula at top level (robustness level_idx 4, box_mass level 1); speed range active
  (mean rate 0.87). Live rewards loaded (action_rate_l2 -0.3), no edits.
- Verdict: healthy. The drop vs 5b is the cost of the new box-pose delay; check again at
  ~62k that it climbs back toward 0.7.

### M3-train-006 live reward edit 2026-12-17 11:54 (iteration 63,445)

Walking looked worse than run 4. Tracking metrics show it regressed at run 5 (joint error
0.58 -> 1.13, body-pos error 0.031 -> 0.056), not in run 6; likely cause is the 0.5-1.25x
speed warp applied to the whole clip. Live edit: motion_global_root_pos 1.0 -> 1.5,
motion_body_pos 1.0 -> 1.5. Watch error_body_pos / error_joint_pos down, success_pg/pregrasp
not below ~0.65.

### Live-edit result, 2026-12-17 12:41 (iterations 63,445-64,029)

| Window | error_body_pos | error_joint_pos | error_anchor_pos | success_pg/pregrasp |
|---|---|---|---|---|
| Before (63,245-63,444) | 0.056 | 1.177 | 0.180 | 0.719 |
| After, 63,445-63,594 | 0.057 | 1.167 | 0.173 | 0.723 |
| After, 63,895-64,029 | 0.055 | 1.185 | 0.172 | 0.724 |

Root path tracking improved slightly (anchor error -4%); body and joint tracking did not
move. Lift success unchanged. Raising tracking weights is not the lever for gait quality;
the regression is structural (whole-clip speed warp / box offsets). Weights left at 1.5.

### M3-train-006 result (stopped at 65,553; eval model_65500), 2026-12-17

| Condition (500 episodes) | 5b / model_59499 | **6 / model_65500** |
|---|---|---|
| Held-out person (sub7) | 40/500 = 8.0% [5.9, 10.7] | **81/500 = 16.2% [13.2, 19.7]** (lift 89, hold 330) |
| Training clips | 499/500 | **500/500** [99.2, 100] |
| Training clips, box-pose delay 100 ms | 345/500 = 69.0% | **499/500 = 99.8%** |
| Training clips, box-pose delay 200 ms (outside training range) | 165/500 = 33.0% | **458/500 = 91.6%** [88.8, 93.7] |

- Latency robustness fixed on known motions, including 200 ms which was never trained.
- Held-out person doubled (8 -> 16%) but remains weak; failures are mostly in the hold.
- Smoothness unchanged vs 5b (training clips action_rate 0.43, joint_acc_rms 60.6).
- Gait tracking still at the run-5 level (see live-edit note); not addressed.
- Stopped by request to start the two-teacher student; model_65500 is its box-carry teacher.

## Finding (2026-12-19): from run 5 on, the teacher never puts the box down

Training-clip evals (500 episodes, `evals/run.sh boxcarry --task Boxcarry-G1-Teacher`), box lowest corner below 5 cm at episode end:

| Checkpoint | Success | Box on the floor at the end |
|---|---|---|
| M3-train-004 model_43499 | 311/500 | 311 of 311 successes (median final box error 0.081 m) |
| M3-train-005 model_44000 | 311/500 | 500/500 episodes |
| M3-train-005 model_48000 | 493/500 | 0/500 |
| M3-train-005 model_53000 | 499/500 | 0/500 |
| M3-train-005b model_59499 | 499/500 | 0 of 499 successes (median final low z 0.46 m, error 0.54 m) |
| M3-train-006 model_65500 | 500/500 | 0 of 500 successes (median final low z 0.46 m, error 0.55 m) |

The put-down was lost between iterations 44,000 and 48,000 of run 5, the first run with the robustness changes (playback rate 0.5-1.25x, wider box offsets, box-pose noise and delay, 18 s episodes, action_rate -0.3, joint_acc). The success definition (success_bonus latch: box within 0.15 m of the reference for 1 s, plus clip end) does not require the box to be put down, so the evals counted these as successes. Root cause not yet isolated. The run 5b / run 6 training-clip success numbers (499/500, 500/500) are therefore carry successes without placement.

## M3-train-007 (built 2026-12-19, not launched): resume run 4 + put-down rewards + failure-weighted clips

Approved by Sid 2026-12-19. Why: see the finding above. Run 4 (model_43499) puts the box down in all 311
training-clip successes; runs 5–6 never do. `grip` (w 1.0) and `multi_link_contact` (w 0.5) paid whenever the
box was lifted, whatever the reference phase, so holding after the reference put-down out-earned placing
(`box_target_distance` ≤ 1.0). Run 4 per clip: 033/034/088, 077 and 003 at 100%; 082/083/084 at 0%, all
failing at lift. Those three are the only clips whose reference lifts both early (0.7–0.9 s) and high (~0.61 m).

Seed 42, 4096 envs, resume `M3-train-004/model_43499.pt`, 12,000 iterations (43,499 → 55,498).

Config diff vs run 4's resolved `params/env.yaml`. Computed with a structural YAML diff of the new resolved
cfg; there are no other differences:
| Item | M3-train-004 | M3-train-007 |
|---|---|---|
| grip, multi_link_contact | paid while box lifted | `ref_gated: true`: also need reference box lowest corner > lifted_m (0.10 m) |
| box_placed (new) | — | weight 1.0, `low_z_max_m` 0.05, `xy_std_m` 0.15 (below) |
| clip sampling | uniform | `failure_weighted`, floor 0.5, EMA α 0.01 per clip episode, init 0 (= uniform at start) |
| metric success_placed_pg (new) | — | success latch & motion_end & no failure term & box low < 0.05 m & xy err ≤ 0.15 m, pre-grasp starts |
| curriculum.box_mass start_level | — (climbed 0 → 3 in run 4) | 3: same levels list, starts and stays at [1.5, 4.5] kg |
| curriculum.live_rewards | — | present (inactive unless `--live-rewards`) |
| commands.motion rate_dev / robust_box_offset_* | absent | (0, 0) / None (inert defaults; `robustness.enabled: false`) |
| function names | box_mass_curriculum, box_height_progress, success_bonus, box_dropped, mdp.m_* | class / module renames from later refactors (same terms) |
The same as run 4, as the brief required: L = 0 with no robustness curriculum term, rate 1, run-4 box offsets,
clean actor `box_pose_b` (no noise or delay), `episode_length_s` 12, `action_rate_l2` -0.1, no `joint_acc_l2`
term, actuator delay 0–4 steps, box mass 1.5–4.5 kg.

`box_placed`: pays only in the reference put-down phase, i.e. the reference box lowest corner was > 0.10 m
earlier in the episode and is < 0.10 m now. It needs the simulated box to have been off the floor (lowest
corner > 0.10 m) earlier in the episode, and pays
`[box low < 0.05 m] * exp(-xy_err^2 / 0.15^2)`. Weight 1.0: the same per-step size as `grip`, which no longer
pays in that phase. The put-down phase is 82–132 frames on the training clips, so the most an episode can
earn is ~80–130, against `success_bonus` 20.

Floor 0.5: an always-failing clip is drawn at most 3× as often as an always-succeeding one. With run 4's
split (3 of 8 originals at 0%), that sends at most ~64% of draws to the hard clips, so solved clips keep ≥ 1/3
of their uniform share.

The EMA uses `success_placed`, not the bare latch, so clips that are carried but not put down also count as failures.

Not done (brief item 6, optional): no resets 0.3–0.5 s before the reference lift. Those starts fall inside the
reference contact phase, which is neither a pre-grasp nor a carry start. They would need a third start type
so the `*_pg` metrics and the clip EMA stay clean.

Eval success definition changed (2026-12-19, `evals/adapters/boxcarry.py`):
- `success` = `success_carry` & `placed`. `placed`: at the motion_end step, with no failure termination, box
  lowest corner < 0.05 m and horizontal distance to the reference box end position ≤ 0.15 m (= success_bonus `tol_m`).
- `success_carry` is the old `success`.
- Summaries written before 2026-12-19 have no `success_definition` key, and their `success` is the old definition.

Re-score, training clips, 500 episodes, seed 20261213, nominal:
| Checkpoint | success (placed) | success_carry (old) |
|---|---|---|
| M3-train-004 model_43499 | 307/500 = 61.4% [57.1, 65.6] | 311/500 = 62.2% [57.9, 66.3] |
| M3-train-006 model_65500 | 0/500 = 0.0% [0.0, 0.8] | 500/500 = 100.0% [99.2, 100.0] |

Run 4's 4 carry successes that miss `placed` are on the floor but 0.19 m (median) from the reference end
position. In run 6 every episode ends with the box held (median low z 0.46 m).

The `placed` column alone also counts boxes that were never lifted but end within 0.15 m of the reference
end position: run 4 gets 463/500, including 76–87% on 082/083/084. Read it only together with `success_carry`.

Results: `evals/results/boxcarry/M3-train-00{4,6}-*__trainclips_placed/`.

Smoke (2026-12-19, both run dirs deleted afterwards):
- M3-smoke-007: 256 envs, 30 iterations from model_43499, exit 0. The checkpoint loaded (iteration 43,499).
  - `Curriculum/box_mass/level` 3, 1.5–4.5 kg (sampled 1.50–4.47) from the first log step.
  - `Metrics/motion/rate` 1.0. No `Curriculum/robustness/*` tags, no `joint_acc_l2`.
  - Last iteration: `Episode_Reward/box_placed` 0.027, grip 0.147, multi_link_contact 0.063.
  - success_placed_pg 0.203 vs success_pg 0.344 (pregrasp_start 0.82; the first episodes are still filling in).
  - `Curriculum/clip_sampling/*`: EMAs start updating; 082/083/084 at 0; `p_max_x_uniform` 1.003.
- M3-smoke-007b: 4096 envs, 40 iterations, exit 0, 4.46–4.48 s/iteration.
  12,000 iterations take ~14.9 h, plus video renders.

Critic review (2026-12-19): no blocking bugs. Verified:
- Step and reset ordering: the curriculum reads the terminal state, then clip weights are used by the same reset's resample.
- The metric reads the terminal step.
- The eval recorder reads the terminal state.
- The startup guard, the EMA math and the clip index mapping. Uniform mode keeps the old RNG path.
- The mass resume stays at level 3.
- `box_placed` can't be farmed, including from carry starts.
- The resolved-cfg diff.

Fixed:
- The eval `placed` column now also excludes failure terminations. `success` was already correct, and the
  re-scores are unchanged: all 1000 episodes ended at motion_end.
- A wrong yaml comment.

Open:
- `student/student/multi/env_cfg.py` builds the training cfg from this shared `boxcarry.yaml`. New student
  runs will inherit run 7's settings (robustness off, failure-weighted clips).
- `evals/report.py` reads `success` from old and new summaries without checking the definition.
Neither is changed here; both are outside this build's scope.

Launch (Sid, tmux, cwd `system1/skills/boxcarry`):
```bash
PYTHON=/home/sid/bheema_rl_env/bin/python boxcarry/scripts/train.sh --run-id M3-train-007 \
  --max-iters 12000 --wandb --video --video-every-iters 2500 --live-rewards \
  --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-08_14-43-02_M3-train-004/model_43499.pt \
  2>&1 | tee logs/M3-train-007.log
```
Watch:
- `success_placed_pg / pregrasp_start` should rise above run 4's level and track `success_pg / pregrasp_start`.
- `Curriculum/clip_sampling/ema/sub10_largebox_08{2,3,4}_original`.
- `Episode_Reward/box_placed`.
- `Curriculum/box_mass/level` stays 3.
Outcome: not launched.

### M3-train-007 stopped (2026-12-19 18:20) at iteration 44,297 (~800 iterations)

Flat at run-4 level: success_placed_pg 0.198 -> 0.201, success_pg 0.299 -> 0.289, mean reward 20.0 -> 20.2; clip EMA 0.000 on sub10_largebox_082/083/084 after ~650 envs each at 16% sampling; box_off_floor_pg 0.20 -> 0.156. No successes on the hard clips means nothing for PPO to reinforce. Next: M3-train-007b, same changes plus grab practice (pre-lift starts, slower reference around the lift on the hard clips).

## M3-train-007b (built 2026-12-19, not launched): M3-train-007 + grab practice

Approved by Sid 2026-12-19. Why: M3-train-007 was flat for ~800 iterations (see above). Clip EMA was exactly 0 on
082/083/084 even though each was drawn 16% of the time, so PPO had no successful grabs on those clips to reinforce.
Seed 42, 4096 envs, resume `M3-train-004/model_43499.pt`, 12,000 iterations (43,499 → 55,498).

Config diff vs M3-train-007 (resolved env.yaml; all M3-train-007 changes kept):
| Item | M3-train-007 | M3-train-007b |
|---|---|---|
| motion.prelift_start_prob | — (0) | 0.2 of all resets: start uniform in [onset − 0.5 s, onset], onset = reference box lowest corner > 0.02 m; reference state, no box offset |
| motion.clip_rate | — | 0.7 on sub10_largebox_082/083/084 (all D4 variants); train only |
| coupled reset of a box at rest | rigid velocity noise | reference velocity (affects pre-lift starts only) |
| metrics | — | prelift_start, success_placed_prelift, early_fail_prelift, early_fail_pg |
| start fractions (per reset) | pre-grasp 0.7 / carry 0.3 | pre-grasp 0.5 / carry 0.3 / pre-lift 0.2 |
Vs run 4: the M3-train-007 table above plus these rows. Everything else is the same as run 4.

Why prelift_start_prob 0.2:
- It is taken from the pre-grasp share (0.7 → 0.5), so pre-grasp starts, which the success metric and the
  clip EMA are based on, stay half of all resets.
- Carry starts stay at run 4's 0.3.
- With failure-weighted clip picks, the hard clips get the largest share of pre-lift starts.

Why 0.7×: run 4 replay showed 0.8× costs nothing on training clips (M3-train-005 replay table). These three
clips are the only early and high lifts, so a slower reference gives the policy more time to get its arms under the box.

Eval stays at rate 1: the eval measures the real clip. Training metrics on those clips are at 0.7×, so
training-time success there overstates eval success.

Excluded from every *_pg metric, the clip EMA and both curricula: pre-lift starts, via `midtask_start` (carry or pre-lift).

Checks (2026-12-19; both smoke run dirs deleted afterwards):

Static check (1024 envs):
- Every valid clip has a pre-lift window, ending 3–4 frames before its carry window.
- Sampled fractions: carry 0.293 / pre-lift 0.207 / pre-grasp 0.501.
- Rate 0.7 applies to exactly the 24 variants of 082/083/084, and 1.0 to the rest.
- Pre-lift starts are inside their window with zero offset.
- Slowest start-to-end 8.44 s < 12 s.

M3-smoke-007c (256 envs, 40 iterations from model_43499, before the reset fix):
- exit 0; prelift_start 0.17 of ended episodes.
- early_fail_prelift / prelift_start ≈ 0.13, against 0 for pre-grasp starts.

Reset diagnostic, 1024 envs, all pre-lift starts, run-4 policy, 25 steps:
- Before the fix, box speed at reset was median 0.49 / max 1.44 m/s and 64 episodes ended early
  (box_dropped 60, ee_body_pos 4).
- Carry starts, same test: 1 early end.
- After the reset-velocity fix: box speed median 0.03 m/s, but early ends were still 65–67, almost all
  box_dropped, spread over all 8 originals (5–13 each), including clips run 4 solves 100% of.
- Reading: no reset explosion. The run-4 policy loses its grip on ~6% of pre-lift starts it didn't set up
  itself, which is the grab these starts train.

M3-smoke-007d (4096 envs, 40 iterations, after the fix): exit 0, 4.47–4.48 s/iteration.
- Last-10-iteration means: prelift_start 0.181, pregrasp_start 0.504.
- early_fail_prelift 0.0141 (7.8% of pre-lift episodes); early_fail_pg 0.0007 (0.1%).
- success_placed_prelift 0.027, success_placed_pg 0.136, success_pg 0.225.
- rate mean 0.884; box_mass level 3; clip-sampling `p_max_x_uniform` 1.11.

Critic review (2026-12-19): no blocking bugs. Verified:
- The quaternion convention, the windows and the clamps.
- Every carry-start exclusion now uses `midtask_start`; the remaining `carry_start` uses mean carry starts only.
- Metric timing, rate scaling of every reference velocity, and play/eval at rate 1.
- An unchanged RNG path when prelift_start_prob is 0.

Fixed:
- The coupled at-rest box velocity (its risk 2, confirmed by the diagnostic above).
- An episode-length vs slowest-clip check, now in `MultiClipMotionCommand` and per clip.
- An assert that carry_start_prob + prelift_start_prob ≤ 1.
- `check_robustness.py` neutralises clip_rate and pre-lift starts, and needs `robustness.enabled`.
- Docstrings, and a stale episode_length comment.

Open:
- The shared `boxcarry.yaml` also drives `student/multi/env_cfg.py`, so new student runs would inherit
  pre-lift starts and the 0.7× clips.
- The pre-lift window is inclusive (26 frames).

Launch (Sid, tmux, cwd `system1/skills/boxcarry`), ~14.9 h at 4.47 s/iteration plus video renders:
```bash
PYTHON=/home/sid/bheema_rl_env/bin/python boxcarry/scripts/train.sh --run-id M3-train-007b \
  --max-iters 12000 --wandb --video --video-every-iters 2500 \
  --resume logs/rsl_rl/boxcarry_g1_teacher/2026-12-08_14-43-02_M3-train-004/model_43499.pt \
  2>&1 | tee logs/M3-train-007b.log
```
Watch:
- `Curriculum/clip_sampling/ema/sub10_largebox_08{2,3,4}_original` leaving 0.
- `success_placed_prelift / prelift_start` on the hard clips (not split per clip; read with the EMA).
- `success_placed_pg / pregrasp_start` against run 4's level (~0.29 at start).
- `early_fail_prelift / prelift_start` falling from ~0.08.
Diagnose (don't re-run) if the hard-clip EMA is still 0 after ~2k iterations.
Outcome: not launched.

### M3-train-007b check at model_46500 (2026-12-19 22:39, ~3k iterations in)
Per-clip success EMA (training sampler, hard clips play at 0.7x in training):
082 0.000 -> 0.617, 083 0.000 -> 0.537, 084 0.001 -> 0.608; easy clips 0.47-0.68; ema_min 0.000 -> 0.406.
success_placed_pg 0.146 -> 0.302, success_pg 0.231 -> 0.414, box_placed 0.044 -> 0.102, grip 0.117 -> 0.198,
early_fail_prelift 0.014 -> 0.005, mean reward 20.9 -> 27.5. Hard clips have started lifting; run continues.
Caveat: the eval plays every clip at 1.0x, so hard-clip eval success may be lower than the training EMA.

### M3-train-007b result (model_55000; run stopped by Sid at iteration 55,413, 2026-12-20)
500-episode evals, success = carried AND placed (box lowest corner < 0.05 m, <= 0.15 m from the clip's end position). Clips at 1.0x.
| | Placed (new) | Carried (old def.) |
|---|---|---|
| Training clips | 433/500 = 86.6% [83.3, 89.3] | 498/500 |
| Held-out (sub7) | 18/500 = 3.6% [2.3, 5.6] | 41/500 = 8.2% |
Reference: run 4 training clips 307/500 placed; run 6 training 0/500 placed, held-out 81/500 carried.
Per training clip (placed/n): 033 66/67, 034 60/60, 082 55/63, 083 59/59, 084 36/67, 088 63/63, 077 35/62, 003 59/59.
All 65 carried-not-placed episodes put the box on the floor, median 0.20 m from the target (just outside the 0.15 m tolerance).
Held-out failures: lift 182, hold 276, carry_place 24; clip 046 0/256 carried. Held-out generalisation is still the open problem.
