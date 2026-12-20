# Fridge skill — experiment log

## 2026-12-11 — M0a data audit

ParaHome downloaded (seq 6.8 GB, scan 393 MB, smplx_seq 534 MB unzipped). 162 "Open refrigerator"
segments; 59 usable (28 right-hand, 31 left-hand, all lower door). Gate passed. Retargeting (M0b)
and fridge model (M0c) started in parallel.

## 2026-12-11 — M0c fridge model done; M0b first pass

M0c: all checks pass (rerun independently): breakaway 40.7 N at the handle, hook test opens the
door to 80.7°. Handle hookable only at z 0.535–0.685 m (bar below the door top), below the human
grasp height (0.72 m); retarget targets the handle instead. Straight-out pulls slide off at ~22°;
the hand must follow the door's arc.

M0b first pass: 59/59 clips pass hand / joint-limit / foot-skate gates, but robot–door
penetration > 1 cm in 56/59 clips (median worst 6.5 cm): the scaled robot stands in the door's
swing. Human releases the door before 60° in 32/59 clips; 6 clips had the door already open at
labelled contact start.

Decisions (coordinator): per-clip base placement search + stepping + collision avoidance, with a
new gate of ≤ 1 cm robot–door penetration; keep early-release clips as recorded and accept the
door reaching 60° after release in M0d if the robot's contact broke the seal; find the true door
start backward from the label and drop clips already open > 5°; soft-limit cost; wrist
orientation task during contact.

## 2026-12-12 — M0b v2 (after overlap fix)

58 clips (s46_1830 dropped: door already 5.3° open at true onset). Gates: hand 58/58, joint
limits 58/58, foot skate 57/58, robot–door penetration ≤ 1 cm 35/58 (median worst 0.51 cm, max
2.82 cm; v1 median 6.46 cm), all gates 34/58 (eval 7/11). Overlap failures are brief (1–13
frames), 21/23 after release while the free door keeps swinging; 19/23 are left-hand clips.
Soft-limit frames median 5.5 (v1 121). Critic review (M0a–M0c) and replay test (M0d) started.

## 2026-12-12 — Critic review M0a–M0c

Confirmed bugs in M0b: (1) release index ends too early in 26/58 clips (reference door keeps
opening with no hand on it, e.g. s36_690 "released" at 2.6° then opens to 73°); (2) door-start
search latches onto small tugs before the main swing. Risks: feet dragged along the floor pass the
skate gate (s110_5601, s18_3450); closed door angle not zeroed (±1°, ≈ 5 mm at the bar). Checked
correct: door sign convention, fridge.xml = builder, hand capsule placement, motion format and
quaternions, velocities, split (no overlap, held-out participants complete), seal model.
Retarget agent regenerating with fixes; replay test waits for the new data.

## 2026-12-12 — M0b v3 and v4 (final)

v3 (critic fixes): release now physically consistent (coast overshoot ≤ 5.5°, was > 15° in 26
clips); door at release median 80.1°; zeroed closed angle; drag gate added. Longer hold made
post-release overlap worse (29/59).
v4: post-release hand path replanned in the door frame (slide sideways out of the gap, back out,
then blend to the human); look-ahead door collision. Overlap 46/59, all gates 42/59 (train 34/48,
eval 8/11). Train excludes 4 drag/skate clips → 44 train, 11 eval (p11, p21, p29 held out).

## 2026-12-12 — M0d replay test v1: FAIL (on v4 data)

18/59 clips pass at nominal physics; 302/944 perturbed runs (32.0%, gate ≥ 90%). The hook and
seal mechanics work (seal broken by the active hand in 56/59, door ≥ 60° in 59/59; 921/944
perturbed runs would pass without the 2 cm penetration rule). Failures are robot–door penetration,
37 of the 41 worst in frames where the reference arm jumps. Confirmed: every clip has a joint step
> 0.4 rad per 50 Hz frame (median max 1.33, max 2.0 rad/frame): IK fallback solves drop the
velocity limit and the arm flips configuration between frames. Sent back to M0b: keep the velocity
cap (0.15 rad/frame) in every solve, solve at 50 Hz, add joint-step and inter-frame overlap gates.
No training until M0d passes.

## 2026-12-12 — M0b v5 + replay v2: still FAIL (73.2% vs 90%)

Root cause of joint jumps: VelocityLimit capped per IK iteration (0.2 rad × 25 iterations), not
per output frame. Fixed with a per-frame 0.15 rad step box in every QP; hand routed around the
free edge after release; approach staging moved out to 0.13 m. Joint-step gate 59/59; replay
nominal 47/59, perturbed 691/944 (73.2%). Remaining failures: 195/265 worst penetration
post-release (forced robot follows a retreat planned against the reference door; sim door swings
differently), 42 approach, 16 tail, 12 contact; 13 seal broken by a non-active body part.
Counting penetration only through contact would give ~94%, but the gate is NOT being redefined.
Decision: fix clip scope instead — the human's post-release motion reaches into the fridge, which
is outside this skill; v6 ends clips at release + 0.4 s and appends a 1.5 s synthesized retreat to
a neutral stance clear of the door's plausible angle band.

## 2026-12-12 — M0b v6 + replay v3: worse (58.4%)

Clips cut at release + 0.4 s with a 1.5 s synthesized retreat to neutral, checked against the door
band [release − 10°, 110°]. Replay 551/944 (58.4%, v5 73.2%). All 24 nominal failures are
penetration, 23 post-release: active wrist/elbow vs the handle bar during the retreat. Clips that
pass all M0b gates (21/59) replay at 328/336 (97.6%): the gates predict replay; the weak part is
the arm's retreat from the handle. Paused for Sid's decision on how to proceed (6 retarget passes so
far).

## 2026-12-12 — M0b v7 + replay v4: M0d GATE PASSED

Sid chose "let the policy learn the retreat": clips end at release + 0.1 s; replay disables robot
contacts after the clip so the door coasts (the gate covers approach/hook/pull, not the retreat).
M0b v7: 51/59 pass all gates; train 44 (4 drag exclusions), eval 11. Replay: nominal 57/59,
perturbed 873/944 = 92.5% (≥ 90%). Eval 173/176. Next: M1 env.

## 2026-12-12 — M1 training environment built (not benchmarked, no smoke run)

Tasks `Fridge-G1-Teacher` / `Fridge-G1-Teacher-Eval` (docs/walkthrough.md M1).
- Obs: actor 181, critic 355, action 29.
- Seal per physics step via a zero-dim action term.
- 30% mid-task starts; 2 s free phase after each clip; success = door ≥ 60° + upright + retreat at the end.
- `check_env.py` (512 envs) passed everything except the seal value check (a check bug, fixed, not rerun).
- Thermal trips: the check run was killed twice at CPU package 102 °C (512 envs) and 105 °C (64 envs).
  Per the thermal rules, nothing further was run: no VRAM benchmark, no smoke training.
- Open issue: train clip s20_3000's reference door coasts to 25.7° after the clip, so it can never
  succeed while tracking.
No training run.

## 2026-12-12 — M1 env built; checks halted by laptop overheating

The laptop powered down at 14:13 (heat). After restart, every env check (512 and then 64 envs,
low priority, 4 cores, power profile 'balanced') drove the CPU package to 100–105 °C within
seconds; runs killed by a temperature kill switch (CPU ≥ 92–95 °C / GPU ≥ 83 °C). All compute
for the fridge build is stopped pending a cooling fix or turbo cap. One earlier 512-env check
completed: mid-task starts correct (door error 0.00°, hand in the handle gap in 100% of envs),
`_pg` metrics zero on mid-task envs, no NaNs; seal check had a bug in the check itself (fixed, not
rerun). Not run: VRAM benchmark, smoke training, play/eval. Critic reviewing M1 statically (no
code execution).

## 2026-12-12 — M1 critic fixes (file edits only, no code run)

1. **Bug:** `motion_end` (time_out) was bootstrapped by PPO as a truncation. Fixed with
   `cfg.is_finite_horizon = True`; the episode still ends at clip + free phase.
2. **s20_3000 excluded** from train (reference door coasts below 60°); 43 train clips. The exclusion
   is kept in `check_retarget.py` `MANUAL_EXCLUDE`. Eval clips s108_573 and s110_3720 are kept, with
   `eval_notes`. M0d criterion (peak angle) ≠ M1 criterion (angle at episode end).
3. **vram_benchmark:** process-group SIGTERM → SIGKILL fallback, `finally` cleanup, parent-death signal.
4. **Free-phase positives** (hand_out_of_gap, free_posture, free_upright) are now gated on episode max
   door angle ≥ 60°. Penalties ungated.
5. **Critic obs +1:** `door_constraint_torque` (qfrc_constraint on the door dof / 20 N·m). Critic 356
   (counted, not run).
6. train.sh / play.sh print the interpreter.
Syntax-checked only (py_compile, bash -n). Untested at runtime: check_env, smoke training, VRAM
benchmark.

## 2026-12-12 — M1 runtime checks passed

After Sid's NVIDIA driver fix: `check_env --num-envs 64` all PASS (seal sign/value, sensors, `_pg`
metrics zero on mid-task envs, mid-task door/seal/hand placement, eval task, no NaN).
VRAM benchmark: 1024 envs 0.80 GB 1.34 s/iter; 2048 1.32 GB 2.00 s/iter; 4096 2.33 GB 3.61 s/iter
(15 iters each; GPU ≤ 66 °C). Smoke run via train.sh (4096 envs, 3 iters) OK; logs deleted.
Ready for M2 training.

## 2026-12-13 — M2-train-001 snapshot at iter 9414/10000 (run not finished)

From Sid's terminal log, training metrics with DR on (not an eval):
- success_pg 0.1421 / precontact_start 0.7027 = 0.202 of pre-contact episodes succeed. Gate (>= 0.05 by 10k) met.
- touched_pg 0.70, hooked_pg 0.70, seal_broken_pg 0.69, door_max_open_pg 0.68 (of 0.70): almost every pre-contact episode opens the door to >= 60 deg.
- fail_fell_after_open_pg 0.54: the dominant failure. This label counts ANY early termination after the door reached 60 deg,
  and ee_body_pos (clip-gated tracking deviation) is the top termination (21.1 per window vs fall_height 1.3, fall_orientation 0.9).
  So most of these are likely tracking-deviation cut-offs late in the clip, not real falls. Unverified; check in play/eval.
- Next lever to consider (not applied): relax or gate ee_body_pos once the door is open. Would be a logged config change.

## 2026-12-13 — M2-train-001 finished

Ended 02:07, last checkpoint model_9999.pt. Final log block not yet read; eval (M3) and playback pending.

## 2026-12-14 — First real eval (evals/, model_9999, 500 episodes, nominal, single seed)

- Held-out participants: 88/500 = 0.176 [0.145, 0.212]; only 2 of 11 clips succeed (each clip is 0% or 100%: nominal starts are deterministic).
  after_open failures 198: falls 46, ee_body_pos cut-offs 152 (none still upright at cut-off; tilt > 30 deg, door ~110 deg, 97–100% of clip).
- With training start noise: 75/500 = 0.150 [0.121, 0.184].
- Training clips: 124/500 = 0.248 [0.212, 0.288]; pull failures 16, after_open 360 (falls 12, ee_body_pos cut-offs 348).
- Conclusion: opening works; the post-open phase is the failure. ee_body_pos termination fires as the robot leans after opening,
  which also means the policy rarely experiences the free/retreat phase it is supposed to learn.
Results: evals/results/fridge/.

## 2026-12-14 — M2-train-002 config (Sid approved)

Change from M2-train-001: `terminations.ee_body_pos_off_after_open_deg: 60.0`. The ee_body_pos tracking-deviation
termination stops once the episode's max door angle reaches 60 deg; fall_height / fall_orientation unchanged.
Reason: eval showed post-open failures were mostly ee_body_pos cut-offs (348/500 on train clips), so the policy rarely
experienced the release/retreat phase. Code: `fridge/tasks/mdp.py` clip_bad_body_pos_z, `tasks/cfg/terminations.py`.
Resume from M2-train-001/model_9999.pt, 19000 iters (~20 h). Smoke resume (512 envs, 2 iters) ran clean.

## 2026-12-14 — M2-train-003 config (Sid approved "push it towards robust success"; launch after M2-train-002 ends)

Resume from M2-train-002's final checkpoint. Run-2 config saved by Claude at scratchpad fridge_run2.yaml; diff vs run 2:

- Rewards: free_upright 0.5 -> 2.0, free_posture 0.5 -> 1.0, fall -10 -> -50, hook_progress 4.0 -> 2.0,
  base_stability -0.05 -> -0.15. Tracking, door terms, success_bonus unchanged.
- Placement (pre-contact robot offset vs fridge+reference): offset_xy_m 0.02 -> 0.05, offset_yaw_deg 3 -> 6.
  Terminations are z-only, so the xy offset does not terminate.
- Actor obs noise (train only; cleared in nominal/play/eval): handle pos sigma 2 cm, rot6 sigma 0.035/element
  (~2 deg), door angle sigma 0.044 rad (~2.5 deg). Critic clean.
- DR: seal 0.7-1.3 -> 0.6-1.35, damping 0.5-2.0 -> 0.5-2.4, door mass 0.75-1.5 -> 0.75-1.75.
  Kept below held-out eval ranges (seal 1.4-1.6, damping 2.5-3.5).
- Obs/action dims unchanged (checkpoint-compatible).
- Note: eval `--start-dist train` now uses the wider offsets, so that condition is not comparable to run 2's.

Expect an initial success drop (harder task). Compare via eval (held-out nominal, train clips, noise sweep), not training curves.

## 2026-12-15 — Evals: M2-train-002 final (model_28998) and M2-train-003 final (model_47997)

500 eps, nominal unless noted, seed 20261213, single training seed. Full tables: s2/evals/results/fridge/report.md.

| ckpt | held-out (11 clips) | train clips |
|---|---|---|
| M2-train-001 model_9999 | 88/500 = 0.176 [0.145, 0.212] | 124/500 = 0.248 |
| M2-train-002 model_28998 | 274/500 = 0.548 [0.504, 0.591] | 410/500 = 0.820 |
| M2-train-003 model_47997 | 366/500 = 0.732 [0.692, 0.769] | 500/500 = 1.000 [0.992, 1.000] |

Run 3 held-out is all-or-nothing per clip (nominal eval is deterministic): 8/11 clips 100%, 3 clips 0%. Effective n = 11 clips; episode CIs overstate certainty.
Failing clips (all end by ee_body_pos, the reference-tracking termination, before the door opens):
- s110_5601: approach, terminated at 0.34 s every episode (failed in runs 1-3: likely a reference problem, not the policy).
- s108_573, s110_3720: hooked, seal never broken, terminated at ~3.8-4.0 s (failed in runs 2-3).
Two of three failing clips are subject s110.
Correction (2026-12-18): all three failing clips are from participant p21 (fridge/data/split.yaml); "s110" is a recording-sequence ID, not a subject. Two of the three (s110_3720, s110_5601) come from the same sequence, s110.

Run 3 held-out sweep: noise 1/2/5/10 cm -> 0.730/0.720/0.662/0.552; delay 20/60/100/200 ms -> 0.672/0.656/0.484/0.272;
freeze 0/500, zero 0/500 (policy depends on the object observations; not replaying);
seal 1.4-1.6 -> 0.630, damping 2.5-3.5 -> 0.722, both -> 0.644.

## 2026-12-16 — S1 student pipeline built, not trained

Depth student distilled from M2-train-003/model_47997.pt with DAgger. Code + checks only; no
training run, no student result. Details: walkthrough_detailed.md "S1"; speed: student_benchmark.md.

- Student obs: proprio + clip-only reference (171) + head depth 2×36×64 (camera backend, 0.05–3 m).
  No handle pose, door angle, contact forces, or fridge-placed reference terms; reference anchor
  orientation is re-anchored to the robot's start pose (`motion_anchor_ori_odom`), handle reference
  at nominal height.
- DAgger: beta 1 → 0 over 500 iterations, MSE to the clean teacher's mean action, 24 steps/iter,
  2 epochs × 4 minibatches, Adam 5e-4. Same env/DR/mid-task starts as the teacher's train task.
- Checks: no privileged terms; placement-invariance (student spread 5.4e-07 vs teacher anchor 0.180);
  teacher loader = runner policy (diff 0.0); DAgger smoke 3 iters + resume 2 iters at 64 envs (run dirs
  deleted); eval smoke 32 envs nominal + depth-zero with `--start-dist train`.
- Benchmark under a concurrent box-carry job (depressed): 256 envs camera 3609, raycast 3330, no depth
  4184 env steps/s.
- Next: Sid launches S1-train-001 (command in walkthrough.md). Evaluate with `--start-dist train`, nominal
  and `zero`, since the nominal held-out eval has no placement offset.

### S1 critic review and fixes (2026-12-16)
Critic: nothing blocking (leakage, DAgger alignment, depth, harness default paths traced/run).
Fixed before any run:
- DAgger mixing is per episode (teacher drives a whole episode with prob beta, resampled at reset),
  not per step: avoids 20 ms teacher/student switching. Residual: in teacher-driven episodes the
  student's last-action input is the teacher's action (E-dependent); fades with beta. Judge the
  student only after beta = 0 (iteration 500).
- Resume and eval assert the checkpoint's depth/reference cfg equals the live student.yaml, and resume
  asserts the same teacher checkpoint.
Noted, not changed: odometry term is noise-free in sim; fp16 depth storage for learning.
Re-smoke after fixes: 4 iterations at 32 envs, resume 1, eval adapter 32 envs: all ran.
