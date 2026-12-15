# Walkthrough

One entry per file: **What / How / Why / Check.** Keep in sync with the code.

All commands assume:

```bash
cd ~/projects25/src/boxcarry
export BC="env -u PYTHONPATH PYTHONPATH=$PWD:$HOME/projects25/src /home/sid/bheema_rl_env/bin/python"
```

`PYTHONPATH` carries the repo root (for `boxcarry`) and `~/projects25/src` (for
`pluto`), the same mechanism `pluto/mimic/train.sh` uses. Nothing is installed
into the env.

## Layout

```
boxcarry/
  tasks/
    __init__.py        registers Boxcarry-G1-Teacher / -Eval
    env_cfg.py         boxcarry_env_cfg(play, subset): composes the builders in cfg/;
                       re-exports TASK_YAML, task_yaml, motion_files, box_spec, gain_ranges,
                       BOX_CONTACT_SENSOR, LEG_JOINTS_RE, WAIST_JOINTS_RE, PLUTO_BUGGY_GAIN_TERMS
    cfg/               env-cfg builders, each fn(cfg, yaml dict, ...) mutating the tracking cfg
      common.py        TASK_YAML path, cached task_yaml(), BOX_CONTACT_SENSOR name
      scene.py         robot (identified G1 + delay), box entity (box_spec), action scale, contact sensor
      command.py       motion_files(subset), MultiClipMotionCommandCfg from YAML (play overrides)
      observations.py  actor / critic groups (term order = obs layout of the checkpoints)
      rewards.py       tracking weights/stds, then the box reward terms
      terminations.py  tracking thresholds, then the box-carry terminations
      metrics.py       Episode_Metrics/* terms
      events.py        DR: PLUTO leg + arm DR, per_joint_pd_gains, box mass/friction, upper-body friction
      curriculum.py    box-mass curriculum term (train subset)
    config/            boxcarry.yaml (task numbers), robot.yaml (arm gain model)
    robot.py           robot cfg: PLUTO identified legs + identified arm gains, action scale
    motion.py          MultiClipMotionCommand (box-anchored multi-clip reference, resets)
    mdp.py             box state helpers, observation and termination terms
    metrics.py         metric terms (m_*)
    curriculum.py      box_mass_curriculum term class
    dr.py              per_joint_pd_gains event
    links.py           link groups for contact
    rl_cfg.py          PPO runner cfg
  rewards/box_rewards.py  reward terms
  data/                DiPLO conversion (diplo.py, build_dataset.py, diplo.yaml, split.yaml)
  scripts/             train.py/.sh, play.py/.sh, drop_actor_obs.py, derive_arm_gain.py
    checks/            one-off checks and diagnostics (check_*, rollout_box_lost,
                       box_lost_reference_windows, render_reference)
    bench/             vram_benchmark.py, _bench_train.py
```

Sections below are ordered by milestone; the file path in each heading is the current one.

---

## `.gitignore`

- **What:** keeps logs, checkpoints (`*.pt`, `*.onnx`), videos, wandb, `__pycache__`
  and everything in `boxcarry/data/` except `.py`/`.yaml`/`.gitkeep` out of git.
- **Why:** DiPLO is ~6.5 GB with no stated licence (CLAUDE.md §4a); checkpoints are
  large and regenerable.
- **Check:** `git status --ignored` after a run; `logs/` must show as ignored.

## `boxcarry/scripts/derive_arm_gain.py` → `boxcarry/assets/arm_gain_scale.json`

- **What:** recomputes the per-joint arm actuator gain scale from PLUTO's raw arm
  chirps (`pluto/sysid/data/arm_chirp_{0,1}.pt` + `_meta.npz`, recorded 2026-09-28)
  and writes it to JSON. Read-only on PLUTO.
- **Why it exists:** PLUTO never saved the arm gains to a file. `results/gain_scale.npz`
  holds legs only; README/FINDINGS/memory give only the summary ("12 of 14 in
  0.92–1.06, left_wrist_roll 0.60 vs mirror 0.86"). So the numbers had to be
  regenerated from the recorded data, and the regeneration has to reproduce that
  summary before it is trusted.
- **How:** per joint, regress the robot's own `tau_est` (motor current × torque
  constant) on the commanded PD torque `kp·(q_des − q) − kd·q̇`. The slope is the
  fraction of commanded torque the actuator really delivers. Same signal and model
  as PLUTO's leg correction (`sysid/scripts/apply_gain_correction.py`). Two choices:
  - **Estimator: least squares through the origin**, mean of the two runs. Chosen
    **only because it reproduces PLUTO's documented arm summary** (left_wrist_roll
    0.598/0.617 → "0.60"; right_wrist_roll 0.856 → "0.86"; the other 12 span
    0.920–1.060 → "0.92–1.06"), not because it is shown to be more correct. PLUTO's
    leg code uses an affine fit (`np.polyfit(...,1)`, slope with intercept). The
    affine intercepts are 0.02–0.18 N·m in magnitude and their sign differs between
    left and right on shoulder_pitch, elbow and wrist_pitch (e.g. shoulder_pitch
    −0.18 L / +0.15 R, arm_chirp_0), i.e. a side-dependent offset that the
    through-origin fit folds into the slope. Both slopes are stored in the JSON;
    over the 13 installed joints they differ by at most 0.042 (left_elbow 1.060 vs
    1.018).
  - **Sample pairing (shift 0 vs shift 1) — OPEN DECISION FOR SID.**
    `pluto/sysid/scripts/excite_arms.py:288-321` records state k (q, dq, tau_est)
    *before* publishing command k, so state k was produced under command k−1.
    Installed values use shift 0 (state k vs command k), the same convention as
    PLUTO's leg gains. `--pair-shift 1` pairs state k with command k−1; both are
    always stored in the JSON (`shift0`, `shift1`). Shift 1 raises correlation on
    12 of 14 joints (it drops on both wrist rolls; left_wrist_roll 0.859 → 0.747)
    and moves slopes by up to 0.123: left_shoulder_yaw 0.954 → 1.078,
    left_wrist_roll 0.608 → 0.734, right_wrist_roll 0.856 → 0.943, left_wrist_yaw
    0.920 → 0.984, right_shoulder_yaw 0.981 → 1.040. With shift 1, left_wrist_roll
    is still gated and the credible range would be 0.943–1.078. Installed values
    were NOT changed (Sid's call). A reviewer found shift 2 worse; I did not re-run
    that.
  - **Credibility gate**, copied from `apply_gain_correction.py`: install the slope
    only if `corr ≥ 0.90` and `0.5 ≤ slope ≤ 1.2`; otherwise install 1.0.
- **left_wrist_roll decision:** its correlation is 0.853/0.866 (mean 0.859), below
  the 0.90 gate, while every other arm joint is ≥ 0.963. The PD-torque model does
  not explain its torque well enough to trust the slope (cause not investigated), so **nominal gain
  1.0 is installed** by PLUTO's own rule, not by a hand choice. The measurement is
  not discarded: its DR range is widened to **0.60–1.05** so training covers the
  possibility that 0.60 is real. Not chosen: installing 0.60 (a gain from a
  regression the project's own gate rejects), or copying the 0.86 mirror (no data
  says the two wrists match; the mirror is itself low).
- **Run-to-run agreement:** `pluto/mimic/README.md:133` says the two runs agree "to
  0.002". That is **not reproduced**: |run0 − run1| is max 0.0191 (left_wrist_yaw),
  median 0.0057 over all 14 joints, 0.0037 over the 13 credible ones.
- **Check:** `$BC -m boxcarry.scripts.derive_arm_gain`. Output must show installed
  pair shift 0, 13/14 credible, installed range 0.856..1.060, max run-to-run
  spread 0.0191, max estimator spread 0.0419, max |shift1−shift0| 0.1234, 12/14
  joints with higher corr at shift 1, left_wrist_roll gated. The script asserts
  both runs used identical hardware kp/kd. Verify the hardware Kp in the JSON
  (14.25 / 16.78) equals mjlab's nominal `STIFFNESS_5020/4010` — `check_robot.py`
  asserts this, so the gain multiplies the same quantity the robot used.

Installed values (from the JSON):

| joint | g | joint | g |
|---|---|---|---|
| left_shoulder_pitch | 0.972 | right_shoulder_pitch | 0.974 |
| left_shoulder_roll | 0.951 | right_shoulder_roll | 0.979 |
| left_shoulder_yaw | 0.954 | right_shoulder_yaw | 0.981 |
| left_elbow | 1.060 | right_elbow | 0.982 |
| left_wrist_roll | **1.000 (gated; measured 0.608, r 0.859)** | right_wrist_roll | 0.856 |
| left_wrist_pitch | 1.013 | right_wrist_pitch | 1.001 |
| left_wrist_yaw | 0.920 | right_wrist_yaw | 0.943 |

## `boxcarry/tasks/config/robot.yaml`

- **What:** the tunable part of the arm model: path to the gain JSON, the arm gain
  DR rule, and per-joint override ranges for gated joints.
- **Arm gain DR (decided 2026-12-06): covers both sample pairings.** Installed gains
  stay at shift 0. Per credible joint the multiplicative range about the installed
  gain is `[min(s0, s1)·0.95, max(s0, s1)·1.05] / installed`, where s0/s1 are the
  through-origin slopes at pair shift 0/1 in `arm_gain_scale.json`. So the range
  always contains 1.0 (shift 0) and s1/s0, with a 5 % margin beyond each end. This
  closes the gap the M1 entry flagged: the shift-0 vs shift-1 difference (up to
  0.123 on left_shoulder_yaw) is now inside the randomised range instead of outside
  it. Resulting multipliers (printed by `check_dr_scope.py`): widest
  left_shoulder_yaw 0.950–1.186, right_wrist_roll 0.950–1.156, left_wrist_yaw
  0.950–1.122; narrowest right_elbow 0.948–1.050.
  (Superseded: M1 used a flat 0.95–1.05 for every credible joint.)
- **left_wrist_roll: 0.60–1.05** (gated, unchanged; see above).
- **Wired in M3** through `boxcarry/tasks/dr.py:per_joint_pd_gains` (not
  `dr.pd_gains`, see "PLUTO DR scope" below).

## `boxcarry/tasks/robot.py`

- **What:** `get_boxcarry_robot_cfg()` — PLUTO's identified G1 with the arm
  actuators replaced by per-joint identified-gain actuators. Plus
  `boxcarry_action_scale()`, `arm_gain_scale()`, `arm_gain_dr_ranges()`.
- **How:** calls `pluto.mjlab_g1.g1_identified.get_g1_identified_robot_cfg()`,
  removes the two upstream arm groups (`G1_ACTUATOR_5020`: shoulders, elbow,
  wrist_roll; `G1_ACTUATOR_4010`: wrist pitch/yaw — asserted to be found exactly
  once each), and adds 14 single-joint `BuiltinPositionActuatorCfg`s built with
  `dataclasses.replace(base, stiffness=base.stiffness*g, damping=base.damping*g)`.
  That is exactly the form of PLUTO's `_leg_actuators` (`stiffness=p["stiff"]*g`,
  `damping=p["kd"]*g`): both Kp and Kd scale, because the measured shortfall is on
  the total delivered PD torque. Armature, frictionloss, effort limit come
  unchanged from the upstream group — armature/damping are not identifiable for the
  arms, and breakaway friction must not be installed as `frictionloss`
  (PLUTO's sysID notes report that installing breakaway as frictionloss made the
  arm model worse; no file in the repo reproduces that, so it is unverified here).
  Action scale is `0.25·effort/stiffness` per actuator, same formula as PLUTO's
  `identified_action_scale()`, recomputed from this cfg so arm scales become
  `pluto_scale / g`.
- **Why:** CLAUDE.md §2 — wrap PLUTO, do not edit it; wire in the arm sysID.
  No delay here: PLUTO-mimic adds delay at task level (`_delay_every_actuator`),
  and M3 will do the same.
- **Limits worth saying out loud:** the waist is still nominal. Only the legs and
  now the arm *gain* are hardware-identified; arm armature/damping/friction are
  motor spec / XML default.
- **Check:** `check_robot.py` below.

## `boxcarry/scripts/checks/check_robot.py`

- **What:** builds and compiles both our robot and PLUTO's identified robot and
  asserts:
  1. 29 non-free joints, and entity joint order == the joint order of
     `~/mjlab/.../unitree_g1/xmls/g1.xml` compiled directly by MuJoCo.
  2. Each actuator drives the joint of the same name.
  3. Arms: compiled `gainprm[0] == nominal·g`, `biasprm[1:3] == (−nominal_kp·g, −nominal_kd·g)`;
     also equal to PLUTO's compiled (nominal) arm kp/kd × g — an independent route
     to the same number; forcerange, armature, frictionloss, dof damping identical
     to PLUTO's.
  4. Hardware chirp Kp/Kd in the JSON == mjlab nominal stiffness/damping.
  5. All 15 leg + waist actuators: every compiled field identical to PLUTO's.
  6. Action scale: legs/waist == PLUTO's, arms == PLUTO's / g.
  7. DR ranges bracket 1.0; the only gated joint is left_wrist_roll at 1.0.
- **Check:** `$BC -m boxcarry.scripts.checks.check_robot` → ends `ALL CHECKS PASSED`
  (passed 2026-12-05). To convince yourself it can fail: change one gain in the
  JSON by hand and rerun — check 3 fails on the PLUTO×g comparison.

## `boxcarry/scripts/checks/check_pluto_dr_scope.py`

- **What:** builds PLUTO's `Pluto-Mimic-Dance17-G1-DR` env and prints, per actuator,
  the min/max kp and kd multiplier actually sampled by startup DR, against the range
  PLUTO intended for that joint group.
- **Why:** reading `mjlab/envs/mdp/dr/actuator.py:pd_gains` showed it selects
  actuators via `asset_cfg.actuator_ids`, and `SceneEntityCfg(joint_names=...)` does
  not set `actuator_ids` (it stays `slice(None)` = all actuators). PLUTO's three
  gain terms (`actuator_gain` legs ±5 %, `arm_actuator_gain` 0.92–1.06,
  `waist_actuator_gain` 0.75–1.25) therefore each overwrite **all 29** actuators
  from the default, and the last one wins.
- **Measured 2026-12-05 (256 envs):** every one of the 29 actuators has kp and kd
  sampled over ≈0.75–1.25; 26/29 are outside their intended range (only the waist
  is right). This is a PLUTO bug, not fixed here (PLUTO is read-only for this
  project). It does mean the benchmark/smoke task trains with ±25 % gain DR on
  legs and arms. Consequence for M3: arm/leg gain DR must use an event term that
  maps joint names → ctrl ids itself (passing `actuator_names` does not help
  either: `pd_gains` indexes the per-cfg actuator list with ctrl-level indices).
- **Check:** `$BC -m boxcarry.scripts.checks.check_pluto_dr_scope` → last line
  `actuators outside intended kp range: 26/29`.

## `boxcarry/scripts/bench/_bench_train.py`

- **M3 change:** also imports `boxcarry.tasks`, so `--task Boxcarry-G1-Teacher` resolves.
  Pluto tasks are untouched.
- **What:** `python -m pluto.mimic.train` plus an `atexit` hook that writes
  `torch.cuda.max_memory_allocated/reserved` to the path in
  `BOXCARRY_TORCH_PEAK_OUT`.
- **Why:** the torch number has to come from inside the training process; the task,
  runner and env are untouched (import `pluto.mimic`, call mjlab's `main`, exactly as
  `pluto/mimic/train.py`).
- **Check:** after a benchmark, `logs/vram_bench/<stamp>/n<N>/torch_peak.json` exists.

## `boxcarry/scripts/bench/vram_benchmark.py`

- **M3 change:** `--section M3` writes between `<!-- BEGIN/END GENERATED M3 -->` so the
  M1 table stays. Default sizes unchanged; M3 ran `--task Boxcarry-G1-Teacher --sizes
  1024 2048 4096 --iters 50`.
- **What:** for each num_envs, launches `_bench_train` in a **new process**, polls
  `nvidia-smi` for the process tree's GPU memory every ~0.1 s, records exit code,
  OOM (regex over the log), last logged iteration, wall time, torch peaks. If
  per-process memory is never readable, the decision peak falls back to device
  total minus the pre-launch baseline (`peak_source`); a size with peak 0 never
  passes and the script asserts at the end. Writes
  `logs/vram_bench/<stamp>/results.json` and regenerates the table between the
  markers in `docs/vram_benchmark.md`.
- **Why nvidia-smi:** MuJoCo Warp allocates through warp's own CUDA allocator, which
  `torch.cuda.max_memory_allocated` never sees. The process-level number is what
  can OOM the card. Both are recorded so the gap is visible.
- **Why separate processes:** CUDA memory is not returned to the device inside a
  process (torch caching, warp pools), so sizes run in one process would inherit
  the previous peak.
- **Check:** compare the doc table against `results.json` and the per-size
  `stdout.log` (`Learning iteration 49/50` should be present for a completed size).

## `boxcarry/__init__.py`, `rewards/__init__.py`, `analysis/__init__.py`, `scripts/__init__.py`, `scripts/checks/__init__.py`, `scripts/bench/__init__.py`, `tasks/cfg/__init__.py`, `data/__init__.py`, `data/.gitkeep`

- Empty package markers / placeholder for the M2–M4 layout in CLAUDE.md §10.
  (`tasks/__init__.py` is no longer empty: see the M3 section.)

## `docs/experiment_log.md`, `docs/vram_benchmark.md`, `docs/results.md`

- Run log (one entry per run ID), the benchmark write-up, and the results file
  (empty until M4 — no results exist yet).

---

# M2 — DiPLO data pipeline

Order of operations: `hf download Atarilab/diplo-dataset --repo-type dataset --local-dir
boxcarry/data/diplo` → `$BC -m boxcarry.data.build_dataset` → `boxcarry/data/motions/*.npz`
(gitignored), `boxcarry/data/split.yaml` (committed), `docs/data_report.md` (generated).

## What the dataset turned out to be (read 2026-12-06)

- 232 dirs, fps 50 everywhere, joint/body order = card = entity order (index maps are
  the identity, asserted). 29 original clips: sub3 8, sub7 5, sub10 13, sub12 1, sub16 2.
- `assets/` holds **only three mp4s**, no box model. `conversion_meta.json` has no box size
  or mass. The paper (arXiv 2610.24847, HTML read 2026-12-06) gives neither.
- `conversion_meta.json` per dir: `cost`, `dof_rmse` (per SBTO solve, same order as the
  batch axis — asserted by recomputing dof RMSE vs kinematic, < 1e-4), `kept` = all,
  `transition_frames [75, 75, 25]`. Clip layout: 75 unsimulated head interpolation,
  simulated motion, 75 unsimulated tail interpolation. In the SBTO files the box is
  frozen through the head and starts settling at frame ~75 (simulation start).
- **D4 rotation variants are duplicates.** For every kept clip, the converted robot and
  box-position arrays of `rot90/180/270` are bit-identical to the identity's (max diff
  0.0); only the box orientation label differs. Mirror variants are genuinely different
  (mirrored motion). So training has 14 distinct clips × 2 (mirror) distinct robot
  trajectories, each repeated 4× with a different box-yaw label. Sampling is uniform over
  dirs, so each distinct trajectory is equally weighted; the duplication is harmless but
  the "112 clips" headline overstates diversity. Table in `docs/data_report.md`.

## Box geometry (inferred — not given by DiPLO)

- **Half extents (0.168, 0.168, 0.170) m, box primitive, body frame = DiPLO object frame.**
- Height: in every SBTO solve the box comes to rest at z = 0.1698 with tilt 0.00°, so
  DiPLO's simulated box is an upright primitive with half-height ≈ 0.170 (MuJoCo soft
  contact sinks ~0.2 mm). In our env the resting box settles at 0.1699 (measured,
  M3 env test).
- Footprint: OmniRetarget's `models/largebox/largebox.obj` (the OMOMO scan; downloaded to
  `boxcarry/data/omniretarget_largebox/`, MIT per that dataset card) has oriented bounding
  box 0.335 × 0.338 × 0.360 m. Its axes are tilted ~9° and yawed ~26° relative to the mesh
  frame, and placed at DiPLO's object poses the mesh sits 2.7 cm into the floor, so DiPLO
  did not simulate that mesh. Footprint 0.168 = half the OBB footprint. Supporting: the
  SBTO hand-contact points cluster on the object-frame face directions and avoid the 45°
  corners (faces are aligned with the object frame); square footprint is what the D4
  symmetry assumes.
- **Tried and rejected:** fitting the footprint from SBTO hand contacts with our hand
  capsules (median penetration was ≥ 17 mm for every half-width 0.15–0.19, i.e. the hand
  models differ, see below); fitting from tilted-box floor corners (no clean optimum).
- **Open:** with this box, SBTO box–floor penetration in the simulated segment has median
  1.4 cm per clip (max over frames). A smaller or rounded footprint in DiPLO's sim would
  explain it. Not resolved.
- **Mass:** no source gives it (OmniRetarget URDF says 0.1 kg — a placeholder). Nominal
  3.0 kg is CLAUDE.md §1's spec value; randomised 1.5–4.5 kg.

## Hand model mismatch (important for reading every number)

mjlab's `g1.xml` hand collision is a capsule on `wrist_yaw_link` reaching 0.11 m (+r 0.035)
past the wrist. In DiPLO's SBTO solves our hand capsules sit up to ~13 cm inside the box
while the wrist bodies sit at the surface. OmniRetarget ships `g1_29dof_spherehand.urdf`,
so DiPLO very likely used different hand collision geometry. Consequences:
- Hand-capsule depth is not a clip-quality signal; the filter uses the depth of the
  `wrist_yaw_link` **origin** (the tracked point) inside the box instead.
- When tracking these references our hands will press into the box (target inside it).
  That produces squeeze force, which may help grasping, but the reference is not exactly
  feasible for this hand.

## `boxcarry/data/diplo.yaml`

- **What:** every data-pipeline parameter: paths, reference choice, box extents, segment
  lengths, filter thresholds, contact-measurement parameters, held-out subject.
- **Why these thresholds:** set before the first run from physical meaning — 5 cm non-hand
  penetration (a limb visibly inside the box), 3 cm hand-origin depth, 2 cm floor
  penetration (robot or box), 0.05 rad joint-limit violation.
- **Revision after the first full run (logged in the report):** hand/wrist capsules were
  removed from the robot–floor check (the left hand capsule hits the floor during pickup in
  several clips — same mismatch as above). First run: 112 kept / 120 dropped (88 for floor);
  after: 128 / 104. Thresholds unchanged.

## `boxcarry/data/diplo.py`

- **What:** DiPLO names (`DIPLO_JOINTS`, `DIPLO_BODIES` typed from the card), dir-name
  parsing, `index_maps` (fails on any set mismatch), `add_box` (box primitive), and
  `replay_model()` (identified robot via `get_boxcarry_robot_cfg` + floor + box, CPU).
- **Check:** `index_maps` raises on mismatch; `build_dataset` prints `order maps identity:
  True`; `MultiClipMotionCommand.__init__` asserts entity joint/body order == DiPLO again.

## `boxcarry/data/build_dataset.py`

- **What / how:**
  1. asserts dirs == meta motions, fps == 50 (meta and every file), transition frames ==
     yaml, meta cost/dof_rmse aligned with the SBTO batch index;
  2. reference per dir = **lowest-cost SBTO solve**;
  3. kinematic replay in MuJoCo CPU (`mj_kinematics` + `mj_geomDistance` per robot
     collision geom vs box and vs floor, box vs floor, hand-origin depth, joint-limit
     excess), per segment head / body / tail;
  4. drop a dir if any threshold is exceeded **in the simulated (body) segment**;
  5. split by subject; 6. convert kept dirs: chosen solve, frames [75, T−75) only, entity
     order, dataset velocities, plus `box_clearance` (per-frame min robot-geom–box signed
     distance, used by the reset); 7. write `split.yaml`, `replay_stats.json`, report.
- **Why SBTO min-cost, not kinematic:** SBTO is simulated (box supported, contacts
  resolved), the kinematic reference is not. Measured on the 29 originals (median over
  clips of the per-clip max, simulated segment): non-hand box penetration 0.030 m
  kinematic vs 0.020 m SBTO; fraction of carry frames with ≥2 non-hand links 0.135 vs 0.366.
  SBTO is worse on floor penetration (0.0023 vs 0.0128 m, feet, mostly at the first
  simulated frames) and box–floor (0.004 vs 0.014 m). Lowest cost was not compared
  against other solves of the same tube (open).
- **Why trim the transitions:** they are not simulated (card) and the replay shows 3–4 cm
  floor/box penetration there in several clips. Consequence: there is no unsimulated
  "approach from standing" segment; clips start at the pre-grasp pose (clearance ~3 cm).
- **Velocities:** dataset velocities kept (simulator instantaneous values; angular velocity
  is world frame, as the card says — checked against finite differences: world 6–13 %,
  local 46–55 % error). Relative error vs central differences is in the report.
- **Check:** `$BC -m boxcarry.data.build_dataset` (≈1–3 min) → `kept 128 dropped 104; train
  112 eval 16`. Every number in `docs/data_report.md` regenerates.

## `boxcarry/data/split.yaml` (committed, generated)

- Train: 112 dirs (14 originals × 8 variants; subjects sub3, sub10, sub12). Eval: 16 dirs
  (sub7_largebox_045, _046 × 8). Also `sbto_index` per dir and every dropped dir with its
  reasons. sub16 has no kept clip.
- **Why sub7:** sub16 (2 clips) has 0 kept, sub12 has 1. sub7 is the only subject other than
  the two large ones with ≥2 kept clips. Holding out sub10 (10 kept) leaves too little to
  train on; holding out sub3 (3 kept) removes the clips with the most non-hand contact.
  Held out: 2 of 16 kept originals (12.5 %). Two clips is a small eval set — flag for M4.

## `docs/data_report.md` (generated)

- Every dir kept/dropped with reasons and per-segment numbers; split table; non-hand contact
  distribution; SBTO-vs-kinematic table; D4 duplicate table; velocity consistency.

---

# M3 — task

## `boxcarry/tasks/links.py`

- **Hand links:** `left/right_wrist_yaw_link` (rubber hand capsule) **and**
  `left/right_wrist_pitch_link` (wrist capsule, 2.5 cm past the wrist joint). `wrist_roll_link`
  has no collision geom in `g1.xml`, so it never contacts anything.
- **Non-hand links (12):** pelvis, L/R hip_roll, hip_yaw (thigh), knee (shin), torso_link
  (incl. head sphere), L/R shoulder_yaw (upper arm), L/R elbow (forearm).
- **Excluded:** feet (`ankle_roll`), a foot on the box is not a bear-hug.
- **Why wrist_pitch counts as hand:** a hand grasp routinely touches the wrist capsule;
  counting it as non-hand would inflate the whole-body metric. Conservative choice.
- `check_links` asserts HAND ∪ NONHAND ∪ FEET == every body with a collision geom (18).
- `CONTACT_OBS_BODIES` (9): torso, upper arms, forearms, wrists, hands — contact-force obs.
- `LEFT_ARM_GRIP_BODIES` / `RIGHT_ARM_GRIP_BODIES` (4 each): shoulder_yaw, elbow,
  wrist_pitch, wrist_yaw of one side — the `grip` reward's sides. Asserted ⊂ contact-obs set.

## `boxcarry/tasks/config/boxcarry.yaml`

- **What:** every task number: clip subset, episode length, default num_envs, reset
  distribution, box mass/friction/contact thresholds, DR, reward weights, terminations,
  contact buffer sizes. Copied verbatim into each run's `params/` by `scripts/train.py`.
- Initial weights are logged as the baseline in `docs/experiment_log.md` (M3 entry).

## `boxcarry/tasks/robot.py` (M3 change)

- `arm_gain_dr_ranges()` implements the 2026-12-06 rule (cover shift 0 and 1, ±5 %).

## `boxcarry/tasks/dr.py` — `per_joint_pd_gains`

- **What:** startup event; for every robot ctrl id, finds the joint it drives from the
  compiled model (`actuator_trnid`), looks up that joint's (lo, hi) by regex (exactly one
  match required), samples kp and kd multipliers independently, writes
  `gainprm[0]`, `biasprm[1]` (×kp) and `biasprm[2]` (×kd) from the defaults.
- **Why:** mjlab 1.3 `dr.pd_gains` ignores `joint_names` (selects all actuators; last term
  wins) and crashes with `actuator_names`. Ranges: legs 0.95–1.05, waist 0.75–1.25 (both
  asserted equal to PLUTO's function defaults), arms per joint from robot.yaml.
- **Check:** `check_dr_scope.py`.

## `boxcarry/tasks/motion.py` — `MultiClipMotionCommand`

- **What:** subclass of mjlab's `MotionCommand` (so all tracking rewards/obs/terminations
  work unchanged) holding all clips concatenated on the GPU; each env has (clip, frame) and
  a rigid transform E (yaw quat + translation incl. env origin). Every reference property
  (`body_pos_w`, `anchor_*`, velocities, `box_ref_*`) is E applied to the stored clip.
- **Start frames (B3, decided by Sid 2026-12-06: pre-grasp starts):** each clip has a
  pre-grasp window [lo, hi] = frames before the reference's first robot–box contact
  (`box_clearance` ≤ 0.02 m) with the box at rest (z < 0.17 + 0.02 m), and ending ≥ 50
  frames before the clip end; computed in `_pregrasp_windows` at load. Start = lo with
  p = 0.25, else uniform in [lo, hi]. Mid-carry / in-contact starts no longer happen.
- **Clips without a window:** 6 of 14 train originals (48 of 112 dirs: sub10 036, 038,
  085, 089; sub3 005, 016) are already in contact at the first frame of the simulated
  segment (the 75-frame head trim removes any approach; the trimmed head itself starts
  with limbs inside the box: raw frame-0 clearance −5.2 to −0.3 cm for all 6). With
  `drop_clips_without_pregrasp: true` they are loaded but never sampled; with `false` the
  loader raises. Training therefore uses **8 originals (64 dirs)**. Windows of the rest:
  033 [0,6], 034 [0,8], 082 [0,6], 083 [1,19], 084 [0,8], 088 [0,27], sub12 077 [0,20],
  sub3 003 [0,3] (frames of 215–422). Eval: sub7 045 [0,2], 046 [0,30]. So "pre-grasp"
  is 0.06–0.56 s before contact; the approach is mostly the away shift.
- **Reset:** box offset and placement as follows.
  Box offset = (dx, dy ∈ ±0.10 m, dyaw ∈ ±15°) **scaled down to fit** `box_clearance(t0) −
  0.02 m` (so the box is not spawned inside the robot), plus an **away** shift U(0, 0.15) m
  along the reference pelvis→box horizontal direction when the box is resting and
  untouched at t0 (now every start). Box spawned at E·ref_box(t0); robot at ref_robot(t0)
  plus root **velocity** noise only, **not** offset — so the robot must close the gap to the box-anchored
  reference. No wrap-around: the clip end is `motion_end` (time_out).
- **Reset noise on coupled starts (fix B2, 2026-12-06):** when the box is touched at t0
  (clearance ≤ 0.02 m) or off the floor (z ≥ rest + 0.02 m), the root pose noise (±5 cm xy,
  ±1 cm z, ±0.1 roll/pitch, ±0.2 yaw) is applied as one rigid motion of robot **and box**
  about the reference pelvis, the root velocity noise likewise (box gets dv + dω × r, and
  both reference velocities are rotated by the same noise rotation), and per-joint noise
  (±0.1 rad) is **off**. Before, only the robot was perturbed, so arms spawned inside the
  box. Logged as `Metrics/motion/reset_coupled` (fraction of coupled resets).
  Chosen over "zero noise on coupled starts" to keep root-state robustness there.
- **Reset pose/joint noise off (B3, 2026-12-06):** with pre-grasp starts, mjlab's root
  pose noise and ±0.1 rad joint noise put arms inside the box (windows have 2–8 cm
  clearance): one reference-action step after reset, robot–box force > 1 N on 13.57 %
  of resets (p99 377 N, max 1006 N); pose noise off 8.94 %; joint noise off 13.48 %;
  both off 0 %; velocity noise only 0.05 % (2048 envs each). So `pose_range: {}` and
  `joint_position_range: [0, 0]`; velocity noise kept. This removes initial-pose
  robustness the tracking task had; the box offset is now the only pose perturbation.
- **B2 path:** kept; with pre-grasp starts `reset_coupled` is 0 (check_reset: 0/2048).
- **Why the away shift (added after a measurement):** the clearance at the start of the
  simulated segment is ~3 cm, so the scaled (dx, dy, dyaw) offset alone averaged
  ~0.5 cm (`box_offset_scale` mean 0.074 in a 3-iteration plumbing run). The away shift
  is what makes box perception necessary at clip starts.
- **Measured after B3** (`check_reset.py`, 2048 envs, one zero-action step,
  `logs/check_reset.log`): 64/112 clips have a window; coupled resets 0/2048; away shift on
  100 % of resets (mean 0.075 m, max 0.150); total xy offset mean 0.0799 m, p90 0.1413;
  clearance scale mean 0.306; summed robot–box force after step 1: median 0, p90 0,
  p99 0, max 203 N, > 1 N on 0.15 % of resets; |box − ref box| after reset median 1.2 mm,
  max 10.6 mm.
- **Superseded measurement** (before B3, after fix B2): away shift on 19.5 % of resets (mean 0.073 m); clearance scale
  mean 0.075; robot–box contact > 1 N after the first step 8.7 % with away shift vs
  79.3 % without (most of those start mid-carry, in contact by design); |box − ref box|
  right after reset median 53 mm, max 173 mm — the box now moves rigidly with the
  robot's root noise on coupled starts (before B2: median 3.0 mm, max 39 mm).
  First-step robot–box force on lifted starts (critic `rsi.py`, 1024 envs,
  `logs/fix_b1b2/`): median / p90 / max 52 / 620 / 22912 N before B2, 30 / 75 / 528 N
  after; with all reset noise off 31 / 81 / 503 N.
- **Limits:** offsets other than "away" are mostly scaled to near zero; mid-carry starts
  have essentially no box offset. Logged per episode as `Metrics/motion/box_offset_*`.

## `boxcarry/tasks/mdp.py`

- **Observations:** `box_pose_b` (box pos + 6D rot in pelvis frame; the single term M4
  freezes/zeroes), `motion_box_pose_b` (reference box in reference anchor frame —
  reference data, not privileged), `box_contact_forces_b` (net box contact force per
  `CONTACT_OBS_BODIES` body, pelvis frame, /100 N, clipped ±5), `box_vel_b` (critic only).
- **Terminations:** `motion_end` (time_out), `fall_height` (pelvis z < 0.35 m),
  `fall_orientation` (angle between robot and **reference** pelvis gravity directions
  > 1.0 rad, or absolute pelvis projected gravity z > 0.2 ≈ 101.5° tilt as a backstop),
  `box_lost` (|box − ref| > 0.75 m; 0.5 m until M3-train-001, see Option B below),
  `box_dropped` (box lifted > 0.10 m **at some step earlier in this episode** (latched,
  B3), ref box lifted > 0.10 m, and z_ref − z_box > 0.20 m; a box never lifted ends via
  `box_lost` or `motion_end` instead, so "couldn't lift" is not labelled "dropped"). The tracking task's
  own `anchor_pos`, `anchor_ori`, `ee_body_pos`, `time_out` stay.
- **Why reference-relative tilt (fix B1, 2026-12-06):** the first version terminated at
  absolute pelvis projected gravity z > −0.3 (~73°). DiPLO's pelvis pitches up to 84°
  in pickup (reference max −0.104 on train; 80/112 train clips exceed −0.3; eval max
  −0.311), so the reference itself was terminated: teleporting the robot onto the
  reference ended 175/512 episodes by `fall_orientation` (critic rollout). After the fix
  the same rollout gives 0. The 0.2 backstop is 0.30 above the reference maximum.
- **Metrics** (now in `boxcarry/tasks/metrics.py`; every step, episode mean → `Episode_Metrics/…`):
  `nonhand_links_in_contact` (count of non-hand links with net box force > 1 N),
  `box_lifted`, `nonhand_links_x_lifted`, `multi_link_x_lifted`, `box_pos_error`,
  `success` (last value). Mean non-hand links *during lift* =
  `nonhand_links_x_lifted / box_lifted`.

## `boxcarry/rewards/box_rewards.py`

| term | value | weight |
|---|---|---|
| tracking (6 terms, action rate, joint limit, self-collision) | mjlab tracking, unchanged | as mjlab, root_pos 1.0 as PLUTO |
| `box_height_progress` | d/dt of −\|z_box − z_ref\|, clipped ±1 m/s, 0 on first step | 2.0 → **0** (Option B; raw value is the metric `box_height_progress`) |
| `box_height` (Option B) | ref box lifted × exp(−\|z_low − z_low,ref\| / 0.15); z_low = lowest box corner height | 3.0 |
| `squeeze` (Option B) | ref grasp phase × tanh(c_L/20) × tanh(c_R/20) × exp(−(e_xy/0.10)²) × exp(−(tilt/0.5)²), not lift-gated; c = inward horizontal force along the pelvis lateral axis (G1 fix + fix #2) | 1.0 |
| `box_target_distance` | exp(−\|p_box − p_ref\|² / 0.15²) | 1.0 |
| `multi_link_contact` | 1 if ≥ 2 non-hand links in contact **and box lifted** | 0.5 |
| `base_stability` | \|ω_xy pelvis\|² + \|g_xy − g_xy,ref\|² | −0.05 |
| `energy` | Σ\|τ·q̇\| (qfrc_actuator) | −2e-4 |
| `grip` | **box off floor** × tanh(c_L / 20 N) × tanh(c_R / 20 N); c_L, c_R = `bilateral_compression` of each side's summed shoulder_yaw, elbow, wrist_pitch, wrist_yaw box forces along the pelvis lateral axis (G1 fix + fix #2, 2026-12-07; was box lifted × tanh(‖F_L‖/20) × tanh(‖F_R‖/20)) | 1.0 |
| `success_bonus` | 1 **once per episode**, on the step the box has first been lifted and within 0.15 m of the reference for 1 s | 20 |
| `fall` | `fall_height` or `fall_orientation` fired (so gated on the same reference-relative tilt) | −10 |

- **Interpretation choices (flag for Sid):** "carry height"/"carry target" = the reference
  box pose at the current frame (DiPLO clips pick up, carry and put down; a fixed carry
  height would reward never putting the box down as the reference does). The contact bonus
  is gated on the box being lifted so leaning on a box on the floor does not pay. Base
  tilt is penalised relative to the reference pelvis tilt (the reference bends to pick up).
  `success` latches once per episode.
- **Why `grip` (B3, decided by Sid 2026-12-06):** pre-grasp starts mean perfect
  kinematic tracking does not hold the box (teleport rollout: box_lost / box_dropped end
  75 % of episodes), and no term paid for *holding*. `grip` pays for squeezing the box
  from both sides while it is off the floor, independent of the reference's hand poses.
  Product of sides → one-arm contact pays ~0. tanh caps it: with 20 N on both sides 0.58,
  with 40 N on both sides 0.93, so pressing harder than ~2× the scale buys nothing (energy penalises it).
  20 N ≈ mg / (2μ) for 3 kg and μ ≈ 0.7. Torso is excluded (it is in
  `multi_link_contact`). Net force (normal + friction) from the contact sensor, not
  normal force alone. Since the G1 fix only its opposing horizontal part counts (see
  `bilateral_compression` in the Option B section). A box-velocity-relative-to-torso term was considered and not
  added: `box_target_distance` and `box_dropped` already penalise slip, and one new term
  is easier to read.
- **Weights are first guesses**, not tuned. Contact-bonus 0.5/step vs tracking ~6/step.

## `boxcarry/tasks/env_cfg.py`, `boxcarry/tasks/cfg/`

- **Structure:** `env_cfg.py` reads the YAML once and calls, in order: `cfg/scene.set_scene`,
  `cfg/command.set_motion_command`, `cfg/scene.add_box_contact_sensor`,
  `cfg/observations.set_observations`, `cfg/rewards.set_rewards`,
  `cfg/terminations.set_terminations`, `cfg/metrics.set_metrics`, then (training cfg only)
  `cfg/events.add_events` and, on the train subset, `cfg/curriculum.set_mass_curriculum`;
  finally sim buffers, episode length and num_envs. The call order fixes the insertion
  order of every term dict; observation term order is the checkpoint's input layout.
  `drop_actor_obs.py` patches `env_cfg.task_yaml`, which works because the composer calls
  that module-level name and passes the dict down.
- **What:** `boxcarry_env_cfg(play, subset)`: mjlab `unitree_g1_flat_tracking_env_cfg(
  has_state_estimation=False)` (as PLUTO mimic) → robot `get_boxcarry_robot_cfg()` with
  `_delay_every_actuator(…, 0, 4)` (imported from pluto/mimic) + box entity; identified
  action scale; multi-clip command; box contact sensor (primaries = 16 upper/non-hand
  bodies, secondary = box, netforce); obs, rewards, terminations, metrics; DR.
- **DR:** calls PLUTO's `add_identified_randomisation` + `add_arm_randomisation`
  unchanged, **deletes their three `dr.pd_gains` terms** (asserted to be `dr.pd_gains`),
  adds `per_joint_pd_gains`, box mass (`pseudo_inertia`, alpha = ½·ln(m/m0), so mass and
  inertia scale together), box friction 0.4–1.0, upper-body geom friction 0.4–1.0 (MuJoCo
  takes the max of the two geoms' friction, so the box range alone would be masked by the
  robot's 1.0), foot friction 0.3–1.2 (mjlab tracking). All at startup, except box mass on
  the train subset, which is a **reset** event driven by the mass curriculum (Option B below);
  the eval subset keeps startup sampling over `mass_range_kg`. Pushes, encoder
  bias and torso CoM DR from mjlab tracking stay.
- **Delay unit (measured):** mjlab's `delay_*_lag` counts **physics** steps (5 ms), not
  policy steps. `check_dr_scope.py` shows a fixed lag of 4 arrives within the next policy
  step. So 0–4 = **0–20 ms**, not the 80 ms written in `pluto/mimic/env_cfgs.py`. Kept at
  0–4 as decided; PLUTO's comment (and possibly its deployment assumption) is wrong.
  **Decision (Sid, 2026-12-06): keep 0–4 lags (0–20 ms), knowing hardware lag is
  60–80 ms.**
- Contact buffers: nconmax 64, njmax 400 (tracking default 35/250, raised for box contacts).

## `boxcarry/tasks/rl_cfg.py`, `boxcarry/tasks/__init__.py`

- PLUTO mimic PPO unchanged except experiment `boxcarry_g1_teacher`, logger tensorboard,
  save every 500. Runner: `MjlabOnPolicyRunner` (not the tracking runner: its ONNX export
  bakes in one motion file). Tasks: `Boxcarry-G1-Teacher` (train split),
  `Boxcarry-G1-Teacher-Eval` (held-out split, same cfg).

## `boxcarry/scripts/train.py`, `boxcarry/scripts/train.sh`

- `train.py` = mjlab's train with boxcarry registered; also copies `boxcarry.yaml`,
  `robot.yaml`, `split.yaml` into `<run>/params/` next to mjlab's resolved `env.yaml` /
  `agent.yaml` (confirmed present in M3-smoke-001).
- `train.sh` = launcher with `--run-id` (required), `--task`, `--num-envs`, `--seed`,
  `--max-iters`, `--wandb`, `--video`, `--video-every-iters N`, `--resume <ckpt>`. Logs to
  `logs/rsl_rl/boxcarry_g1_teacher/`.
- `--video [--video-every-iters N]` (default N = 5000): mjlab's `--video-interval` is in env
  steps: `VideoRecorder` starts a 400-frame clip when `step_count % interval == 0`, and
  `step_count` is the wrapper's own counter, +1 per vectorized `env.step`, starting at 0 in each
  process (not `common_step_counter`, not restored on resume). rsl_rl does `num_steps_per_env`
  env steps per iteration, so interval = N × num_steps_per_env, read from the task's agent cfg
  (24) by a python call in train.sh (an `--agent.num-steps-per-env` override in the extra args
  is rejected). Clips: `videos/train/rl-video-step-<step_count>.mp4`; step k is iteration
  start_iter + k / 24. With `--max-iters 5000` the counter runs 0 .. 119999, so a 5000-iteration
  interval gives **one** clip, at the first iteration of the run; a clip of the end needs a
  separate play/eval render of the final checkpoint. Checked in M3-smoke-005 with N = 50.
  N must be a positive integer (else exit 2); given without `--video` it prints a warning and
  is ignored.
- `--resume logs/rsl_rl/boxcarry_g1_teacher/<run>/model_N.pt` (Option B) turns into mjlab's
  `--agent.resume True --agent.load-run '^<run>$' --agent.load-checkpoint '^model_N\.pt$'`
  (anchored, regex-escaped: mjlab picks the alphabetically last `re.match`, so an unanchored
  `model_1750` would also match `model_17500.pt`). The checkpoint must sit in that experiment dir.
  rsl_rl restores weights, optimizer and the iteration counter (`iter`) and mjlab restores
  `common_step_counter`, so `--max-iters K` runs iterations N .. N+K−1 and TB steps continue
  from N. Obs/action shapes are enforced by `load_state_dict(strict=True)` and checked in
  M3-smoke-004 (experiment_log).

## `boxcarry/scripts/checks/check_dr_scope.py` (the regression test for the pd_gains bug)

- Builds the task with N envs (default 1024) and asserts, per actuator, that sampled kp
  and kd multipliers lie in that joint's range and cover it (min/max within 5 % of the
  ends), that ≥ 3 distinct range widths exist, that PLUTO's armature / frictionloss /
  damping terms hit exactly their joint groups with their ranges and leave every other dof
  at default, and box mass/friction ranges; then measures the delay unit.
- **Check:** `$BC -m boxcarry.scripts.checks.check_dr_scope` → `0/29` out of range,
  `DR SCOPE CHECK PASSED`. Output saved in `logs/check_dr_scope.log`. To see it fail,
  re-add `dr.pd_gains` with `joint_names` (PLUTO's way) — every arm/leg actuator then
  samples the last term's range.

## `boxcarry/scripts/checks/check_reset.py`

- Reset-distribution numbers quoted under `motion.py`. Output in `logs/check_reset.log`.
  Also prints each original clip's pre-grasp window, the coupled-reset fraction and the
  summed robot–box force distribution after the first step.

## `boxcarry/scripts/checks/check_tb_tags.py`

- Reads a run's tfevents, prints every scalar tag, requires `Episode_Reward/<term>` for
  every reward term in `params/env.yaml` plus the contact metrics, and fails on NaN/Inf.
- **Check:** on M3-smoke-001: 57 scalar tags, 16 reward terms, `TB CHECK PASSED`
  (`logs/M3-smoke-001_tb_check.log`).

## `boxcarry/scripts/checks/render_reference.py`

- Kinematic replay (no physics) of converted clips with the box, offscreen MuJoCo CPU →
  `logs/videos/reference_<clip>.mp4`. Hands overlapping the box in the video are the hand
  mismatch above.
- **Check:** `MUJOCO_GL=egl $BC -m boxcarry.scripts.checks.render_reference` (run 2026-12-06) wrote
  `reference_sub10_largebox_033_original.mp4` (234 frames, train) and
  `reference_sub7_largebox_045_original.mp4` (eval), 640x480. A mid-clip frame was opened
  and shows robot + box (not a blank render).

## `README.md` (repo root)

- **What:** the operating manual: env prefix, data build, pre-run checks, the training
  command (`boxcarry/scripts/train.sh --run-id <ID> --seed <S>`), where logs/params land,
  how to check TB tags, where the whole-body metric lives.
- **Why:** one place for "how do I start a run"; details stay in this file.
- **Check:** every command in it was run at least once in M1-M3 (see experiment_log.md),
  except the `hf download` line (data was downloaded before this README existed) and a
  full-length training run (none exists yet).

---

# Option B (2026-12-07, after the M3-train-001 no-go) — run M3-train-002

Decided by Sid: one diagnosed fix with a hard limit (pre-registered in
`docs/experiment_log.md`: 5000 iterations, else fallback scope). GO rule as amended by Sid
before any result: mean `box_off_floor` over the last 100 iterations ≥ 0.05, or success > 0 at
an iteration with box_off_floor > 0; box_lifted reported only. Four changes, each a separate
logged term / YAML block, plus the G1 squeeze/grip fix (below).

## What M3-train-001 showed (the diagnosis these changes answer)

- Tracking learned; box_lifted 0.0017, success 0, grip ≈ 0, multi_link_contact 0 at it 17500.
- Rollout of `model_17500` (`boxcarry/scripts/checks/rollout_box_lost.py`,
  `logs/M3-train-001_box_lost_rollout.log`): when `box_lost` fires the box is **tipped**
  (tilt median 1.026 rad), its lowest corner is on the floor (p90 0.000 m), the reference box
  is 0.563 m up (median), xy error is small (median 0.136 m). The hug tips the box; nothing
  lifts it.
- A 0.336 × 0.336 × 0.340 m box tipped onto a corner raises its centre by 0.1221 m, more than
  `lifted_m` = 0.10. So `box_lifted` (centre height) is not proof of a lift; hence the new
  `box_off_floor` metric (lowest corner > 0.10 m) and the corner-based `box_height`.
- grip / multi_link_contact / success all require a lift, so before the first lift no box
  term paid for anything but proximity; tracking can be satisfied with hands hovering.

## `boxcarry/tasks/mdp.py` (Option B additions)

- `lowest_corner_z(pos, quat)`: min over the 8 box corners of world z, minus env origin z
  (0 for a box resting on the floor). `box_low_z`, `ref_box_low_z`: for the sim box / the
  reference box. `box_off_floor` = `box_low_z` > lifted_m.
- `ref_grasp_phase`: reference clearance ≤ `offset_clearance_margin` (0.02 m, the same
  threshold that ends the pre-grasp start window) **or** reference box lifted (centre >
  rest + 0.10 m). False on every pre-grasp start frame by construction.
- `box_tilt_to_ref`: angle between the box's local z axis and the reference box's local z
  axis (D4 augmentations rotate the box, so compare to the reference, not to world up).
  `box_xy_error`: horizontal box − reference box distance.
- `MultiClipMotionCommand.ref_clearance` (motion.py): the clip's `box_clearance` at the
  current frame.
- Metrics (`boxcarry/tasks/metrics.py`): `box_off_floor` (class; `ever` latches it per episode for the curriculum),
  `squeeze_gate` (fraction of steps the squeeze gate is open), `box_height_progress` (the old
  reward's raw value, episode mean of the per-step rate; the old `Episode_Reward/box_height_progress`
  was weight × sum × dt / 12 s, so the two are not on the same scale).

## `squeeze` (change 1)

- **Value:** gate × tanh(c_L/20 N) × tanh(c_R/20 N) × exp(−(e_xy/0.10 m)²) × exp(−(tilt/0.5 rad)²),
  weight 1.0. c_L, c_R = `bilateral_compression` of the two sides' box forces (same side link
  groups and contact sensor as `grip`).
- **G1 fix (2026-12-07, critic):** the first version used tanh(‖F_L‖/20)·tanh(‖F_R‖/20), the
  norm of each side's net force. Forearms pressing *down* on top of an upright box then paid
  full squeeze with the gate open ~82 % of steps — a farm that rewards holding the box down.
  The first M3-train-002 launch was stopped for it.
- **`bilateral_compression(f_L, f_R, u)` (mdp.py):** f_side = vector sum over that side's links
  of the contact force the link applies to the box, world frame (`side_force_w`; sign measured
  by `check_contact_force_sign.py`: cos(f, link→box) median 0.863, > 0 on 0.999 of 32464
  contacts > 5 N, so the sensor's netforce is the force on the box). u = `pelvis_lateral_axis`:
  the normalized horizontal projection of pelvis −y (left → right), from geometry, not from the
  forces. c_L = max(f_L,h·u, 0) (left arm pushing the box rightwards), c_R = max(−f_R,h·u, 0)
  (right arm pushing it leftwards). World z never enters. Pressing down, a one-sided push,
  both arms pushing the same way, or forces with no inward lateral part on one side → 0.
- **Fix #2 (2026-12-07, critic, before any result):** the G1 version took u = unit(f_L,h −
  f_R,h) from the forces themselves, so c_L + c_R = |f_L,h − f_R,h| and non-opposing pairs paid:
  perpendicular 30/30 N 0.618, (30,0)/(−5,30) 0.670, 40 N pairs 120° apart 0.882, front + side
  push 0.618, each with ~40 N unbalanced net force. A fixed geometric axis removes that.
- **Remaining (known):** two arms each pushing forward *and* inward still pay their inward
  parts, e.g. 40 N each at ±30° from forward → 20 N inward each → 0.580 with 69.3 N net forward
  force (case `KNOWN_both_+x_60deg_apart_inward`). Not penalised: a real bear hug has an
  unbalanced arm force too (arms pull the box into the torso, torso pushes back), so a
  net-force term would need the torso force; left for Sid / the critic. The xy factor still
  decays if that pushes the box away from its reference.
- **Sign on real contacts** (`check_squeeze_axis_real.py`, `logs/check_squeeze_axis_real.log`):
  driving the robot with reference joint targets, on 4772 env-steps with both arms > 5 N
  horizontal, f_L·u median 33.81 N (> 0 on 0.970), −f_R·u median 34.79 N (> 0 on 0.979): the
  hug produces positive c on both sides.
- **Check:** `$BC -m boxcarry.scripts.checks.check_squeeze --env` (`logs/check_squeeze.log`). Forces are
  given in the robot frame (x forward, y left; CPU with u = (0, −1)); the env part maps them to
  world with each env's pelvis lateral axis. Paying cases: opposing 40 N 0.929349 (tanh(2)²);
  opposing 20 / 30 N 0.689356; opposing diagonal 30 N 0.617665 (21.2 N lateral each); known
  forward+inward pair 0.580026. Zero cases: pressing down; down + same-direction friction; one-
  sided 40 N; same direction forward; same direction lateral; perpendicular (30,0)/(0,30);
  (30,0)/(−5,30); both +x 60° apart (outward); front + side (−30,0)/(0,30); 40 N pair 120°
  apart; zero. In a 16-env task, `R.squeeze` == tanh·tanh × k_xy × k_tilt × gate and `R.grip`
  == tanh·tanh × box_off_floor.
- **Not gated on a lift** — that is the point: it pays for the bilateral squeeze that has to
  exist *before* the box can come up, which `grip` cannot teach.
- **Gate = reference grasp phase** (above). It is closed during the pre-grasp approach window,
  so the start-of-episode push into the box (all starts are pre-grasp) earns nothing.
- **xy factor:** the reference is anchored to the box at reset (|box − ref| after reset median
  1.2 mm), so a box that is pushed or dragged along the floor moves away from its reference xy
  and the reward decays (5 cm → 0.78, 10 cm → 0.37, 20 cm → 0.02). While carrying, the
  reference xy moves with the carry, so a box carried along the reference keeps the factor ≈ 1.
- **tilt factor:** added because the M3-train-001 rollout shows tipping is the actual failure
  (median tilt 1.026 rad at box_lost → factor 0.015). Squeezing a box tipped against the floor
  should not pay. 0.3 rad → 0.70.
- **Overlap with grip:** once the box is off the floor both pay (grip has no xy/tilt factor).
  Kept on purpose: lifting then adds grip on top of squeeze, a positive step at lift-off. grip
  is gated on `box_off_floor` since the G1 fix (it was `box_lifted`, which corner tipping
  satisfies).
- **Remaining farm:** squeezing a box upright on the floor next to its reference (genuine
  opposing horizontal compression) pays up to 1/step during the grasp phase without lifting. `box_height` (3.0) is what has to beat that.

## `box_height` (change 3)

- **Value:** ref box lifted × exp(−|z_low − z_low,ref| / 0.15 m), weight 3.0 (tracking terms
  sum to 5.5). Laplacian kernel: dense and positive for partial lifts. Reference lowest corner while the
  reference box is lifted (train dirs): p10 / median / p90 0.133 / 0.488 / 0.587 m; at the
  median a box on the floor gets 0.039, half way 0.197, within 5 cm 0.717.
- **Lowest corner, not centre:** tipping cannot raise the lowest corner, so tipping earns
  nothing here (it did raise the centre-based `box_height_progress`).
- Gated on the reference box being lifted so it is 0 (not a free constant) before the lift.
- `box_height_progress` (potential difference, could go negative, mean −0.055 at the end of
  M3-train-001) set to weight 0; raw value stays logged as a metric.

## `boxcarry/tasks/curriculum.py` — `box_mass_curriculum` (change 2)

- **What:** mjlab `CurriculumTermCfg` term. mjlab calls it first in `_reset_idx` with the
  envs being reset, before the reset events. It writes the `alpha_range` of the `box_mass`
  event (`dr.pseudo_inertia`, now `mode="reset"` on the train subset) for the current level;
  the event then samples log-uniform mass in that range for exactly the envs being reset.
- **Levels (YAML `box.mass_curriculum`):** [0.4, 0.6], [0.75, 1.5], [1.0, 3.0], [1.5, 4.5] kg;
  the last must equal `mass_range_kg` (asserted). Nominal model mass stays 3.0 kg
  (alpha = ½ ln(m / 3.0)); inertia scales with mass.
- **Advance (never retreats):** performance: EMA over ended episodes of
  `m_box_off_floor.ever` (box genuinely off the floor at some step of that episode; not the
  tippable centre test) ≥ 0.25 and ≥ 200 iterations at the level. Fallback:
  level ≥ iters // 1000, so the full range is reached by iteration 3000 of the run at the
  latest and the last ≥ 2000 iterations before the GO/NO-GO read are on the full range. One
  level per call at most; EMA reset to 0 on each advance. EMA weight per call
  b = 1 − (1 − 1e-4)^n for n ended episodes (time constant ~10k episodes ≈ 11 iterations;
  ~900 ended episodes per iteration at 4096 envs).
- **Iteration count:** (common_step_counter − first counter value > 0 seen) // 24. mjlab
  restores `common_step_counter` from the checkpoint on resume (after the env's first reset),
  so counting from the first positive value makes `iters` = iterations of *this* run.
- **Logged:** `Curriculum/box_mass/{level, mass_lo_kg, mass_hi_kg, off_floor_ema,
  mass_mean_kg, mass_min_kg, mass_max_kg, iters, advances_perf, advances_fallback}`; the
  mass statistics are read back from `env.sim.model.body_mass` (all envs), not from the cfg.
- **Why reset mode works:** `pseudo_inertia` is declared `recompute=set_const`; the event
  manager runs `mjwarp.set_const` after it. set_const temporarily writes qpos0 into every
  world and restores qpos; mjlab's single `sim.forward()` after the reset block recomputes all
  derived state for every env, so non-reset envs are not disturbed.
- **Check:** `$BC -m boxcarry.scripts.checks.check_mass_curriculum` (`logs/check_mass_curriculum.log`):
  after `env.reset()` level 0 masses 0.4003–0.5996 kg, 512 distinct values; forcing levels
  1/2/3 and resetting half the envs gives reset-env masses 0.7524–1.4979 / 1.0060–2.9979 /
  1.5022–4.4874 kg while the other half keep the previous level's masses; body_subtreemass ==
  body_mass for the box (set_const ran); obs finite after 20 steps.
  `check_dr_scope` now skips the box-mass range check on the train task (reset mode) and
  still passes.

## `box_lost` 0.5 → 0.75 m (change 4)

- **Data** (`boxcarry/scripts/checks/box_lost_reference_windows.py`, `logs/box_lost_reference_windows.log`):
  in the reference, with the box left at its start pose, `box_lost` at 0.5 m fires
  11 / 16.5 / 20 frames (min / median / max, 48 of the 64 sampled train dirs; the other 16 —
  clips 033/034 and augmentations, max lift 0.23–0.33 m — never exceed it at 0.5 or 0.75 m;
  over all 112 train dirs, never at 0.5 m in 24/112 and at 0.75 m in 32/112, counting the 48
  unsampled dirs from frame 0)
  after the reference box centre passes +0.10 m, i.e. 0.22–0.40 s into a lift that reaches
  0.61–0.66 m; the error at that point is mostly vertical (dz median 0.46 m). The
  M3-train-001 rollout agrees (box_lost fires with reference box 0.563 m up, xy error 0.136 m).
  So a lift that lags the reference by a few tenths of a second is terminated before
  `box_height` can pay for it.
- **0.75 m** gives 30 / 39 / 64 frames (0.6–1.3 s) after lift onset in the same computation
  (0.6 m: 16 / 25 / 30; 1.0 m: 55 / 70.5 / 92). Chosen as the smallest value that gives the
  policy roughly a second of the lift phase. Cost: an unlifted box keeps the episode alive
  ~0.4–0.9 s longer, earning tracking reward; `box_dropped` is unchanged.

## `boxcarry/scripts/checks/rollout_box_lost.py`, `boxcarry/scripts/checks/check_mass_curriculum.py`

- `rollout_box_lost.py <ckpt> <num_envs> <steps>`: loads a checkpoint into the current train
  cfg, wraps the `box_lost` termination to record (episode step, ref box z, box z, xy error,
  tilt, lowest corner z) on the step it fires, prints percentiles and termination counts.
  `logs/M3-train-001_box_lost_rollout.log` was produced with the M3-train-001 cfg
  (`box_lost_m` 0.5), not the current one.
- `check_mass_curriculum.py`: described above; asserts the untouched half keeps its masses
  exactly (`torch.equal`) at every level.
- `check_squeeze.py [--env]`, `check_contact_force_sign.py`, `check_squeeze_axis_real.py`:
  described under `squeeze`.
- `box_lost_reference_windows.py`: the reference-only box_lost windows above.
- `check_tb_tags.py` now also requires `box_off_floor`, `squeeze_gate`, `box_height_progress`.

---

# M3-train-003 changes (2026-12-08)

## Why
M3-train-002 failed its check: the box stayed on the floor and the squeeze reward rose instead. The old `box_height` never penalized: with the box on the floor and the reference carrying it at ~0.3 m, it still paid exp(-2) ≈ 14 %. So leaving the box down cost nothing. Sid's design: treat the box like a tracked body, penalize "not picked up", and reward lifting a little more.

## `box_not_lifted` (new, weight -2.0) — `boxcarry/rewards/box_rewards.py`
- **What:** a penalty proportional to how far the box is below where the reference has it, active only while the reference box's lowest corner is above `lifted_m` (0.10 m).
- **How:** `clip((z_low_ref - z_low) / z_low_ref, 0, 1)`. It is 1 with the box on the floor, 0 once the box is at or above the reference, and linear in between.
- **Why linear:** it gives the same gradient at every height, so even a 2 cm lift is a clear improvement. The old exp() was nearly flat far from the target.
- **Why lowest corner:** tipping the box onto a corner keeps one corner at z≈0, so tipping earns no relief (same reason as `box_off_floor`).
- **Check:** in TB, `Episode_Reward/box_not_lifted` should shrink toward 0 as lifts appear. Its size is about −2 × (fraction of the episode the reference is carrying).

## `box_height` (changed, weight 3.0 → 1.0)
- **What:** `[z_low_ref > 0.10] * clip(z_low / 0.10, 0, 1)`. Pays 0 with the box on the floor and reaches full value once the lowest corner is 10 cm up.
- **Why:** this is the "reward a little more for picking it up" part. It is small on purpose; the penalty does most of the work.

## `box_target_distance` std 0.15 → 0.3, `squeeze` 1.0 → 0.3
- With std 0.3, matching `motion_body_pos`, the box is tracked like any body, and a box 30 cm off target still pays 37 %.
- Squeeze is cut so that touching without lifting earns less than the lift terms.

## Contact forces: critic only (`observations.actor_contact_forces: false`)
- **What:** the 27-dim box contact-force observation (9 links × 3D) is removed from the actor and kept in the critic.
- **Why:** the real G1 has no force sensing on the forearms or torso, so an actor that needs it could never run on hardware. The critic exists only in training, so it can use privileged signals (asymmetric actor-critic). The actor still sees the privileged box pose; see Honesty Rule 3.
- **Check:** `params/env.yaml` of the run lists `box_contact_forces` under the critic group only, and the actor input is 175 (was 202).

## `boxcarry/scripts/drop_actor_obs.py`
- **What:** turns a 202-input actor checkpoint into a 175-input one, so the run can warm start instead of retraining tracking from scratch (~20 h).
- **How:**
  1. Builds the env once with the flag forced on, to read where the term sits in the actor observation vector (slice [175:202]).
  2. Deletes those columns from the actor's first linear layer, the observation normalizer mean/var/std, and the matching Adam moments.
  3. Leaves the critic untouched.
- **What it means:** deleting a column is the same as feeding a normalized value of 0, i.e. holding the force input at its training mean. The policy starts as "the old policy with the force sensor frozen at its average" and adapts from there.
- **Check:** run it; it prints the removed slice. `train.sh --resume` on the output loads strictly, which fails on any shape mismatch (verified with M3-smoke-006).

# M3-train-004 changes (2026-12-08)

## Carry-phase starts — `boxcarry/tasks/motion.py` (`carry_start_prob`, `carry_min_lift_m`)
- **What:** 30 % of episodes start in the middle of the carry, with the robot posed as the reference and the box between its arms where the reference has it. The rest start before the grasp, as before.
- **How:**
  - `_pregrasp_windows` also finds each clip's carry window: the first contiguous run of frames where the reference box center is more than 0.10 m above rest, ending `min_remaining_frames` before the clip end.
  - `_sample_start` draws `carry = rand < p` and picks a uniform frame in that window.
  - The rest of the reset is the existing "box touched" path: the box offset scales to 0 because clearance is negative, and the noise is applied rigidly to robot + box.
  - `carry_start[env]` remembers which kind of start each episode had.
- **Why:** in M3-train-003 the policy almost never lifted the box, so the box penalty was the same in every rollout and PPO had nothing to compare. Starting with the box already held means every carry episode differs between "kept holding" and "let it slide", which is a learnable difference. Holding is the last skill of the motion; learning it first and then the pick-up is backward chaining (DeepMimic's reference-state init).
- **Check:** run `boxcarry/scripts/checks/check_carry_reset.py`. At step 1 the box is off the floor in ~89 % of envs, with no explosive velocities. With the M3-train-003 policy it slides out within ~0.5 s; a trained policy should keep it up.

## Pre-grasp-only metrics `*_pg`, `pregrasp_start` — `boxcarry/tasks/metrics.py`
- Carry starts begin with the box in the air, so `box_off_floor` and `success` would look good without any pick-up. The `_pg` versions are 0 in carry-start episodes.
- Rate over pre-grasp episodes only = `box_off_floor_pg / pregrasp_start`. That is the number for the check and the write-up.
- The mass curriculum (`curriculum.py`) uses only pre-grasp-start episodes, so carry starts cannot advance it.
- It reads the flag of the episode that just ended. mjlab runs curriculum.compute and the metric reduction before the motion command resamples.

## `box_not_lifted` −3, `box_height` 0
- Sid's choice: one box-height signal. `box_height` stays as a logged value (weight 0).
