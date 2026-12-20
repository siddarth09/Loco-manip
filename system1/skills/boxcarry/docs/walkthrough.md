# Box carry skill: the short version

> Teach a Unitree G1 to pick up a big box in a **bear hug** (arms, forearms and chest, not just hands),
> carry it a few steps and put it down. Everything is in simulation.
> The full technical log is in [walkthrough_detailed.md](walkthrough_detailed.md); every run is in [experiment_log.md](experiment_log.md).

---

## The whole thing on one page

```mermaid
flowchart LR
    A["Robot setup<br/>(PLUTO's tuned G1)<br/>M1"] --> C
    B["Human box-carry clips<br/>(DiPLO)<br/>M2"] --> C["Training env<br/>M3"]
    C --> D["Run 1 ❌<br/>tipped the box"]
    D --> E["Run 2 ❌<br/>squeezed it on the floor"]
    E --> F["Run 3 ❌<br/>ignored the penalty"]
    F --> G["Run 4 ✅<br/>start some runs<br/>with box in arms"]
    G --> H["Eval<br/>500 episodes"]
```

| Step | What it means in plain words | Status |
|---|---|---|
| **M1** Robot | Reuse the G1 model from PLUTO, whose leg motors were measured on a real robot | ✅ |
| **M2** Data | Get human box-carry clips already converted to the G1 | ✅ 14 training clips |
| **M3** Training env | Rewards, randomisation, success check | ✅ |
| **Runs 1–4** | Four training runs; the first three failed, each for a different reason | ✅ run 4 lifts |
| **Eval** | 500 attempts on training clips and on a held-out person | ⚠️ box put down (current definition): run 7b (current teacher) 86.6% vs **3.6%**; run 4 61.4% on training clips. Carry only (put-down not checked): run 5b (released) 99.8% vs 8.0%; run 6 100% vs 16.2%, but run 6 puts the box down 0% |

---

## 1. The robot

- A **29-joint G1** with simple rubber-ball hands. No fingers, so it *has* to hug.
- The leg motor settings come from **PLUTO**, where they were measured on a real G1. That makes the sim robot closer to the real one.
- All 14 arm motors were measured with chirp tests on the real G1. 13 pass the credibility check and
  use their measured strength (gain scale 0.86–1.06). `left_wrist_roll` fails it, so it stays at
  nominal strength with a wider random range (0.60–1.05). Arm armature and damping are motor spec;
  the waist is nominal.

## 2. The data: DiPLO

- DiPLO is a dataset of people carrying a large box, **already converted to the G1's body**.
- **29 clips from 5 people.** After removing broken ones: **14 training clips from 3 people**
  (each also mirrored left↔right), and **1 person (sub7) held out** for testing.
- The dataset doesn't say how big or heavy the box is. We worked out a **34 cm cube** from the data
  and assume **3 kg**, randomised between 1.5 and 4.5 kg in runs 1–4 and 1.3–5.3 kg from run 5.

**The catch we found:** DiPLO's robot hands are a different shape from ours. In our sim, even a *perfect* copy
of the motion lets the box slip out of the hands. So the robot can't just copy the motion; it has to
work out how to actually hold the box.

## 3. How the robot learns

It gets points for:

| Reward | In plain words |
|---|---|
| Motion tracking | Move like the human did |
| Box tracking | Keep the box where the human's box was |
| Multi-link contact | Use **2 or more** of forearms, upper arms and chest on the lifted box (the bear hug) |
| Grip / squeeze | Press inward on the box from both sides, *only once it's off the floor* |
| Success bonus | Box held up near the reference for 1 second |

It loses points for **not lifting the box when the human did** (the biggest box term, ×3), falling, jerky motion and wasting energy.

Randomised every run: box mass, box friction, foot and arm friction, motor strength, motor delay, and box position (±10 cm, ±15°).

## 4. The four training runs (the honest story)

| Run | What we tried | What happened | Lesson |
|---|---|---|---|
| **1** | Track the motion, reward lifting | Learned to **tip the box onto a corner**. That raised its centre, so it counted as "lifted" | Measure lift by the box's **lowest corner**, not its centre |
| **2** | Squeeze and grip rewards, box gets heavier over time | Learned to **squeeze the box on the floor** and collect the squeeze reward | Only pay for squeezing once the box is off the floor |
| **3** | Big penalty for not lifting | Paid the penalty every time, like a fixed tax. **Never lifted** | A penalty can't teach something the robot never tries |
| **4** | **30% of runs start with the box already in its arms** | It learned to hold, then to pick up. **Lifts!** | Let it practise the hard part directly |

The breakthrough was run 4. Once the robot could practise holding, picking up became a much easier thing to learn.

## 5. Results

**During training** (run 4, about 20 h): the box was off the floor 37% of the time, and 52% of runs held it.
Those numbers were measured on the *training* clips with randomisation on.

**First real eval** (500 attempts each, normal physics, every run starting before touching the box):

| | Success |
|---|---|
| On the training clips | **62%** |
| On the held-out person (sub7) | **0%** |

**Why 0%?** The physics isn't the problem. The held-out person moves differently:

| | Training people | Held-out sub7 |
|---|---|---|
| Starts lifting at | 0.85 s | **1.66 s** |
| Lifts the box to | 0.79 m | **0.89 m** |
| Walks | 0.9 m | **1.28 m** |

The robot learned "lift at about 0.85 s to about 0.8 m". When the motion asks for something else, it falls behind.
With only 14 training clips from 3 people, it memorised their style instead of learning box carrying in general.

## 6. What could fix it

(Run 5 added random playback speed, run 6 box-pose delay; see
[`../README.md`](../README.md) for their results. The ideas below were written after run 4.)

- **Vary the motions themselves:** play clips faster or slower, and lift higher or lower,
  so the robot sees many styles.
- **More people:** add more DiPLO clips if any are usable.
- More training on the same 14 clips would most likely just memorise them better.

---

## Cheat sheet

```bash
cd system1/skills/boxcarry
CK=logs/rsl_rl/boxcarry_g1_teacher/<run dir>/model_43499.pt

# watch it (held-out person by default; add --task Boxcarry-G1-Teacher for training clips)
pixi run play $CK

# evaluate
pixi run eval --ckpt $CK
```

## Words you'll see

| Word | Meaning |
|---|---|
| **Bear hug / whole-body contact** | Holding with forearms, upper arms and chest, not just hands |
| **Reference / clip** | The human motion converted to the G1, the thing the robot tries to copy |
| **Pre-grasp start (`_pg`)** | A practice run that starts before touching the box. Only these count for success |
| **Carry-phase start** | A practice run that starts with the box already in the arms (the run 4 trick) |
| **Off the floor** | The box's lowest corner is above the floor, so tipping doesn't count |
| **Domain randomisation (DR)** | Changing physics every run so the policy can't overfit to one setup |
| **Held-out** | A person never used in training, our test set |
| **Curriculum** | Making the task harder over time (here: heavier boxes once it lifts the light ones) |

---

## M3-train-005 additions: the robustness level (2026-12-15)

Why: the M3-train-004 policy succeeds on 311/500 training-clip episodes and **0/500** on the
held-out subject (sub7). The owner chose to make training harder in the ways sub7 and later
evals differ: different motion speed, wider box placement, noisy box pose, wider physics.
All of it is introduced gradually by one number, the **robustness level L** (0 → 0.25 → 0.5 →
0.75 → 1). L = 0 is exactly the M3-train-004 motion/observation behaviour. Ranges live in the
`robustness:` block of `boxcarry/tasks/config/boxcarry.yaml`.

| What L drives | L = 0 | L = 1 | Where |
|---|---|---|---|
| Motion playback rate r per episode | 1 | U(0.5, 1.25) (planned U(0.8, 1.25); amended before launch) | `motion.py` |
| Box offset x / y | ±0.10 m | ±0.15 m | `motion.py` |
| Box offset yaw | ±15° | ±25° | `motion.py` |
| Box "away" shift | 0–0.15 m | 0–0.25 m | `motion.py` |
| Gaussian noise on the actor's `box_pose_b` | none | σ 0.02 m (position), 0.035 per rot6 element | `mdp.py` `box_pose_b_noisy` |

Physics widening is **not** level-driven; it is the full range from iteration 0: box friction
0.4–1.0 (unchanged; see amendment), actuator delay 0–6 physics steps (0–30 ms), box mass up to 1.3–5.3 kg via the mass
curriculum. The play cfg keeps delay 0–4 (`dr.play_delay_steps`).

### Playback rate — `boxcarry/tasks/motion.py`
- **What:** each episode plays its clip at a random speed r. r = 0.5 is a slower person, 1.25 a faster one.
- **How:** the command keeps a float `phase` that advances by r every step; the frame used is
  `round(phase)` (`floor(phase + 0.5)`), clamped to the last frame. Every reference velocity the
  rewards and observations read (joint velocities, body and anchor linear/angular velocity, box
  velocity) is multiplied by r, because a clip played 1.25× faster moves 1.25× faster. Reset
  velocities are scaled the same way. Everything else (start windows, carry windows, clip end,
  `min_remaining_frames`) is in frames, so it stays consistent automatically. The success hold
  (1 s) is in real time and is unchanged.
- **Why rounding, not interpolation:** at r = 1 it reproduces the integer clock exactly; the
  position error of using the nearest frame is under half a frame (≈1 cm at walking speed),
  small against the tracking std of 0.3 m.
- **Play/eval:** `rate_dev = (0, 0)` in the play cfg, so r = 1 whatever L is. The non-play
  `Boxcarry-G1-Teacher-Eval` task has no curriculum, so L stays 0 and r = 1.
- **Logged:** `Metrics/motion/rate` (mean r of the episodes that ended), `Curriculum/robustness/rate_{lo,hi,mean}`.
- **Known limit:** one training clip (`sub10_largebox_034`, 8 of 64 sampled dirs) holds the box up for
  only 58 frames. At r > 1.16 that is less than the 50-step (1 s) hold, so those episodes can't
  reach `success` there.

### Wider reset offsets — `motion.py` `_lerp_range`
- Ranges lerp from `motion.box_offset_*` (L = 0) to `robustness.box_offset_*` (L = 1). The clearance
  scaling that stops the box spawning inside the robot is unchanged; a bigger sample is simply
  scaled down more when there is no room.

### Box-pose noise — `boxcarry/tasks/mdp.py` `box_pose_b_noisy`
- **What:** the actor's measured box pose gets Gaussian noise, like a camera estimate. The
  critic's copy stays clean. `motion_box_pose_b` is the reference, not a measurement, so it is not noised.
- **How:** mjlab caches the noise std as a tensor on first use (`NoiseCfg._get_cached_tensor`), so
  a curriculum can't change `noise.std` live. Instead the noise is added inside the observation
  function with std × L, read from the motion command. At L = 0 it returns the clean value and
  draws no random numbers, so the RNG stream is unchanged.
- **Play/eval:** the play cfg uses plain `box_pose_b` with `noise=None`, which `evals/core/corruption.py` asserts.

### Robustness curriculum — `boxcarry/tasks/curriculum.py` `RobustnessCurriculum`
- **What:** decides when L goes up. Same pattern as `BoxMassCurriculum`.
- **How:** an EMA (α 1e-4 per episode) of the `success_bonus` latch over ended **pre-grasp-start**
  episodes only (carry starts excluded). The level advances when EMA ≥ 0.40 after ≥ 300 iterations at
  the level, or after 2000 iterations at the level regardless. It never goes down. The EMA resets to 0 at each advance.
- **No fighting with the mass curriculum:** robustness stays at L = 0, and its iteration counters don't
  start, until `box_mass` is at its last level. The mass curriculum now has two levels,
  [1.5, 4.5] (where M3-train-004 ended) then [1.3, 5.3]. Every level is inside the gap between the
  held-out eval masses (0.75–1.25 and 5.5–6.5 kg); `cfg/curriculum.py` and `cfg/events.py` assert this.
  M3-train-004's light-box levels are recorded in the yaml comment, for a run that starts from scratch.
- **Logged:** `Curriculum/robustness/{level, level_idx, active, success_ema, rate_lo, rate_hi, rate_mean, iters, advances_perf, advances_fallback}`.

### Checks
- `python -m boxcarry.scripts.checks.check_robustness [num_envs]` covers the play cfg (r = 1, clean
  `box_pose_b`, original ranges and delay), mass bounds, and episode length vs the slowest playback
  (original plan: 10.54 s < 12 s; after the amendment to 0.5–1.25×: 16.84 s < 18 s). At L = 0 it checks r = 1, no extra RNG draws, identical obs/velocities, and the
  clock = min(t+1, T−1). It also checks the rate range, frame = round(t0 + k·r) for 120 steps at
  r = 0.8/1.0/1.25, the 7 velocity terms scaled by r, reset velocities, offset ranges and the noise
  std at L = 1 and 0.5. For the curriculum it covers the mass gate, dwell, performance and fallback
  advances, and the logged keys; it ends with a rollout at L = 1.
- `python -m boxcarry.scripts.checks.replay_rate [--rates ...] [--policy model.pt]`: replays the
  reference at fixed rates on the training clips. The robot is either written onto the reference
  every step, or driven by a checkpoint. Numbers are in `experiment_log.md` (M3-train-005).


## Live reward editing (`boxcarry/tasks/live_rewards.py`)

**What:** change reward weights while training runs, without restarting.

**How:** launch with `train.sh --live-rewards`. Training writes every reward weight to
`logs/live_rewards/<run-id>.yaml`. Edit a number and save. Every 10 s training checks the file; if it
changed and is valid (known term names, finite numbers), the new weights are used from the next step.
- Applied changes: `<run-id>.yaml.log` (iteration, time, old -> new) and wandb `Curriculum/live_rewards/w_<term>`.
- Rejected edits (typo in a name, not a number): `<run-id>.yaml.error`; weights stay unchanged.

**Why this works:** mjlab's reward manager reads each term's weight every step, so changing the
number in memory is enough. The module is a curriculum term, the hook mjlab already calls during training.

**Limits:** only terms that exist at launch can be changed (add new ones at weight 0 if you might want
them). Not saved in checkpoints: on a resume, copy changes into boxcarry.yaml. Big jumps make the
critic's value estimates stale for a while; change in small steps.

**Used in run 6:** at iteration 63,445, `motion_global_root_pos` and `motion_body_pos` were raised
1.0 → 1.5 in `logs/live_rewards/M3-train-006.yaml`; `boxcarry.yaml` still shows 1.0. No meaningful
effect (body-position error 0.056 → 0.055).

**Also new:** `start_level` for the mass and robustness curricula, so a resume can start at the level
the previous run reached instead of 0.


## M3-train-007 additions: put-down rewards, failure-weighted clips, placed success (2026-12-19)

Why: from run 5 on, the teacher stopped putting the box down: it holds it at ~0.46 m when the clip ends.
`grip` and `multi_link_contact` paid whenever the box was off the floor, whatever the reference was doing,
so after the reference set the box down, holding it out-earned placing it. The old success definition
didn't require a put-down, so the evals missed it. Run 7 resumes run 4 (which did put the box down) with
run 4's settings plus the changes below.

### Reference-gated grip and multi-link contact — `boxcarry/rewards/box_rewards.py`
- **What:** with `ref_gated: true` (YAML), `grip` and `multi_link_contact` pay only while the *reference*
  box's lowest corner is above `lifted_m` (0.10 m).
- **How:** `_ref_gate` multiplies the old value by `[ref_box_low_z > lifted_m]`. Without the key the
  default is `false`, which is the old behaviour, so older configs and checkpoints behave as before.
- **Check:** `Episode_Reward/grip` stays nonzero (it is paid during the reference carry).

### Put-down reward — `box_rewards.py` `BoxPlaced`
- **What:** pays for the box resting near the reference box during the reference put-down phase.
- **How:** two per-episode latches: the reference box was lifted (lowest corner > `lifted_m`), and the
  simulated box was lifted. Once the reference box is back below `lifted_m` (put-down phase), the term
  pays `[box lowest corner < 0.05 m] * exp(-xy_err^2 / 0.15^2)`. Both latches use the state of *earlier*
  steps, so the first lift step can't pay.
- **Why it can't be farmed:** an episode that never lifts the box gets 0. Setting the box down early
  costs the carry rewards, `box_not_lifted` (-3) and, on most clips, a `box_dropped` / `box_lost`
  termination. Clip 038's reference lifts only 11 cm for 6 frames, so a brief lift and set-down there
  *is* the reference motion.
- **Weight 1.0:** the same per-step size as `grip`, which it replaces in that phase. The reference
  put-down phase is 1.6–2.6 s (82–132 steps) on the training clips, so the most an episode can earn
  is ~80–130, against 20 for `success_bonus`.

### Placed success — `boxcarry/tasks/mdp.py` `success_placed`, `box_placed_at_ref`
- **Definition:** `success_bonus` latch, the episode ends at `motion_end` with no failure termination
  (`cfg/terminations.py` `FAILURE_TERMS`), and at that step the box's lowest corner is below 0.05 m and
  its horizontal distance to the reference box (at its last frame) is ≤ 0.15 m (= `success_bonus.tol_m`).
  Values live in YAML `success_placed`.
- **Training metric:** `Episode_Metrics/success_placed_pg` (`metrics.py`, reduce "last"); divide by
  `pregrasp_start` like the other `*_pg` metrics. Metrics run after terminations and before the reset,
  so the metric reads the terminal state.
- **Evals:** `evals/adapters/boxcarry.py`: `success` = `success_carry` & `placed`. `success_carry` is the
  old `success` (kept so older results stay comparable), and `placed` is its own column. `summary.json`
  adds `success_carry`, `placed` and `success_definition`.

### Failure-weighted clip sampling — `boxcarry/tasks/curriculum.py` `ClipSampling`, `motion.py`
- **What:** clips the policy fails on are sampled more often.
- **How:** a curriculum term (it runs at every reset, before the command picks new clips) keeps a per-clip
  EMA of `success_placed` over ended pre-grasp-start episodes (α 0.01 per episode of that clip, start 0).
  It sets `command.clip_weights` to p_c ∝ (1 − ema_c) + floor over the valid clips; `_sample_start` then
  draws with `torch.multinomial`. With floor 0.5, a clip that always fails is drawn at most 3× as often
  as one that always succeeds, so solved clips keep ≥ 1/3 of their uniform share.
  `clip_sampling.mode: uniform` keeps the old `randint` draw (same RNG stream as before).
- **Logged:** `Curriculum/clip_sampling/{p_min_x_uniform, p_max_x_uniform, ema_mean, ema_min, episodes_min}`,
  plus per original clip (D4 augmentations pooled) `ema/<clip>` and `p/<clip>` (summed probability).

### Turning the robustness level off — YAML `robustness.enabled`
- `false`: no robustness curriculum term, rate 1, no `robust_*` ranges, and a clean actor `box_pose_b`.
  This is the run-4 behaviour. If the key is missing it counts as `true` (runs 5–6).
- `joint_acc_l2` is left out of the reward cfg when its weight is 0 (run 4 didn't have it). So it can't
  be live-edited in run 7.
- Mass curriculum: an assertion now checks only the levels from `start_level` on against the held-out
  masses. That lets run 7 keep run 4's level list and start at level 3 = [1.5, 4.5] kg, where run 4
  ended (its tfevents show level 3, 1.5–4.5 kg at iteration 43499).

## M3-train-007b additions: grab practice (2026-12-19)

Why: run 7 stayed flat for ~800 iterations. The hard clips (082/083/084) never succeeded once, so PPO had
nothing to reinforce there, even though failure-weighted sampling drew each of them about 16% of the time.

### Pre-lift starts — `boxcarry/tasks/motion.py` `_prelift_windows`, `_sample_start`
- **What:** a third start type. Episodes start just before the reference lifts the box, so the grab gets
  practised directly.
- **How:** at load time, each clip's lift onset is the first frame where the reference box's lowest corner is
  above `prelift_onset_m` (0.02 m), using the wxyz quaternion's rotation-matrix z row. The window is
  [onset − 0.5 s, onset] (26 frames, inclusive).
  - With `prelift_start_prob` (0.2 of *all* resets, drawn among non-carry resets), the start is uniform in that window.
  - The clip is picked before the start type, so pre-lift starts follow the same failure-weighted clip probabilities.
  - Robot and box start at the reference state, with no box offset and no "away" shift.
- **Exclusion:** `command.midtask_start` = carry or pre-lift start. It replaces `carry_start` in every
  `*_pg` metric, in `pregrasp_start`, in `_pregrasp_ids` (mass and robustness curricula, clip-sampling EMA)
  and in the eval's `start_precontact`. A few pre-lift windows begin just before first contact (onset
  12 frames after contact); those starts still count as mid-task.
- **Reset fix:** a coupled reset (box touched) used to apply the robot's rigid velocity noise to the box too.
  For a box resting on the floor (pre-lift frames only; carry boxes are in the air, pre-grasp frames are
  never coupled), that popped the box up at ~0.5 m/s. Such a box now keeps its reference velocity, and the
  median box speed at reset drops from 0.49 to 0.03 m/s.
- **Logged:** `Episode_Metrics/prelift_start`, `success_placed_prelift`, `early_fail_prelift`,
  `early_fail_pg` (failure termination within 25 steps of the reset; divide by the start fraction).

### Slower playback on hard clips — YAML `motion.clip_rate`
- **What:** `{base clip name: factor}`, applied to all D4 variants and multiplied into the per-episode
  playback rate. It slows the whole clip, not just the lift. Reference velocities scale with the rate
  (see the playback-rate section above).
- **Train only:** play and evals use rate 1, and the eval adapter asserts this. So training metrics on
  those clips are measured at 0.7×, while evals measure the real clip.
- **Checks:** `cfg/command.py` checks the names against the train clips. `MultiClipMotionCommand`
  raises an error if the slowest clip (earliest start, slowest rate) can't reach its end within the episode.
  Run 7b's slowest is 8.44 s, under the 12 s episode.
