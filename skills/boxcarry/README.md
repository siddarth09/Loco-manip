# Whole-Body Bear-Hug Box Carry on the Unitree G1

<!-- demo video: drag videos/play_model_43499_Boxcarry-G1-Teacher-Eval/rl-video-step-0.mp4 into the GitHub editor here -->

---

## Overview

A learned whole-body manipulation policy for the Unitree G1 humanoid (29 DOF, rubber hands, no
fingers or gripper). The robot walks up to a large box (0.336 × 0.336 × 0.340 m, 1.5–4.5 kg),
squats, lifts it with a **bear hug** (hands, forearms and torso pressing on the box), carries it
and puts it down. The policy runs at 50 Hz and outputs joint position targets for all 29 joints,
tracked by PD actuators in MuJoCo.

There are no fingers, so the box is held by contact force alone, and the whole-body part is
measured rather than assumed: every step logs how many non-hand links (forearms, upper arms,
torso, legs) are touching the box.

The policy is a motion-tracking controller (BeyondMimic-style) trained on human-demonstrated
pick-and-place motions retargeted to the G1, with the box treated as one more body to track.

> **Limitations.** Policy uses privileged simulation state not available on hardware. No student
> distillation performed. No hardware validation performed. All results are in simulation.

---

## Architecture

```
Reference motion (DiPLO, 50 Hz)   →  target joints, body poses, box pose for the current frame
Teacher policy (50 Hz)            →  29 joint position targets
PD actuators (200 Hz physics)     →  joint torques  →  MuJoCo Warp, 4096 parallel envs
```

Asymmetric actor-critic: the critic gets extra privileged information that the actor never sees
(full body state, box velocity, contact forces on the arms and torso).

---

## Robot Model

The G1 model uses **system-identified actuator parameters** from my earlier sysID work on the
real robot (the PLUTO project):

- **Legs:** stiffness, damping, friction loss and armature identified from hardware data.
- **Arms:** per-joint gain scales derived from arm chirp tests (13 of 14 joints credible; the
  outlier, `left_wrist_roll`, is left nominal with a wide randomization range).
- **Waist:** nominal, not identified.

Domain-randomization widths follow the identifiability of each parameter (well-identified
parameters are randomized tightly, poorly identified ones widely).

---

## Policy Details

| | |
|---|---|
| **Algorithm** | PPO (5 epochs, 4 mini-batches, adaptive LR, γ 0.99, λ 0.95, entropy 0.005) |
| **Framework** | mjlab 1.3 + RSL-RL 5.2 + MuJoCo Warp 3.8 |
| **Training envs** | 4096 parallel |
| **GPU** | RTX 5060 laptop (8 GB), ~2.4 GB used |
| **Iterations** | 43,500 total (4 consecutive runs, warm-started) |
| **Training time** | ~55 h wall clock (~4.3 s / iteration) |
| **Actor** | MLP 175 → 1024 → 512 → 256 → 128 → 29, ELU |
| **Critic** | MLP 340 → 1024 → 512 → 256 → 128 → 1, ELU |
| **Policy rate** | 50 Hz |
| **Physics rate** | 200 Hz (dt 5 ms, decimation 4) |
| **Episode** | one reference clip (up to 12 s) |

---

## Reference Data

[DiPLO](https://huggingface.co/datasets/Atarilab/diplo-dataset): G1 bear-hug pick-and-place of a
large box, retargeted from human demonstrations (OMOMO → OmniRetarget) and physically re-solved
with sampling-based trajectory optimization.

- **Selection:** for each motion the lowest-cost physically simulated solve is used, and clips
  with robot–floor or deep hand–box penetration are filtered out.
- **Split by subject:** subject 7 is held out for evaluation and never trained on. Mirror and
  rotation augmentations of a clip always stay on the same side of the split.
- **Not included:** the dataset is gated and its license is not stated, so neither it nor any
  file derived from it is in this repository.

---

## Observation Space

**Actor (175 dims)**

| Component | Dim | Notes |
|---|---|---|
| Reference joint positions + velocities | 58 | current frame of the motion |
| Reference torso orientation (relative) | 6 | 6D rotation |
| Base angular velocity | 3 | noise ±0.2 rad/s |
| Joint positions | 29 | noise ±0.01 rad |
| Joint velocities | 29 | noise ±0.5 rad/s |
| Previous action | 29 | |
| Projected gravity | 3 | |
| Reference box pose (body frame) | 9 | position + 6D rotation |
| **Box pose (body frame)** | 9 | **privileged**: exact simulator state |

**Critic (340 dims):** everything above without noise, plus the reference anchor position, 14 body
positions and orientations, base linear velocity, box linear and angular velocity, and **contact
forces on 9 links** (torso, upper arms, forearms, wrists, hands; 3D each). The real G1 has no
force sensing on its arms or torso, so contact forces are kept out of the actor.

---

## Action Space

```
q_target = q_default + action_scale × policy_output
τ = Kp × (q_target − q) − Kd × q̇
```

| Joint group | Joints | Action scale (rad) | Kp (Nm/rad) | Kd (Nm·s/rad) |
|---|---|---|---|---|
| Hip pitch | 2 | 0.58 | 37.9–38.3 | 2.4 |
| Hip roll | 2 | 0.37–0.38 | 91.7–92.8 | 5.8–5.9 |
| Hip yaw | 2 | 0.64–0.65 | 34.0–34.6 | 2.2 |
| Knee | 2 | 0.41–0.43 | 81.3–84.9 | 5.2–5.4 |
| Ankle pitch / roll | 4 | 0.44–0.58 | 21.5–28.5 | 1.4–1.8 |
| Waist yaw / roll / pitch | 3 | 0.44–0.55 | 28.5–40.2 | 1.8–2.6 |
| Shoulder, elbow | 8 | 0.41–0.46 | 13.6–15.1 | 0.86–0.96 |
| Wrist roll | 2 | 0.44–0.51 | 12.2–14.3 | 0.78–0.91 |
| Wrist pitch / yaw | 4 | 0.07–0.08 | 15.4–17.0 | 0.98–1.08 |

Gains are the identified values (legs) and identified scales on the nominal values (arms).

---

## Reward Function

**Motion tracking**: follow the reference motion.

| Term | Weight | Purpose |
|---|---|---|
| motion_global_root_pos | +1.0 | Pelvis position matches the reference |
| motion_global_root_ori | +0.5 | Pelvis orientation matches the reference |
| motion_body_pos | +1.0 | Body positions match |
| motion_body_ori | +1.0 | Body orientations match |
| motion_body_lin_vel | +1.0 | Body linear velocities match |
| motion_body_ang_vel | +1.0 | Body angular velocities match |
| action_rate_l2 | −0.1 | Smooth actions |
| joint_limit | −10.0 | Stay away from joint limits |
| self_collisions | −10.0 | No limb-to-limb contact |

**Box interaction**: get the box where the reference has it.

| Term | Weight | Purpose |
|---|---|---|
| box_not_lifted | −3.0 | Box is below the reference while the reference is carrying it (0 once at height) |
| box_target_distance | +1.0 | Box position close to the reference box |
| grip | +1.0 | Both arms press inward on the box while it is off the floor |
| squeeze | +0.3 | Inward pressure from both arms during the grasp, box upright and in place |
| multi_link_contact | +0.5 | ≥ 2 non-hand links (forearm, upper arm, torso) on the lifted box |
| success_bonus | +20.0 | Once per episode: box lifted and held within 0.15 m of the reference for 1 s |
| base_stability | −0.05 | Pelvis wobble and tilt away from the reference |
| energy | −2e-4 | Mechanical power Σ\|τ·q̇\| |
| fall | −10.0 | Falling |

Episodes end on a fall, tracking divergence, the box more than 0.75 m from the reference, the box
dropped after a lift, or the end of the clip.

---

## Training Setup

**Episode starts**

- **70 % start before the grasp.** The robot is placed at a random frame before it touches the
  box. The box is shifted ±0.10 m and rotated ±15° relative to the robot, and pushed up to
  0.15 m further away, so the policy has to look at the box instead of replaying the motion.
- **30 % start mid-carry**, with the robot and box at the reference state. The box starts in the
  arms and slides out within ~0.5 s unless the policy squeezes. This is what made lifting
  learnable (see below).

**Box mass curriculum**: 0.4–0.6 → 0.75–1.5 → 1.0–3.0 → 1.5–4.5 kg. A level advances when the box
leaves the floor in ≥ 25 % of pre-grasp episodes.

**Domain randomization**

| Parameter | Range |
|---|---|
| Leg PD gains | ×0.95–1.05 (identified, tight) |
| Waist PD gains | ×0.75–1.25 |
| Arm PD gains | per joint, ×0.60–1.19 overall |
| Joint armature | ×0.5–3.0 |
| Joint friction loss | 0.1–2.5 Nm, per joint group |
| Hip damping | ×0.7–1.3 |
| Actuator delay | 0–20 ms |
| Foot friction | 0.3–1.2 |
| Arm / torso / hand friction | 0.4–1.0 |
| Box friction | 0.4–1.0 |
| Box mass | curriculum, up to 1.5–4.5 kg |
| Pelvis COM offset | ±2.5 cm x, ±5 cm y/z |
| Encoder bias | ±0.01 rad |
| Velocity pushes | every 1–3 s, ±0.5 m/s linear, ±0.5–0.8 rad/s angular |

---

## Results

Training-time metrics (domain randomization on), averaged over the last 100 iterations, counting
**only episodes that started before the grasp**:

| Metric | Value |
|---|---|
| Steps with the box off the floor (lowest corner > 10 cm) | 0.374 |
| Episodes with a successful lift and 1 s hold | 0.520 |
| Steps with ≥ 2 non-hand links on the lifted box | 0.339 |
| Body position tracking error | 3.2 cm |

Learning curve of the final run (pre-grasp episodes; the first three rows are fractions of
steps, success is a fraction of episodes):

| Iterations | Box off floor | Successful lift | ≥ 2 non-hand links while lifted |
|---|---|---|---|
| 26.5k–27.5k | 0.052 | 0.040 | 0.000 |
| 31k–33k | 0.183 | 0.253 | 0.134 |
| 41.5k–43.5k | 0.257 | 0.363 | 0.233 |

(Mean over all logged iterations in each window, without dividing by the pre-grasp share; the
table above it does divide, so its values are higher.)

These are training metrics. The evaluation below is the real test.

### Evaluation

500 episodes per condition, nominal physics (no randomization), every episode starting before the
grasp, fixed seed, **single training seed**, 95% Wilson intervals. Generated by `../../evals`
(full tables: [`evals/results/boxcarry/report.md`](../../evals/results/boxcarry/report.md)).

| Checkpoint | Training clips | Held-out subject (sub7) | Held-out failures |
|---|---|---|---|
| M3-train-004 / 43499 | 311/500 = 0.622 [0.579, 0.663] | 0/500 = 0.000 [0.000, 0.008] | 251 lift, 249 hold |
| **M3-train-005b / 59499** | **499/500 = 0.998 [0.989, 1.000]** | **40/500 = 0.080 [0.059, 0.107]** | 133 lift, 324 hold, 3 carry/place |

Run-to-run GPU nondeterminism moves these counts by about ±5 episodes on the same checkpoint.
Smoothness, training clips: mean squared action change per step 0.58 → 0.43, joint acceleration
RMS 67.1 → 60.3 rad/s² (run 4 → run 5b).

Robustness of M3-train-005b on training clips (box-pose observation corrupted):

| Condition | Success |
|---|---|
| Box-position noise 1 / 2 / 5 / 10 cm | 99.8 / 98.4 / 98.0 / 95.6% |
| Box-pose delay 20 / 60 / 100 / 200 ms | 97.8 / 97.2 / 69.0 / 33.0% |
| Box observation frozen / zeroed | 5.4% / 0.0% |
| Box mass 0.75–1.25 / 5.5–6.5 kg (outside training) | 71.4% / 99.6% |

**The policy does not generalize to a new person.** The box starts inside the training range, so
it is not placement. sub7 moves differently from all three training subjects:

| Reference motion | Training (14 clips) | Held-out sub7 |
|---|---|---|
| Lift starts | 0.85 s (90% by 1.27 s) | **1.66 s** |
| Lift height | 0.79 m (90% ≤ 0.85 m) | **0.89 m** |
| Walking distance | 0.9 m | **1.28 m** |

Run 4 learned the training subjects' timing and height, not a general lift. Run 5 added random
playback speed (0.5–1.25×), wider box placement and box-pose noise: training clips went from 62%
to 99.8%, held-out from 0% to 8%. Timing alone does not close a gap that is also in lift height.

### Next steps

1. **Motion augmentation:** scale lift height (±15%) and loop walking steps for longer carries
   (time-warping is in, as random playback speed); each augmented clip must pass the replay test.
2. **More subjects** from DiPLO if more usable clips exist.
3. Box-pose latency randomization (0–100 ms per episode): the sweep's weak spot (M3-train-006).
4. Second training seed.
5. A depth-camera student distilled from this teacher together with the fridge teacher.

### What didn't work

All runs continue from the previous one's checkpoint.

| Run | Iterations | Change | Outcome |
|---|---|---|---|
| 1 | 0–17.5k | Tracking + box rewards, starts before the grasp, grip reward | Learned the motion; tipped the box onto an edge, never lifted it |
| 2 | 17.5k–22.5k | Squeeze reward before the lift, box-height reward, mass curriculum | Learned to squeeze the box on the floor without lifting it (box off floor 7e-6) |
| 3 | 22.5k–26.5k | Box tracked like a body; penalty for not lifting; contact forces moved to critic | Penalty paid as a constant cost; no lifts |
| 4 | 26.5k–43.5k | **30 % mid-carry starts**; single box-height penalty | Lifts, holds and carries (table above) |

Why runs 1–3 failed: even replaying the reference exactly (robot forced onto the reference
every frame) loses the box in this simulator, most likely because the dataset's hand collision
shapes differ from this G1 model's. A policy starting before
the grasp almost never produced a lift by chance, so no reward on lifting could be learned from.
Starting some episodes with the box already in the arms gave every one of those episodes a
learnable difference between holding and dropping. That is reference-state initialization
(DeepMimic) applied to the end of the task.

---

## Running

### Setup

Linux x86-64 with an NVIDIA GPU (driver supporting CUDA 13). All dependencies are pinned in
`pixi.toml`.

```bash
curl -fsSL https://pixi.sh/install.sh | sh    # once, if pixi is not installed
pixi install                                  # Python 3.12, torch 2.11 (cu130), MuJoCo 3.8, ...
pixi run setup                                # pinned mjlab + PLUTO (identified G1) into external/
pixi run check                                # robot and randomization checks
```

`pixi run setup` also runs automatically before `train`, `play` and `check`.

### Using the environment

```bash
pixi shell                     # activate the env in this terminal (`exit` to leave)
pixi run python <script.py>    # or run one command in the env without activating
pixi run train --run-id <id>   # tasks from pixi.toml: setup, data, check, train, play, eval, sweep, tensorboard
```

`pixi task list` shows all tasks. The env ignores user site-packages (`~/.local`) and any
outer `PYTHONPATH`, so packages from other installs can't leak in.

### Pretrained checkpoint

Download from [Hugging Face](https://huggingface.co/Siddarth09/Carry-Box) (M3-train-005b, iteration
59,499). It contains the ONNX policy, the actor weights, the observation/action layout and the run's
training config.

```bash
pixi run hf download Siddarth09/Carry-Box --exclude "fridge/*" --local-dir checkpoints/carry-box
pixi run play checkpoints/carry-box/actor.pt          # needs the data step below
```

### Data

The DiPLO dataset is gated: accept its terms on Hugging Face and run `pixi run hf auth login` first.

```bash
pixi run data          # download (~6.3 GB) + filter, convert and split into boxcarry/data/motions/
```

### Training

```bash
pixi run train --run-id <id> --max-iters 7000 --wandb --video --video-every-iters 2500
```

| Option | Meaning |
|---|---|
| `--run-id` | run name (required) |
| `--max-iters N` | PPO iterations |
| `--num-envs N` | parallel envs (default 4096) |
| `--seed N` | default 42 |
| `--wandb` | Weights & Biases logging (default TensorBoard) |
| `--video --video-every-iters N` | training clip every N iterations |
| `--resume <run_dir>/model_N.pt` | warm start from a checkpoint |
| `--task Boxcarry-G1-Teacher-Eval` | held-out subject (for evaluation, not training) |

Checkpoints and the resolved config go to `logs/rsl_rl/boxcarry_g1_teacher/<timestamp>_<id>/`.

### Play

```bash
CK=checkpoints/carry-box/actor.pt      # or logs/rsl_rl/boxcarry_g1_teacher/<run>/model_N.pt
pixi run play $CK                                          # viewer, held-out subject
pixi run play $CK --task Boxcarry-G1-Teacher --num-envs 4  # viewer, training clips
pixi run play $CK --viewer viser                           # browser viewer
pixi run play $CK --video --steps 1500                     # headless 30 s mp4
```

Play has no randomization and no mid-carry starts: every episode starts before the grasp.

### Evaluate

```bash
pixi run eval --ckpt $CK                                              # held-out subject, 500 episodes
pixi run eval --ckpt $CK --task Boxcarry-G1-Teacher --tag <name>       # training clips
pixi run sweep $CK                                                    # noise, delay, ablations, held-out mass
```

Results go to `../../evals/results/boxcarry/<tag>/` and `report.md`; see [`evals/README.md`](../../evals/README.md).

### Monitoring

```bash
pixi run tensorboard
```

Read the `Episode_Metrics/*_pg` metrics. They count only episodes that started before the grasp,
so mid-carry starts can't inflate them. Divide by `Episode_Metrics/pregrasp_start` to get the rate.

---

## File Structure

```
pixi.toml                     pinned environment and tasks (setup, data, check, train, play)
external/                     mjlab and PLUTO, fetched by `pixi run setup` (not committed)
boxcarry/
├── data/
│   ├── diplo.py              DiPLO loading, joint/body order checks, box geometry
│   ├── build_dataset.py      solve selection, penetration filter, conversion, subject split
│   └── split.yaml            train / eval clip lists
├── tasks/
│   ├── __init__.py           task registration (Boxcarry-G1-Teacher, -Eval)
│   ├── env_cfg.py            assembles the environment config
│   ├── cfg/                  scene, command, observations, rewards, terminations, metrics, events
│   ├── config/               boxcarry.yaml (all task parameters), robot.yaml
│   ├── robot.py              identified G1 + arm gain scales
│   ├── motion.py             multi-clip reference command, box-anchored, pre-grasp / mid-carry starts
│   ├── mdp.py                observations, terminations, box state helpers
│   ├── metrics.py            per-episode metrics (contact links, lift, success)
│   ├── dr.py                 per-joint PD gain randomization
│   ├── curriculum.py         box mass curriculum
│   ├── links.py              hand / non-hand link groups
│   └── rl_cfg.py             PPO config
├── rewards/
│   └── box_rewards.py        box interaction rewards
└── scripts/
    ├── setup_external.sh     fetch pinned mjlab + PLUTO
    ├── env.sh                paths and interpreter shared by train.sh / play.sh
    ├── train.sh / train.py   training
    ├── play.sh / play.py     viewer and video
    ├── drop_actor_obs.py     remove an actor input from a checkpoint (warm start after obs change)
    ├── derive_arm_gain.py    arm gain scales from chirp data
    ├── checks/               regression and diagnostic checks
    └── bench/                VRAM benchmark
```

---

## References

- Liao et al., [BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion](https://arxiv.org/abs/2508.08241), 2025
- DiPLO, [Self-distilled Diffusion Planning for Loco-manipulation](https://arxiv.org/abs/2610.24847), and the [DiPLO dataset](https://huggingface.co/datasets/Atarilab/diplo-dataset)
- OmniRetarget, [arXiv:2509.26633](https://arxiv.org/abs/2509.26633)
- Peng et al., [DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills](https://arxiv.org/abs/1804.02717), SIGGRAPH 2018
- Pinto et al., [Asymmetric Actor Critic for Image-Based Robot Learning](https://arxiv.org/abs/1710.06542), RSS 2018
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- [mjlab](https://github.com/mujocolab/mjlab): MuJoCo Warp + RSL-RL training framework
