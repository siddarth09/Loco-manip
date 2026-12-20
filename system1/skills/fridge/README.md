# Fridge-Door Opening on the Unitree G1

A whole-body RL policy that walks up to a fridge, hooks the door handle with one hand, breaks the
magnetic seal, swings the door past 60°, lets go and steps back to a standing pose. Trained with
PPO in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) by tracking human fridge-opening
motions from [ParaHome](https://github.com/snuvclab/ParaHome), retargeted to the G1, together with
the door's hinge angle.

**Simulation only.** The policy reads privileged simulation state (handle pose, hinge angle).
Student policies were distilled in simulation only (see `../../student/`). No hardware validation
has been done.

Pretrained policy: [huggingface.co/Siddarth09/Carry-Box](https://huggingface.co/Siddarth09/Carry-Box) (`fridge/`)

---

## Results

500 episodes per condition, nominal physics, every episode starting before contact, fixed seed,
**single training seed**, 95% Wilson intervals. Full tables:
[`evals/results/fridge/report.md`](../../evals/results/fridge/report.md).

| Checkpoint | Held-out participants (11 clips) | Training clips |
|---|---|---|
| Run 1 (10k iterations) | 88/500 = 0.176 [0.145, 0.212] | 124/500 = 0.248 |
| Run 2 (29k) | 274/500 = 0.548 [0.504, 0.591] | 410/500 = 0.820 |
| **Run 3 (48k, released)** | **366/500 = 0.732 [0.692, 0.769]** | **500/500 = 1.000** |

Sensitivity of run 3 on held-out clips (noise and delay applied to the handle and door
observations only):

| Condition | Success | Condition | Success |
|---|---|---|---|
| nominal | 0.732 | | |
| noise 1 cm | 0.730 | delay 20 ms | 0.672 |
| noise 2 cm (trained level) | 0.720 | delay 60 ms | 0.656 |
| noise 5 cm | 0.662 | delay 100 ms | 0.484 |
| noise 10 cm | 0.552 | delay 200 ms | 0.272 |
| door obs frozen | 0.000 | seal 1.4–1.6× (beyond training) | 0.630 |
| door obs zeroed | 0.000 | damping 2.5–3.5× (beyond training) | 0.722 |

- **The policy uses the door observation.** Freezing or zeroing it gives 0%, so it is not
  replaying the motion blind.
- **Noise degrades gracefully; delay does not.** Delay was never randomized in training.

### Failures

The nominal eval is deterministic, so each held-out clip either always works or never does:
**8 of 11 clips succeed (100%), 3 fail (0%)**, all from one participant (p21). All three end by
the reference-tracking termination before the door opens.

| Clip | Phase | What happens |
|---|---|---|
| s110_5601 | approach | terminated 0.34 s into every episode; failed the same way in all three runs (likely a reference problem) |
| s108_573 | pull | hooks the handle, never breaks the seal, cut off at ~3.8 s. The human's door ends at 59.1°, below the success line |
| s110_3720 | pull | same as above. The human's door ends at 52.3° and is closing |

The last two were flagged at retargeting time: following the human exactly cannot meet the 60°
criterion. They are kept in the held-out set and counted as failures.

### What changed between runs

| Run | Change | Effect |
|---|---|---|
| 1 | Tracking + door-angle + hook-progress rewards, 30% mid-task starts | Opens the door, then most episodes are cut off by the tracking termination while leaning |
| 2 | Tracking termination switched off once the door reaches 60° | Cut-offs became real falls, then the policy learned to recover (held-out 18% → 55%) |
| 3 | Balance rewards up (upright 0.5→2, posture 0.5→1, fall −10→−50), hook reward 4→2, start offset ±5 cm / ±6°, noise on handle/door obs, wider seal/damping/mass | Training clips: falls after opening 90 → 0 of 500; held-out 55% → 73% |

---

## Method

| | |
|---|---|
| Robot | 29-DOF G1, rubber hands (one capsule per hand, no fingers); legs system-identified (PLUTO), identified arm gain scales, nominal waist |
| Fridge | Our MJCF: door on a revolute hinge, damping, magnetic seal as a breakaway torque near closed, **widened handle** (≥ 8 cm gap so the hand capsule can hook it; real handles are 3–5 cm) |
| Data | 43 training clips from 26 ParaHome participants; 3 participants (11 clips) held out, chosen by a fixed rule before training |
| Retargeting | Own IK (mink) from ParaHome joint positions, solved in the fridge frame, with a placement search so the robot is clear of the door's swing |
| Actor obs (181) | Tracking command and proprioception, reference handle pose and door angle, active hand, **door angle and handle pose (privileged)**, phase |
| Critic | Actor obs + hinge velocity and torque, hand–handle and robot–door contact forces, randomized physics parameters |
| Action | 29 joint position targets at 50 Hz |
| Episode | Reference clip, then a 2 s free phase with no tracking: let go, stay clear of the door, return to standing |

### Rewards (weights)

| Term | Weight | Term | Weight |
|---|---|---|---|
| root position / orientation tracking | 1.0 / 0.5 | free phase: hand out of the handle gap | 1.0 |
| body position / orientation tracking | 1.0 / 1.0 | free phase: robot–door contact | −1.0 |
| body linear / angular velocity tracking | 1.0 / 1.0 | free phase: posture | 1.0 |
| door angle tracking | 1.0 | free phase: upright | 2.0 |
| hook progress (door opening while hooked) | 2.0 | door below 60° in free phase | −1.0 |
| success bonus (once) | 200 | door pushed closed | −1.0 |
| fall | −50 | base stability | −0.15 |
| action rate | −0.1 | joint limits / self collisions | −10 / −10 |
| energy | −2e-4 | | |

Randomized: start offset, handle/door observation noise, seal strength, hinge damping, door mass,
handle height, foot and arm friction, actuator delay and gains, pushes.

---

## Running

Linux x86-64, NVIDIA GPU with a driver for CUDA 13. Everything is pinned in `pixi.toml`.
The repository must be cloned whole: the retargeting reuses `skills/boxcarry/boxcarry/data/diplo.py`
and the evals live in `../../evals`.

```bash
curl -fsSL https://pixi.sh/install.sh | sh     # once
cd system1/skills/fridge
pixi run setup                                 # pinned mjlab + PLUTO (identified G1) into external/
```

### Pretrained policy

```bash
pixi run hf download Siddarth09/Carry-Box --include "fridge/*" --local-dir checkpoints/carry-box
```

Playing or evaluating needs the retargeted clips (the reference motion is part of the policy's
input), so run the data step once.

### Data (ParaHome)

ParaHome is CC BY-NC-SA 4.0. Download it from the [ParaHome repository](https://github.com/snuvclab/ParaHome)
and unpack `metadata.json`, `joint_info.pkl`, `scan/` and `seq/` into `data/parahome/raw/`. Then:

```bash
pixi run -e retarget audit       # find fridge-opening segments
pixi run -e retarget retarget    # IK retarget all clips + gates (writes fridge/data/motions/)
pixi run -e retarget replay      # replay test: forced reference must open the door
pixi run check                   # env wiring checks
```

The `retarget` environment is CPU-only (mink, MuJoCo); training uses the default environment.

### Train

```bash
pixi run train --run-id <id> --num-envs 4096 --max-iters 10000 --wandb --video --video-every-iters 2500
pixi run train --run-id <id> --max-iters 19000 --resume logs/rsl_rl/fridge_g1_teacher/<run>/model_N.pt
```

About 3.8 s per iteration at 4096 envs on an RTX 5060 laptop GPU (8 GB). Checkpoints every 500
iterations in `logs/rsl_rl/fridge_g1_teacher/<timestamp>_<id>/`, with the resolved config.

### Play

```bash
CK=checkpoints/carry-box/fridge/actor.pt       # or logs/.../model_N.pt
pixi run play $CK                               # MuJoCo viewer, held-out clips
pixi run play $CK --task Fridge-G1-Teacher      # training clips
pixi run play $CK --viewer viser --depth-cam    # browser viewer with the head depth camera feed
pixi run play $CK --video --steps 1500          # headless 30 s mp4
```

Play uses nominal physics and starts every episode before contact. The green transparent robot is
the reference motion. `--depth-cam` adds a camera at the real G1's RealSense D435 mount (not used
by the policy; it is for the planned depth student).

### Evaluate

```bash
pixi run eval --ckpt $CK                                          # held-out clips, 500 episodes
pixi run eval --ckpt $CK --task Fridge-G1-Teacher --tag <name>    # training clips
pixi run sweep $CK                                                # noise, delay, ablations, held-out physics
```

Results: `../../evals/results/fridge/<tag>/` and `report.md`. See [`evals/README.md`](../../evals/README.md).

### Monitor

```bash
pixi run tensorboard
```

`Episode_Metrics/*_pg` count only episodes that started before contact. Divide by
`Episode_Metrics/precontact_start` (about 0.70) to get the rate.

---

## Next steps

1. Inspect the three failing held-out references; fix the retargeting of s110_5601.
2. Randomize observation delay in training (the weak spot in the sweep).
3. Second training seed.
4. **Depth student:** improve the students distilled from this teacher (they see only the head
   depth camera and proprioception). Fridge-only S1-train-002: 92/500 = 18.4% [15.2, 22.0]
   held-out; two-teacher S2M-train-002 (model_20000): fridge 222/500 = 44.4% [40.1, 48.8]. See
   `../../student/docs/experiment_log.md`.
5. Port the fridge to RoboCasa assets for the s2 planner.

---

## Layout

```
fridge/
  assets/    fridge MJCF, seal model, G1 model path
  data/      ParaHome audit, IK retarget, retarget gates, train/held-out split
  tasks/     mjlab task: motion command, observations, rewards, terminations, metrics, DR, camera
  scripts/   train / play / export, env checks, replay test, VRAM benchmark
docs/        experiment log, walkthrough (plain and detailed), retarget and replay reports
```

## Citation

Data: Kim et al., *ParaHome: Parameterizing Everyday Home Activities Towards 3D Generative
Modeling of Human-Object Interactions*, CVPR 2025 (CC BY-NC-SA 4.0). Derived motions are not
included in this repository.
