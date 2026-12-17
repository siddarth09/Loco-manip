# s2: whole-body skills for the Unitree G1

A library of whole-body reinforcement-learning skills for the Unitree G1 humanoid (**System 1**),
built so that a language-model planner can later chain them into household tasks (**System 2**):
"open the fridge, then carry the box to the table".

Each skill is a PPO policy trained in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) by
tracking human motion capture retargeted to the G1, together with the state of the object it
manipulates. Every skill is evaluated on people it never saw in training, with confidence
intervals, a failure breakdown by phase, and perception-noise and latency sweeps.

> All results are in simulation. Skills use privileged simulation state (object poses,
> articulation states) not available on hardware without perception. No student distillation
> performed. No hardware validation performed.

## Skills

| Skill | What it does | Held-out success (500 episodes) | Details |
|---|---|---|---|
| **Fridge-door opening** | Hooks the handle with one hand, breaks the seal, swings the door past 60°, steps back | **366/500 = 0.732** [0.692, 0.769]: 8 of 11 held-out clips | [skills/fridge](skills/fridge/README.md) |
| **Bear-hug box carry** | Picks up a 34 cm box with hands, forearms and torso, carries it, puts it down | **40/500 = 0.080** [0.059, 0.107] on the held-out subject (499/500 on training clips) | [skills/boxcarry](skills/boxcarry/README.md) |
| Pick and place | Two-handed carry of ParaHome objects (pot, laptop, cutting board, ...) | data audit only | [skills/pickplace](skills/pickplace/docs/walkthrough.md) |

Single training seed per skill, nominal physics, every episode starting before contact. The full
evaluation tables and plots are in [`evals/results`](evals/results); how they are produced is in
[`evals/README.md`](evals/README.md).

### Pretrained policies

All policies are on Hugging Face at
[huggingface.co/Siddarth09/Carry-Box](https://huggingface.co/Siddarth09/Carry-Box). Each folder holds
the ONNX actor (observation normalizer built in), the actor weights, the observation/action layout
(`io_layout.json`) and the run's resolved training config (`params/`).

| Skill | Location in the HF repo | Checkpoint |
|---|---|---|
| Bear-hug box carry | repository root | M3-train-005b, iteration 59,499 |
| Fridge-door opening | `fridge/` | M2-train-003, iteration 47,997 |

```bash
hf download Siddarth09/Carry-Box --exclude "fridge/*" --local-dir checkpoints/carry-box   # box carry
hf download Siddarth09/Carry-Box --include "fridge/*" --local-dir checkpoints/carry-box   # fridge
```

## Where things stand

- **Fridge** generalizes to 2 of 3 held-out people completely. The 3 failing clips all come from
  one person, and 2 of them are references where the human never opened the door to 60°.
  It tolerates 5 cm of noise on the handle pose (66%), but not latency beyond about 60 ms.
  Zeroing the door observation drops success to 0%, so the policy does use the door's state.
- **Box carry** solves the training motions (499/500) and is smoother after run 5, but a new person
  is still hard (8%). The held-out subject lifts later, higher and walks further than anyone in
  training; random playback speed helped a little. Noise on the box pose costs little (95.6% at
  10 cm); latency does (69% at 100 ms), which the next run randomizes.
- **Depth student** (`student/`): DAgger distillation of the fridge teacher into a policy that sees
  only head depth and proprioception. Training in progress; no student result yet.

## Next

1. A **depth student**: one policy that sees only the G1's head depth camera (placed at the real
   RealSense D435 mount) and proprioception, distilled from the fridge teacher first and the
   box-carry teacher once it generalizes.
2. Box-carry generalization; second training seeds; observation-delay randomization.
3. The System 2 planner: Claude calling skills as tools, with success/failure fed back for
   replanning, deployed in RoboCasa kitchens.

## Getting started

Linux x86-64 with an NVIDIA GPU (driver for CUDA 13). Each skill has its own pinned
[pixi](https://pixi.sh) environment:

```bash
curl -fsSL https://pixi.sh/install.sh | sh      # once
git clone https://github.com/siddarth09/Loco-manip.git && cd Loco-manip
cd skills/fridge                                # or skills/boxcarry
pixi run setup                                  # pinned mjlab + PLUTO (identified G1) into external/
pixi task list                                  # train, play, eval, sweep, export, ...
```

Each skill README covers data download, training, playback and evaluation.

## Layout

```
skills/
  fridge/      fridge-door opening (ParaHome)
  boxcarry/    bear-hug box carry (DiPLO)
  pickplace/   two-handed pick and place (planned; data audit)
student/       depth student distilled from the skill teachers (DAgger)
evals/         shared evaluation harness, results and reports
```

## Data and licenses

- **ParaHome** (fridge, pick and place): Kim et al., CVPR 2025, CC BY-NC-SA 4.0. Non-commercial.
- **DiPLO** (box carry): gated on Hugging Face; license not stated.
- No dataset files or retargeted motions are included in this repository; each skill README
  explains how to download and convert them.
- Robot: Unitree G1 model from mjlab, with leg actuators identified on hardware in
  [PLUTO](https://github.com/siddarth09/pluto). Arms use identified gain scales; the waist is nominal.

## Authorship

Design, experiments and evaluation by Siddarth Dayasagar. Developed with Claude Code as a coding
assistant.
