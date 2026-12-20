# s2: whole-body skills for the Unitree G1

A library of whole-body reinforcement-learning skills for the Unitree G1 humanoid (**System 1**),
and a planner that chains them into household tasks (**System 2**): you type "open the fridge,
then bring the box next to it", a local LLM turns it into skill calls, and the G1 walks, opens the
fridge and carries the box in a simulated RoboCasa kitchen.

Each skill is a PPO policy trained in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) by
tracking human motion capture retargeted to the G1, together with the state of the object it
manipulates. Every skill is evaluated on people it never saw in training, with confidence
intervals, a failure breakdown by phase, and perception-noise and latency sweeps.

> All results are in simulation. Skills and the planner use privileged simulation state
> (object poses, articulation states) not available on hardware without perception. Student
> policies were distilled in simulation only. No hardware validation performed.

## Skills

| Skill | What it does | Held-out success (500 episodes) | Details |
|---|---|---|---|
| **Fridge-door opening** | Hooks the handle with one hand, breaks the seal, swings the door past 60°, steps back | **366/500 = 0.732** [0.692, 0.769]: 8 of 11 held-out clips | [system1/skills/fridge](system1/skills/fridge/README.md) |
| **Bear-hug box carry** | Picks up a 34 cm box with hands, forearms and torso, carries it, puts it down | **18/500 = 0.036** [0.023, 0.056] placed on the held-out subject (41/500 carried); training clips **433/500 = 0.866** [0.833, 0.893] placed (498/500 carried). Current teacher M3-train-007b | [system1/skills/boxcarry](system1/skills/boxcarry/README.md) |
| Pick and place | Two-handed carry of ParaHome objects (pot, laptop, cutting board, ...) | data audit only | [system1/skills/pickplace](system1/skills/pickplace/README.md) |
| Push-door opening | Push a room door open | not started | [system1/skills/door](system1/skills/door/README.md) |

Single training seed per teacher, nominal physics, every episode starting before contact. Box-carry
success requires the put-down: at the clip end the box's lowest corner is below 0.05 m, within
0.15 m of the reference end position. "Carried" is the earlier definition without that check.
The full evaluation tables and plots are in [`system1/evals/results`](system1/evals/results); how
they are produced is in [`system1/evals/README.md`](system1/evals/README.md).

### Pretrained policies

All policies are on Hugging Face at
[huggingface.co/Siddarth09/Carry-Box](https://huggingface.co/Siddarth09/Carry-Box). Each folder holds
the ONNX actor (observation normalizer built in), the actor weights, the observation/action layout
(`io_layout.json`) and the run's resolved training config (`params/`).

| Skill | Location in the HF repo | Checkpoint |
|---|---|---|
| Bear-hug box carry | repository root | M3-train-005b, iteration 59,499: carries but does not put the box down (M3-train-007b not uploaded yet) |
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
- **Box carry**: the current teacher M3-train-007b puts the box down on 433/500 = 86.6%
  [83.3, 89.3] of training-clip episodes, but only 18/500 = 3.6% [2.3, 5.6] on the held-out
  subject. Runs 5b and 6 had looked solved on training clips (499/500 and 500/500), but those were
  carry-only numbers: they never put the box down (run 6: 0/500 placed). Run 7b resumes run 4 and
  adds a put-down reward. The held-out subject lifts later, higher and walks further than anyone in
  training; generalizing to a new person is the open problem. Noise on the box pose cost run 5b
  little (95.6% carried at 10 cm); latency cost it a lot (69% at 100 ms), so run 6 randomized
  box-pose delay.
- **Depth students** (`system1/student/`): policies that see only head depth and proprioception, distilled
  from the teachers (rsl_rl Distillation). Fridge-only student S1-train-002: 92/500 = 18.4%
  [15.2, 22.0] held-out. One student from both teachers, S2M-train-002 (model_20000): fridge
  222/500 = 44.4% [40.1, 48.8], box carry 53/500 = 10.6% [8.2, 13.6] carried (its box teacher is
  run 6, which never puts the box down); it plateaued and was stopped at model_24000.
  S2M-train-003 (GRU student with an auxiliary object-state head), model_12000: fridge 105/500 =
  21.0% [17.7, 24.8], box carry 19/500 = 3.8% [2.4, 5.9] carried; stopped (it overfits the
  training clips). The live demo uses the teachers, not a student.
- **System 2** ([`system2/README.md`](system2/README.md)): skill registry, runtime with
  preconditions and limits, a Claude tool-use planner (tested with a mock client only; no real API
  calls yet), a scripted baseline and VLM scene description. The **live demo**
  ([`system2/docs/live.md`](system2/docs/live.md)) runs one G1 in a RoboCasa kitchen: a local
  Ollama LLM plans, a local VLM finds the fridge and box in rendered views, and the walk, fridge
  and box-carry policies execute. Scripted chain, one fixed layout, two fixed clips, nominal
  physics: 40/40 episodes over two seeds (10/10 and 30/30). Planner + VLM: two recorded runs,
  each with all 5 calls successful; other task phrasings are untested. The skills act on
  simulation state, not on the VLM's positions.

## Next

1. Box-carry generalization to new people (height-scaled references, more subjects); second
   training seeds.
2. A depth student distilled from the placing box teacher (M3-train-007b) and the fridge teacher.
3. System 2 at scale: a 100-episode task suite per task family with failure attribution, planner
   comparisons, and skills that start from where the previous one ended in more kitchens.

## Run the live demo

Needs the two teacher checkpoints and the PLUTO walking policy (paths in
`system2/s2sys/live/layout.py`, overridable with `S2_FRIDGE_CKPT`, `S2_BOX_CKPT`,
`S2_PLUTO_WALK_CKPT`), the exported RoboCasa kitchen and a local [Ollama](https://ollama.com)
server. Details and results: [`system2/docs/live.md`](system2/docs/live.md).

```bash
ollama serve &                                   # or: pixi run ollama-serve
ollama pull qwen3-vl:4b && ollama pull qwen3:4b-instruct
export PYTHON=/path/to/venv/bin/python           # env with mjlab; not needed under pixi
system2/scripts/live.sh                          # native viewer; type a task at the prompt
system2/scripts/live.sh --task "open the fridge, then bring the box next to it" \
    --viewer none --video system2/runs/live/live.mp4
system2/scripts/live.sh --perception gt          # skip the VLM, use simulation state
```

Ctrl-C stops the run; a second Ctrl-C exits immediately.

## With pixi

Linux x86-64 with an NVIDIA GPU (driver for CUDA 13). The root [`pixi.toml`](pixi.toml) pins the
training / live stack (Python 3.12, torch 2.11 cu130, MuJoCo 3.8, MuJoCo Warp 3.8, rsl-rl 5.2) and
a separate `robocasa` environment (Python 3.11, RoboCasa, robosuite) used only to export the
kitchen.

```bash
curl -fsSL https://pixi.sh/install.sh | sh                 # once
git clone https://github.com/siddarth09/Loco-manip.git && cd Loco-manip
pixi run setup                                             # pinned mjlab + PLUTO into external/
pixi run -e robocasa robocasa-assets                       # once: RoboCasa kitchen assets
pixi run -e robocasa export-kitchen                        # once: system2/scene/out/live_l3_s3
pixi run ollama-pull                                       # with `pixi run ollama-serve` running
pixi run live                                              # interactive live demo
pixi run live-video --task "open the fridge, then bring the box next to it"
pixi run live-eval --episodes 30 --seed 1 --out system2/runs/live_eval/my_eval
pixi run test                                              # System 2 unit tests, CPU only
pixi run train-boxcarry --run-id <id>                      # or train-fridge
pixi run play-boxcarry <model_N.pt>                        # or play-fridge
pixi run eval boxcarry --ckpt <model_N.pt> --condition nominal
pixi task list
```

Each skill also keeps its own `pixi.toml` (`system1/skills/boxcarry`, `system1/skills/fridge`)
with data download, sweep and export tasks; the skill READMEs cover them.

## Layout

```
system1/          System 1: trained RL skills (each runs at 50 Hz on the G1)
  skills/
    fridge/       fridge-door opening (ParaHome)
    boxcarry/     bear-hug box carry (DiPLO)
    pickplace/    two-handed pick and place (data audit only)
    door/         push-door opening (not started)
  student/        depth students distilled from the skill teachers
  evals/          shared evaluation harness, results and reports
system2/          System 2: scene understanding (VLM), skill runtime, planners, live kitchen demo
  docs/live.md    live demo: how it works, results, limitations
docs/             IEEE-style report
scripts/          setup_external.sh (pinned mjlab + PLUTO for pixi)
pixi.toml         root environment and tasks
```

## Data and licenses

- **ParaHome** (fridge, pick and place): Kim et al., CVPR 2025, CC BY-NC-SA 4.0. Non-commercial.
- **DiPLO** (box carry): gated on Hugging Face; license not stated.
- No dataset files or retargeted motions are included in this repository; each skill README
  explains how to download and convert them. The CSV reports in `system1/skills/fridge/docs/` and
  `system1/skills/pickplace/docs/` are per-clip statistics computed from ParaHome (clip ids, frame
  ranges, distances, pass/fail), not motion data.
- Robot: Unitree G1 model from mjlab, with leg actuators identified on hardware in
  [PLUTO](https://github.com/siddarth09/pluto). Arms use identified gain scales; the waist is nominal.

## Authorship

Design, experiments and evaluation by Siddarth Dayasagar. Developed with Claude Code as a coding
assistant.
