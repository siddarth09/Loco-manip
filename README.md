# s2

A skill library for the Unitree G1 (System 1: whole-body RL policies) and an LLM task planner that
chains those skills to complete household tasks (System 2). Simulation only (mjlab / MuJoCo Warp).

## Skills

| Skill | Status |
|---|---|
| [`skills/boxcarry`](skills/boxcarry) | Trained: bear-hug pick-up and carry of a large box from human mocap |
| walk | Planned |
| fridge door | Planned |
| lift varied objects | Planned |
| room door | Planned |

## Environment

```bash
export PYTHON=/path/to/your/venv/bin/python   # mjlab 1.3, MuJoCo 3.8, rsl-rl 5.2, torch (CUDA)
```

See each skill's README for training and playback.
