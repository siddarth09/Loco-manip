# boxcarry — G1 whole-body box carry (mjlab, sim only)

Spec: `CLAUDE.md` (read §9 Honesty Rules first). How every file works: `docs/walkthrough.md`.
Runs: `docs/experiment_log.md`. Data: `docs/data_report.md`. Memory: `docs/vram_benchmark.md`.

Environment: `/home/sid/bheema_rl_env` (mjlab 1.3, MuJoCo 3.8, rsl-rl-lib 5.2.0, Py 3.12).
Nothing is installed; `PYTHONPATH` carries this repo and `~/projects25/src` (for `pluto`).

```bash
cd ~/projects25/src/boxcarry
export BC="env -u PYTHONPATH PYTHONPATH=$PWD:$HOME/projects25/src /home/sid/bheema_rl_env/bin/python"
```

## 1. Data (once)

```bash
hf download Atarilab/diplo-dataset --repo-type dataset --local-dir boxcarry/data/diplo   # gated, ~6.3 GB
$BC -m boxcarry.data.build_dataset      # -> boxcarry/data/motions/, split.yaml, docs/data_report.md
```

## 2. Checks (before a long run)

```bash
$BC -m boxcarry.scripts.checks.check_robot          # robot cfg vs PLUTO      -> ALL CHECKS PASSED
$BC -m boxcarry.scripts.checks.check_dr_scope       # per-actuator DR ranges  -> DR SCOPE CHECK PASSED
$BC -m boxcarry.scripts.checks.check_reset          # reset / box offset distribution
$BC -m boxcarry.scripts.checks.render_reference     # reference replay videos -> logs/videos/
```

## 3. Train

```bash
boxcarry/scripts/train.sh --run-id M3-train-001 --seed 42
```

Defaults: task `Boxcarry-G1-Teacher`, num_envs from `boxcarry/tasks/config/boxcarry.yaml`
(set by the M3 VRAM benchmark), 30000 iterations, TensorBoard. Options: `--num-envs N`,
`--max-iters N`, `--task Boxcarry-G1-Teacher-Eval`, `--wandb`, `--video`,
`-- <any mjlab train flag>`. Logs: `logs/rsl_rl/boxcarry_g1_teacher/<stamp>_<run-id>/`
(`params/env.yaml`, `agent.yaml`, `boxcarry.yaml`, `robot.yaml`, `split.yaml`, checkpoints,
tfevents). Before starting, add the run ID to `docs/experiment_log.md`.

```bash
tensorboard --logdir logs/rsl_rl/boxcarry_g1_teacher
$BC -m boxcarry.scripts.checks.check_tb_tags logs/rsl_rl/boxcarry_g1_teacher/<run dir>
```

The whole-body metric is `Episode_Metrics/nonhand_links_in_contact` (per step, episode
mean); during-lift mean = `nonhand_links_x_lifted / box_lifted`.

## Status

M1 (env, robot, VRAM) and M2 (data) and M3 (task) built; no training result exists yet.
Evaluation (M4) is not built. Policy uses privileged simulation state (box pose, contact
forces) not available on hardware.
