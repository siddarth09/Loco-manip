# Student experiment log

## S1-train-001 (2026-12-17): custom DAgger loop, stopped

`student/scripts/train.py`, 2048 envs, teacher M2-train-003/model_47997. Teacher-driven episodes with
probability beta, 1 -> 0 over 500 iterations, then the student drives alone.
Stopped by request at iteration ~1750 (last checkpoint model_1749) to switch to rsl_rl's trainer.
At iteration 1269: MSE to teacher 0.019, training success (all episodes, DR on) 0.708; teacher in the
same conditions ~0.98. 18.3k steps/s.

## S1-train-002 (2026-12-17): rsl_rl DistillationRunner

`student/scripts/distill.py` (rsl_rl 5.2 `Distillation`): same env, depth, student network and teacher as
S1-train-001. The student acts from iteration 0 with fixed Gaussian noise (std 0.05); teacher labels
every step; MSE, 2 epochs x 4 gradient steps per iteration (gradient_length 6), lr 5e-4.
2048 envs, 3000 iterations, ~15.0k steps/s (3.3 s/iteration).
Plan: evaluate final checkpoint on Fridge-G1-Student-Eval (500 held-out episodes) next to
S1-train-001/model_1749 and the teacher (366/500); keep one trainer.

### S1-train-001/model_1749 eval (held-out people, nominal physics, pre-contact starts, 500 eps)

| Condition | Success | Failures by phase |
|---|---|---|
| nominal | 47/500 = 9.4% [7.1, 12.3] | approach 90, hook 172, pull 83, after open 108 |
| depth zeroed | 0/500 = 0.0% [0.0, 0.8] | approach 455, pull 45 |

Teacher on the same episodes: 366/500 = 73.2%. The student uses depth (zeroing it drops success to 0)
but is far below the teacher on new people; most failures are at the hook. The 0.708 training success
included mid-task starts and training clips, so it overstated pre-contact performance.

## S1-train-002: rsl_rl DistillationRunner (2026-12-17)

`student/scripts/distill.sh --run-id S1-train-002 --num-envs 2048 --max-iters 3000 --wandb`,
03:47-06:39, 15.0k steps/s. Same env, student network and depth input as S1-train-001;
only the trainer changed (rsl_rl `Distillation`, student acts from iteration 0).

Held-out eval, `model_2999`, 500 episodes:

| Checkpoint | Success | Approach | Hook | Pull | After open |
|---|---|---|---|---|---|
| Teacher M2-train-003/model_47997 | 366/500 = 73.2% [69.2, 76.9] | | | | |
| S1-train-001/model_1749 (custom loop, stopped early) | 47/500 = 9.4% [7.1, 12.3] | 90 | 172 | 83 | 108 |
| **S1-train-002/model_2999 (rsl_rl)** | **92/500 = 18.4% [15.2, 22.0]** | 45 | 142 | 216 | 5 |
| S1-train-002/model_2999, depth zeroed | 0/500 | | | | |

- Not a clean trainer comparison: S1-train-001 stopped at 1750 iterations, S1-train-002 ran 3000.
  The rsl_rl trainer is kept (standard, tested code; equal or better result).
- The student uses depth (zeroed -> 0%) but is 55 points below the teacher.
- Main failure moved to the pull (216): the student hooks the handle but loses it or
  fails to break the seal. Hook failures still 142.
- Next: longer distillation (loss/success still rising at 3000?), check depth resolution
  (36x64) and handle visibility, consider DAgger-style teacher rollouts early.

## S2M-train-001: two-teacher -> one depth student (launched 2026-12-17 ~14:30)

`student/scripts/distill_multi.sh --run-id S2M-train-001 --num-envs 2048 --max-iters 100000 --wandb`
in tmux `multi_student`, log `logs/S2M-train-001.log`.

- Teachers: fridge M2-train-003/model_47997 (held-out 73.2%), box carry M3-train-006/model_65500
  (held-out 16.2%, training clips 100%).
- 1024 fridge + 1024 box-carry envs; rsl_rl Distillation; student obs 173 (shared proprio +
  reference + skill one-hot + 14-wide skill reference slot) + head depth [2, 36, 64].
- save_interval raised 250 -> 1000 (100 checkpoints over the run).
- 10.8k steps/s, 4.5 s/iteration, 3.3 GB; ~125 h (~5.2 days) for 100k iterations.
- Known risk: during the carry the box fills the head camera at near range, so depth carries
  little box-pose information then.
- Plan: held-out evals of both skills every ~10k iterations; stop early if both plateau.

### S2M-train-001 eval at model_5000 (2026-12-17 ~22:30), held-out, 500 episodes

| Skill | Combined student @5k | Teacher | Single-skill student S1-train-002 |
|---|---|---|---|
| Fridge | 97/500 = 19.4% [16.2, 23.1] (approach 50, hook 181, pull 124, after-open 48) | 73.2% | 18.4% |
| Box carry | 13/500 = 2.6% [1.5, 4.4] (lift 229, hold 239, carry/place 19) | 16.2% | n/a |

Training-metric success at the same point: fridge 0.69, box carry 0.52 per pre-contact start;
the held-out gap is large, as with S1. Fridge already matches S1-train-002 at 5k/100k.
Box carry is bounded by its teacher (16%) and loses the box at lift/hold.

## S2M-train-002 — resume of S2M-train-001 at model_14000 (2026-12-18)

- Why: plateau. Training success per pre-contact start over iterations 10.3k → 14.7k: fridge 0.53 → 0.55, box carry 0.39 → 0.40 (box flat since ~10k; teachers ~0.68 / ~0.72). Behaviour loss flat at 0.010.
- Config diff vs S2M-train-001:
  - `distill.learning_rate` 5.0e-4 → 1.5e-4. On resume, the optimizer lr is overridden with the yaml value (`distill_multi.py`).
  - `env_split.fridge` 0.5 → 0.35, so box carry gets 65% of the 2048 envs.
- Same teachers, obs, network and seed. `--max-iters 86000`, ending at iteration 100k. tmux `multi_student`, log `logs/S2M-train-002.log`.
- Planned check: held-out evals for both skills at model_20000.
- Eval at model_20000 (held-out, 500 eps each; 14k–20k ran with the new lr and split):
  - fridge: 222/500 = 44.4% [40.1, 48.8]. Fail phases: approach 92, hook 58, pull 127, after-open 1. At 5k it was 19.4%; teacher 73.2%.
  - box carry: 53/500 = 10.6% [8.2, 13.6]. Fail phases: lift 221, hold 225, carry/place 1. At 5k it was 2.6%; teacher (M3-train-006) 16.2%.
  - Results: `evals/results/multi_student_{fridge,boxcarry}/S2M-train-002-model_20000__nominal`.
- Stopped at model_24000 (2026-12-18 22:40). Training success per pre-contact start over iterations 14.2k → 24.3k: fridge 0.567 → 0.559, box carry 0.432 → 0.446; behaviour loss 0.009 → 0.008. Plateau.

## S2M-train-003 — recurrent student with auxiliary object-state loss (built 2026-12-18)

- Why: box-carry failures at 20k are 446/447 at lift or hold, the phases where the box fills the head camera. The feed-forward student sees only 2 depth frames. Ideas taken from Forget-Me-Not (arXiv 2612.12774): memory, and aux heads predicting privileged state.
- Code:
  - `student/models.py` `DepthGruStudent`: CNN latent + normalized 1D obs → GRU(256) → MLP [512, 256, 128]; aux head MLP [128] on the GRU state. Export not implemented.
  - `student/aux_distillation.py` `AuxDistillation`: rsl_rl Distillation + `aux.weight` × MSE(aux head, obs["aux"]); logs Loss/aux.
  - `multi/env_cfg.py`: `aux` obs group (fridge handle_pose_b 9 + door_angle 1; box box_pose_b 9 + 0), target only, never a student input.
  - `policy.py`: student class from cfg (GRU iff `network.rnn`); old CNN checkpoints load unchanged.
  - `evals/adapters/multi_student.py`: recurrent state zeroed where `episode_length_buf == 0`.
- Config diff vs S2M-train-002: `network.rnn` {hidden_dim 256, num_layers 1}; `aux` {dim 10, hidden_dim 128, weight 0.2}; `distill.gradient_length` 6 → 12; `distill.learning_rate` 1.5e-4 → 5.0e-4 (fresh network). Same teachers, env split (fridge 0.35), depth, obs, seed 42. Trained from scratch.
- Smoke (2048 envs, 80 iterations): about 11k steps/s, 4.8 GB of GPU memory; behaviour loss 0.86 → 0.18, aux loss 0.23 → about 0.05. Resume and both eval adapters work; the old checkpoint S2M-train-002/model_24000 still evaluates.
- Launched 2026-12-18 22:54: `PYTHON=/home/sid/bheema_rl_env/bin/python student/scripts/distill_multi.sh --run-id S2M-train-003 --num-envs 2048 --max-iters 40000 --wandb`, tmux `multi_student`, log `logs/S2M-train-003.log`, run dir `logs/rsl_rl/g1_multi_student/2026-12-18_22-54-00_S2M-train-003`.
- Decision rule: at 10k, compare training success per pre-contact start with S2M-train-001 at the same iteration (fridge 0.53, box carry 0.39), then run held-out evals against S2M-train-002/model_20000 (44.4% / 10.6%).

### S2M-train-003 check at model_12000 (2026-12-19)

Training success_pg at 12.4k: fridge 0.546, box carry 0.480 (S2M-train-002 best: 0.559 / 0.446 at 24k).

Evals, 500 episodes each, `evals/run.sh multi_student_<skill>`:

| Checkpoint | Fridge held-out | Box held-out | Fridge train clips | Box train clips |
|---|---|---|---|---|
| S2M-train-002 model_20000 | 222/500 = 44.4% [40.1, 48.8] | 53/500 = 10.6% [8.2, 13.6] | 497/500 | 442/500 |
| S2M-train-003 model_12000 | 105/500 = 21.0% [17.7, 24.8] | 19/500 = 3.8% [2.4, 5.9] | 500/500 | 475/500 |

Held-out failure phases, 003: fridge approach 88, hook 206, pull 86, after-open 15; box lift 187, hold 293, carry/place 1.

Reading: the GRU + aux student fits the training clips better and generalizes worse. The eval path is not the cause (training-clip evals use the same adapter and reset logic and are near perfect). Most likely the recurrent state lets the student key on clip-specific timing. Held-out rates are also bounded by the teachers (fridge 73.2%, box 16.2%).

Stopped S2M-train-003 on 2026-12-19 after the model_12000 check (overfits the training clips). The best student remains S2M-train-002 model_20000.
