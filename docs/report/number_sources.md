# Number sources for main.tex

Every number in `main.tex`, with the file it came from. Paths are relative to
`/home/sid/projects25/src/s2/`. "L" = line number at the time of writing (2026-12-18). For
`summary.json` files the JSON key is given; CIs are `success.ci95` rounded to 3 decimals, rates
are `success.rate`, k/n are `success.k` / `success.n`. Failure counts are `fail_phase.<phase>.k`.

Abbreviations:
- `BXLOG` = `system1/skills/boxcarry/docs/experiment_log.md`
- `BXRD` = `system1/skills/boxcarry/README.md`
- `BXYML` = `system1/skills/boxcarry/boxcarry/tasks/config/boxcarry.yaml`
- `BXDR` = `system1/skills/boxcarry/docs/data_report.md`
- `FRLOG` = `system1/skills/fridge/docs/experiment_log.md`
- `FRRD` = `system1/skills/fridge/README.md`
- `FRYML` = `system1/skills/fridge/fridge/tasks/config/fridge.yaml`
- `STLOG` = `system1/student/docs/experiment_log.md`
- `STYML` = `system1/student/student/config/student_multi.yaml`
- `EVRD` = `system1/evals/README.md`
- `R/` = `system1/evals/results/`, `RT/` = `system1/evals/results_trainclips/`

## Evaluation results (summary.json)

| Number in report | Source |
|---|---|
| Fridge run 3 held-out 366/500 = 0.732 [0.692, 0.769]; failures approach 45, hook 0, pull 89, after-open 0 | `R/fridge/M2-train-003-model_47997__nominal/summary.json` success, fail_phase |
| 8 of 11 held-out clips at 100%, 3 at 0% | same file, `per_clip` (8 clips k = n; s108_573, s110_3720, s110_5601 k = 0) |
| Fridge run 3 training clips 500/500 = 1.000 [0.992, 1.000] | `R/fridge/M2-train-003-model_47997__trainclips/summary.json` |
| Fridge run 1 held-out 88/500 = 0.176 [0.145, 0.212]; 87/86/41/198 | `R/fridge/M2-train-001-model_9999__nominal/summary.json` |
| Fridge run 1 training 124/500 = 0.248 [0.212, 0.288]; 0/0/16/360 | `R/fridge/M2-train-001-model_9999__trainclips/summary.json` |
| Run 1 training clips: 348 of 360 after-open failures were tracking cut-offs | `R/fridge/report.md` L27 (after_open: tracking 348/500); also FRLOG L161 |
| Fridge run 2 held-out 274/500 = 0.548 [0.504, 0.591]; 45/43/89/49 | `R/fridge/M2-train-002-model_28998__nominal/summary.json` |
| Fridge run 2 training 410/500 = 0.820 [0.784, 0.851]; 0/0/0/90 | `R/fridge/M2-train-002-model_28998__trainclips/summary.json` |
| Fridge sweep: noise 1/2/5/10 cm = 0.730 [0.689,0.767] / 0.720 [0.679,0.758] / 0.662 [0.619,0.702] / 0.552 [0.508,0.595] | `R/fridge/M2-train-003-model_47997__noise0.01`, `__noise0.02`, `__noise0.05`, `__noise0.10` /summary.json |
| Fridge delay 20/60/100/200 ms = 0.672 [0.630,0.712] / 0.656 [0.613,0.696] / 0.484 [0.440,0.528] / 0.272 [0.235,0.313] | `R/fridge/M2-train-003-model_47997__delay20`, `__delay60`, `__delay100`, `__delay200` |
| Fridge freeze 0/500, zero 0/500 = 0.000 [0.000, 0.008] | `R/fridge/M2-train-003-model_47997__freeze`, `__zero` |
| Fridge seal 1.4-1.6 = 0.630 [0.587,0.671]; damping 2.5-3.5 = 0.722 [0.681,0.759]; both 0.644 [0.601,0.685] | `R/fridge/M2-train-003-model_47997__seal1.4-1.6`, `__damping2.5-3.5`, `__seal1.4-1.6_damping2.5-3.5` |
| Box run 4 held-out 0/500 = 0.000 [0.000, 0.008]; 0/251/249/0 | `R/boxcarry/M3-train-004-model_43499__nominal/summary.json` |
| Box run 4 held-out with play actuator delay (0-20 ms) 1/500 = 0.002 [0.000, 0.011]; 0/244/255/0 | `R/boxcarry/M3-train-004-model_43499__nominal__actdelay-play/summary.json`; 0-4 steps = 0-20 ms from EVRD L76-77 |
| Box run 4 training 311/500 = 0.622 [0.579, 0.663]; 0/189/0/0 | `R/boxcarry/M3-train-004-model_43499__trainclips/summary.json` |
| Box run 5b held-out 40/500 = 0.080 [0.059, 0.107]; 0/133/324/3 | `R/boxcarry/M3-train-005b-model_59499__nominal/summary.json` |
| Box run 5b training 499/500 = 0.998 [0.989, 1.000]; 0/0/1/0 | `R/boxcarry/M3-train-005b-model_59499__trainclips/summary.json` |
| Box run 5b training-clip nominal in sweep 500/500 = 1.000 [0.992, 1.000] | `RT/boxcarry/M3-train-005b-model_59499__nominal/summary.json` |
| 499/500 vs 500/500 on the same checkpoint (GPU nondeterminism) | the two files above; BXLOG L656 |
| Box run 6 held-out 81/500 = 0.162 [0.132, 0.197]; 0/89/330/0 | `R/boxcarry/M3-train-006-model_65500__nominal/summary.json` |
| 330 of 419 held-out failures in hold (419 = 500 - 81) | same file, fail_phase.hold.k = 330, success.k = 81 |
| Box run 6 training carried 500/500 = 1.000 [0.992, 1.000] | `R/boxcarry/M3-train-006-model_65500__trainclips/summary.json` |
| Box run 6 training placed 0/500 = 0.000 [0.000, 0.008]; 0/0/0/500 | `R/boxcarry/M3-train-006-model_65500__trainclips_placed/summary.json` (`success`; `success_carry` 500) |
| Box run 4 training placed 307/500 = 0.614 [0.571, 0.656]; 0/189/0/4 | `R/boxcarry/M3-train-004-model_43499__trainclips_placed/summary.json` |
| Box run 7b training placed 433/500 = 0.866 [0.833, 0.893]; carried 498/500 = 0.996 [0.986, 0.999]; 0/0/2/65 | `R/boxcarry/M3-train-007b-model_55000__trainclips_placed/summary.json` (`success`, `success_carry`) |
| Box run 7b held-out placed 18/500 = 0.036 [0.023, 0.056]; carried 41/500 = 0.082 [0.061, 0.109]; 0/182/276/24 | `R/boxcarry/M3-train-007b-model_55000__nominal/summary.json` (`success`, `success_carry`) |
| Run 6 median box lowest corner 0.46 m at clip end; run 7b carried-not-placed median 0.20 m from target | BXLOG (M3-train-006 re-score; M3-train-007b result) |
| Run 7: 43,499 -> 44,297; run 7b: 43,499 -> 55,413 (stopped), evaluated at 55,000 | BXLOG (M3-train-007 stopped; M3-train-007b result) |
| Box run 6 training delay 100 ms 499/500 = 0.998 [0.989, 1.000]; 200 ms 458/500 = 0.916 [0.888, 0.937] | `RT/boxcarry/M3-train-006-model_65500__delay100`, `__delay200` |
| Box 5b held-out sweep: noise 0.078 [0.058,0.105], 0.072 [0.052,0.098], 0.100 [0.077,0.129], 0.106 [0.082,0.136]; delay 0.088 [0.066,0.116], 0.130 [0.103,0.162], 0.166 [0.136,0.201], 0.212 [0.178,0.250]; freeze/zero 0.000 [0.000,0.008]; mass light 0.056 [0.039,0.080], heavy 0.044 [0.029,0.066] | `R/boxcarry/M3-train-005b-model_59499__{noise0.01,noise0.02,noise0.05,noise0.10,delay20,delay60,delay100,delay200,freeze,zero,mass0.75-1.25,mass5.5-6.5}/summary.json` |
| Box 5b training-clip sweep: noise 0.998 [0.989,1.000], 0.984 [0.969,0.992], 0.980 [0.964,0.989], 0.956 [0.934,0.971]; delay 0.978 [0.961,0.988], 0.972 [0.954,0.983], 0.690 [0.648,0.729], 0.330 [0.290,0.372]; freeze 0.054 [0.037,0.077] (27/500); zero 0.000 [0.000,0.008]; mass light 0.714 [0.673,0.752], heavy 0.996 [0.986,0.999] | `RT/boxcarry/M3-train-005b-model_59499__{same tags}/summary.json` |
| Arms-only successes 0 in every box eval; 0/81 run 6 held-out | `arms_only_successes.k` in every box summary.json; `R/boxcarry/M3-train-006-model_65500__nominal` arms_only_successes k 0, n 81 |
| Mean non-hand links while lifted 2.522 (run 6 held-out), 2.926 (run 6 training) | `metrics_mean.nonhand_links_mean_lifted` in `R/boxcarry/M3-train-006-model_65500__nominal` (2.5218...) and `__trainclips` (2.926...) |
| Smoothness training clips: action rate 0.578 -> 0.433; joint-acc RMS 67.1 -> 60.3 | `metrics_mean.action_rate_mean`, `metrics_mean.joint_acc_rms` in `R/boxcarry/M3-train-004-model_43499__trainclips_smooth` and `R/boxcarry/M3-train-005b-model_59499__trainclips`; also BXLOG L639-640 |
| Box nominal eval mass 3.0 kg | `box_mass_kg` in box summary.json files; EVRD L78-79 |
| Eval seed 20261213, 500 envs | `seed`, `num_envs` in every summary.json |
| all_start_precontact true | `checks.all_start_precontact` in every summary.json |
| S1-train-001 it 1749: 47/500 = 0.094 [0.071, 0.123]; 90/172/83/108 | `R/fridge_student/S1-train-001-model_1749__nominal/summary.json` |
| S1-train-001 depth zeroed 0/500; 455/0/45/0 | `R/fridge_student/S1-train-001-model_1749__zero/summary.json` |
| S1-train-002 it 2999: 92/500 = 0.184 [0.152, 0.220]; 45/142/216/5 | `R/fridge_student/S1-train-002-model_2999__nominal/summary.json` |
| S1-train-002 depth zeroed 0/500; 455/45/0/0 | `R/fridge_student/S1-train-002-model_2999__zero/summary.json` |
| S2M-train-001 it 5000 fridge 97/500 = 0.194 [0.162, 0.231]; 50/181/124/48 | `R/multi_student_fridge/S2M-train-001-model_5000__nominal/summary.json` |
| S2M-train-001 it 5000 box 13/500 = 0.026 [0.015, 0.044]; 0/229/239/19 | `R/multi_student_boxcarry/S2M-train-001-model_5000__nominal/summary.json` |
| S2M-train-002 it 20000 fridge 222/500 = 0.444 [0.401, 0.488]; 92/58/127/1 | `R/multi_student_fridge/S2M-train-002-model_20000__nominal/summary.json` |
| S2M-train-002 it 20000 box 53/500 = 0.106 [0.082, 0.136]; 0/221/225/1 | `R/multi_student_boxcarry/S2M-train-002-model_20000__nominal/summary.json` |
| 446 of 447 box student failures at lift or hold | same file: 221 + 225 = 446; 447 = 500 - 53; also STLOG L96 |

## Box carry: data, model, config

| Number | Source |
|---|---|
| 29 largebox clips, 5 subjects, 50 Hz, 8 D4 variants, 232 dirs | `system1/skills/boxcarry/CLAUDE.md` L89, L91; BXDR L7 |
| 104 of 232 dropped: 48 / 40 / 16 / 16 | BXDR L25-30 |
| sub7 held out, 16 dirs, 2 original clips; train 112 dirs | BXDR L34-44; BXLOG L65-66 |
| 64 sampled dirs / 8 originals with a pre-grasp window | BXLOG L165-167 |
| 14 training clips from 3 people | `system1/skills/boxcarry/docs/walkthrough.md` L41; BXRD L257 ("Training (14 clips)") |
| Box half extents [0.168, 0.168, 0.17] m | BXDR L12 |
| Nominal mass 3.0 kg | BXYML L45 |
| Replay at r = 1.0, 512 envs: box_lost 311, box_dropped 77, motion_end 124 | BXLOG L556, L563 |
| Corner tipping raises centre 0.1221 m (> 0.10 m) | BXLOG L233 |
| 29-DoF, 50 Hz policy, 200 Hz physics | BXRD L9-12, L67-68 |
| mjlab 1.3, RSL-RL 5.2, MuJoCo Warp 3.8; RTX 5060 8 GB | BXRD L60, L62 |
| Actor 175 inputs and per-component dims 58/6/3/29/29/29/3/9/9 | BXRD L90-102 |
| Critic 340, contact forces on 9 links | BXRD L66, L104-106 |
| MLP hidden [1024, 512, 256, 128], ELU | BXRD L65-66 |
| PPO 5 epochs, 4 mini-batches, gamma 0.99, lambda 0.95, entropy 0.005 | BXRD L59 |
| 4096 envs | BXRD L61; BXYML L11 |
| Reward weights and stds (Table II) | BXYML L110-133 |
| Earlier action_rate -0.1 and no joint_acc term | BXLOG L623-624; BXYML L116-117 comments |
| Live edit 1.0 -> 1.5 (root pos, body pos) in run 6 | BXLOG L696-697 |
| Body-pos error 0.056 -> 0.055, joint error 1.177 -> 1.185 | BXLOG L704, L706 |
| success_bonus 1 s, 0.15 m | BXYML L132 |
| Box offsets +-0.10 m, +-15 deg, 0-0.15 m away | BXYML L26-34 |
| 70% / 30% starts; carry_start_prob 0.3 | BXYML L23; BXRD L173-176 |
| Mass curriculum: advance at 25%; run-4 levels 0.4-0.6 ... 1.5-4.5 kg; run 5 levels [1.5,4.5], [1.3,5.3] | BXYML L54-56; BXRD L180-181 |
| Robustness levels 0/0.25/0.5/0.75/1, advance 0.40, fallback 2000 it | BXYML L97-102 |
| L = 1: rate U(0.5, 1.25), offsets +-0.15 m, +-25 deg, 0-0.25 m, noise 0.02 m / 0.035 | BXYML L85-92; BXLOG L605 |
| Run 6 box-pose delay U{0..5} steps, 0-100 ms | BXLOG L666-667; BXYML L95 |
| DR table (gains, armature, friction loss, hip damping, frictions, pushes every 1-3 s) | BXRD L185-200 |
| Actuator delay 0-4 (run 4), 0-6 (run 5 on) | BXYML L72; BXLOG L545 |
| Final mass range 1.3-5.3 kg | BXYML L48 |
| Terminations: 0.35 m, 1.0 rad, 0.75 m, 0.20 m | BXYML L139-145 |
| Run 1: last TB it 17946, checkpoint 17500, tilt > 0.3 rad fraction 0.9747 | BXLOG L215, L230-231 |
| Run 2: 17500-22499; off_floor 7.1e-6 vs >= 0.05 | BXLOG L442-446 |
| Run 2 first launch aborted at ~17716 | BXLOG L346 |
| Run 3: 22499 -> ~26700, checkpoint 26500, penalty -0.375 -> -0.401 | BXLOG L481-482 |
| Run 4: 26500 -> 43499; last-100-it pre-grasp metrics 0.374 / 0.520 / 0.339 | BXLOG L505-510 |
| Run 4 penalty -3.0 | BXLOG L492 |
| Run 5 stopped at 53227 (checkpoint 53000); 5b to 59499 | BXLOG L622, L635 |
| Run 6 stopped at 65,553, eval model_65500 | BXLOG L712 |
| sub7 lift 1.66 s vs 0.85 s; height 0.89 vs 0.79 m; walk 1.28 vs 0.9 m | BXRD L259-261 |
| 6 box-carry runs, 3 fridge runs (status table) | BXLOG run entries M3-train-001..006; FRLOG M2-train-001..003 |

## Fridge: data, model, config

| Number | Source |
|---|---|
| 162 segments, 59 usable, 28 right / 31 left | FRLOG L5-6 |
| Joint step cap 0.15 rad per frame | FRLOG L62, L68 |
| Seven retargeting passes (v1-v7) | FRLOG L45-87 (M0b v1 ... v7) |
| Clips end at release + 0.1 s | FRLOG L89 |
| Held-out p11, p21, p29; 11 clips | FRLOG L52; FRRD L76 |
| 43 training clips, 26 participants | FRRD L76 |
| Breakaway 40.7 N at the handle | FRLOG L11 |
| Handle gap >= 8 cm; real 3-5 cm | `system1/skills/fridge/CLAUDE.md` L19; FRRD L75 |
| Replay 873/944 = 92.5%, gate 90%, 16 runs per clip | FRLOG L92; `system1/skills/fridge/docs/walkthrough.md` L66-69 |
| Actor 181 inputs | FRRD L78; FRLOG L97 |
| Free phase 2 s | FRYML L14 |
| Success: door >= 60 deg, pelvis z > 0.55 m, tilt < 30 deg | FRYML L25, L33-34 |
| Fridge reward weights (Table IV) | FRYML L64-89 |
| Mid-task start 0.3 | FRYML L17 |
| DR: seal 0.6-1.35, damping 0.5-2.4, door mass 0.75-1.75, handle +-1 cm, placement +-5 cm / +-6 deg, delay 0-4, leg 0.95-1.05, waist 0.75-1.25, foot 0.3-1.2 | FRYML L23-24, L38-47 |
| Obs noise 2 cm, 0.035, 0.044 rad | FRYML L58-60 |
| Tracking termination off after 60 deg | FRYML L96; FRLOG L168 |
| Run 1 10k iterations; run 2 to 28,998; run 3 to 47,997 | FRLOG L142, L152; checkpoint ids in `ckpt_id` of the fridge summary.json files |
| Run 3 changes: upright 0.5 -> 2, posture 0.5 -> 1, fall -10 -> -50, hook 4 -> 2 | FRLOG L178-179; FRRD L66 |
| s110_5601 terminated 0.34 s in; human door 59.1 deg and 52.3 deg | FRRD L53-55; FRLOG L203 |

## Evaluation protocol

| Number | Source |
|---|---|
| Wilson 95% interval, z = 1.959963984540054 | `system1/evals/core/stats.py` |
| Delay 20/60/100/200 ms = 1/3/5/10 steps | EVRD L152 |
| Noise: 1 deg per cm of s | EVRD L151 |
| Held-out physics mass 0.75-1.25, 5.5-6.5 kg; seal 1.4-1.6; damping 2.5-3.5 | EVRD L162-164 |
| Contact threshold 1 N; off floor 0.10 m; hold 0.15 m / 1 s | EVRD L112-115, L104-105 |
| Box held-out = 16 dirs, 2 demonstrations; fridge = 11 clips | EVRD L85-91 |
| Upright thresholds (0.55 m, 30 deg) | EVRD L124 |

## Student

| Number | Source |
|---|---|
| Depth 2 frames, 36 x 64, 0.05-3 m, noise 0.01 m, dropout 0.02 | STYML L27-36 |
| CNN [16, 32, 32], kernels [5, 3, 3], stride 2; MLP [512, 256, 128] | STYML L38-49 |
| 14-wide skill slot | STYML L22 |
| Student noise std 0.05; MSE | STYML L66-67; STLOG L14-15 |
| Teachers fridge model_47997, box model_65500 | STYML L8-14; STLOG L59-60 |
| S1-train-001: beta 1 -> 0 over 500 it, stopped ~1750 | STLOG L5-7 |
| S1-train-002: 3000 iterations | STLOG L16 |
| S2M-train-001: 1024 + 1024 envs | STLOG L61 |
| lr 5e-4 (S2M-001) -> 1.5e-4 (S2M-002); box gets 65% of 2048 envs; resumed at 14000 | STLOG L80, L84-85 |
| S2M-002 stopped at 24000; success 0.567 -> 0.559 (fridge), 0.432 -> 0.446 (box), 14.2k -> 24.3k; loss 0.009 -> 0.008 | STLOG L92 |
| S2M-train-003: GRU 256, 1 layer; aux MLP [128], dim 10, weight 0.2; gradient_length 12; lr 5e-4; fridge split 0.35; seed 42 | STYML L17, L46-58, L63-64; STLOG L98, L103 |
| Aux targets 9 + 1 (fridge), 9 + 0 (box) | STLOG L100; STYML L54 |
| Export not implemented | `system1/student/student/models.py` L71-75 |
| RealSense D435 mount | `system1/skills/fridge/docs/walkthrough.md` L149-151 |

## Numbers deliberately left out

- Compute times (about 55 h for box carry, s/iteration): the box-carry README's 55 h covers 4 runs only and is out of date. Left out to avoid an inconsistent total.
- S2M-train-003 smoke-run loss values: these come from a smoke run, not a result, and they are approximate ("about"). Left out.
- Run-3 fridge training-time success numbers and the M3-train-006 health-check curves: these are approximate training-curve readings ("~"). Left out.
| 14 arm joints measured; 13 credible (0.86--1.06); left_wrist_roll nominal, DR 0.60--1.05 | system1/skills/boxcarry/boxcarry/assets/arm_gain_scale.json (joints.*.installed, .credible); system1/skills/boxcarry/docs/walkthrough_detailed.md L95-L105 |
