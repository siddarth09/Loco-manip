# Fridge skill: the short version

> Teach a Unitree G1 to walk up to a fridge, hook the handle, pull the door open, then let go and stand back.
> Everything is in simulation. The full technical log is in [walkthrough_detailed.md](walkthrough_detailed.md).

---

## The whole thing on one page

```mermaid
flowchart LR
    A["Human mocap<br/>(ParaHome)"] --> B["Pick good clips<br/>M0a"]
    B --> C["Turn human into G1<br/>M0b retarget"]
    D["Build a fridge<br/>M0c"] --> E
    C --> E{"Replay test<br/>M0d"}
    E -- "door opens in<br/>≥ 90% of runs" --> F["Training env<br/>M1"]
    F --> G["Train with PPO<br/>M2 (Sid)"]
    G --> H["Eval<br/>500 episodes"]
    H -. "what failed?" .-> F
```

| Step | What it means in plain words | Status |
|---|---|---|
| **M0a** Pick clips | Find recordings of people opening a fridge | ✅ 59 usable clips |
| **M0b** Retarget | Make the G1 do the same motion with its own body | ✅ |
| **M0c** Fridge | A sim fridge with a magnet seal and a handle the robot's hand fits behind | ✅ |
| **M0d** Replay test | Force the robot through the motion: does the door actually open? | ✅ 92.5% (needed 90%) |
| **M1** Training env | Rewards, randomisation, success check | ✅ |
| **M2** Training | PPO learns to do it on its own | ✅ run 1 done · run 2 next |
| **M3** Eval | 500 attempts, failures sorted by phase | ✅ first numbers in |

---

## 1. The data: where the motion comes from

- **ParaHome** is a dataset of people doing chores in a home, recorded with a motion-capture suit.
  It also records how far the fridge door is open in every frame. That's what makes it useful.
- Out of 162 "open refrigerator" moments, **59** are clean: lower door, one hand on the handle, door opens far enough.
- 3 people are kept aside and never used for training. They're the **held-out test**.

## 2. Turning a human into a G1 (retargeting)

The G1 is shorter than the people in the dataset, so we can't just copy their joints.
Instead, for every frame we solve: *"what G1 pose puts the hands, feet and head where the human's were,
with the hand behind the handle?"*

Problems we hit and fixed along the way:

| Problem | Fix |
|---|---|
| The robot stood inside the door's swing | Search for a standing spot where the door misses the robot |
| Joints jumped up to 2 rad between frames | Cap how far a joint can move per frame |
| After letting go, the arm hit the door | End each clip just after release; the policy learns to step back itself |

## 3. The fridge

Built from scratch in MuJoCo:

- **Door:** 4 kg, with hinge friction and damping.
- **Magnet seal:** holds the door shut until you pull with about **40 N**, then lets go.
- **Handle:** a vertical bar with an **8 cm gap** behind it, wide enough for the G1's rubber hand to hook in.
  A real fridge handle gap is 3–5 cm, which the hand wouldn't fit. The write-up has to mention this.

## 4. The replay test: does the motion even work?

Before training anything, we force the robot to follow each clip exactly, with no AI involved,
and check that the door really opens. Each clip runs 16 times with slightly different physics.

**Result: 873 of 944 runs opened the door (92.5%). The bar was 90%, so it passed.**

This test exists because of box carry. There, the reference motion itself dropped the box, and three training runs were wasted before we noticed.

## 5. How the robot learns

The robot gets points for:

| Reward | In plain words |
|---|---|
| Motion tracking | Move like the human did |
| Door tracking | Open the door at the same pace as the human |
| **Hook progress** (×2 since run 3; ×4 and the biggest in runs 1–2) | Every new degree the door opens while your hand is on the handle |
| After the clip | Get your hand out of the handle, stand up straight, don't touch the door |
| Success bonus | Door ≥ 60°, standing, hand free, at the end |

It loses points for falling, jerky motion, hitting joint limits and wasting energy.

Two tricks carried over from box carry:
- **30% of practice runs start with the hand already on the handle**, so it gets lots of practice at the hard part.
- **Randomised physics:** seal strength, hinge damping, door mass and fridge position change every run,
  so it can't memorise one fridge.

## 6. Results so far

> Update (2026-12-18): this section and section 7 describe run 1. Run 2 reached 55% held-out
> and run 3 (M2-train-003, the released policy) 366/500 = 73.2% [69.2, 76.9] held-out; see
> [`../README.md`](../README.md).

**Training run 1** (10,000 iterations, about 10 h): the robot learned to open the door.

**First real eval** (500 attempts each, normal physics, start before touching the handle):

| | Success |
|---|---|
| On the training clips | **25%** |
| On the 3 held-out people | **18%** (really just 2 of 11 clips working) |

**What goes wrong?** Almost never the opening. It's **what comes after**:
the robot leans past 30° once the door is open, and the episode gets cut off.

## 7. What's next

**Training run 2** (about 20 h) changes one rule:
once the door is open, leaning no longer ends the episode early. Only a real fall does.
That gives the robot room to practise letting go and recovering its balance, which run 1 almost never got to do.

After it finishes: rerun the eval and compare against 25% and 18%.

---

## Cheat sheet

```bash
cd system1/skills/fridge
pixi run setup                                   # once

# watch a policy
pixi run play <path/to/model_N.pt>

# train (example: run 2, resumed from run 1)
pixi run train --run-id M2-train-002 --num-envs 4096 --max-iters 19000 --wandb \
  --resume logs/rsl_rl/fridge_g1_teacher/<run 1 dir>/model_9999.pt

# evaluate
pixi run eval --ckpt <path/to/model_N.pt>
```

## Words you'll see

| Word | Meaning |
|---|---|
| **Reference / clip** | The human motion converted to the G1, the thing the robot tries to copy |
| **Retargeting** | Converting human motion to robot motion |
| **Replay test** | Forcing the robot through the clip to check the motion itself works |
| **Pre-contact start (`_pg`)** | A practice run that starts before the hand touches the handle. Only these count for success |
| **Mid-task start** | A practice run that starts with the hand already on the handle |
| **Domain randomisation (DR)** | Changing physics every run so the policy can't overfit |
| **Held-out** | People never used in training, our test set |
| **Termination** | A rule that ends a practice run early (fall, drifting too far from the motion) |
| **Wilson CI** | The ± range on a success rate, honest about sample size |
                                                        
## Head depth camera (for the student, 2026-12-15)

`fridge/tasks/cfg/camera.py` puts a depth camera where the real G1's RealSense D435 sits: on the
torso link, 43 cm up, tilted 48° down (pose copied from Unitree's G1 URDF). 160×90 pixels with
roughly the D435's field of view. It is **not** in the training config yet; only `play.sh --depth-cam`
adds it.

| Command | What you get |
|---|---|
| `fridge/scripts/play.sh <ckpt> --viewer viser --depth-cam` | browser viewer with the live depth feed |
| `fridge/scripts/play.sh <ckpt> --video --steps 1000 --depth-cam` | `head_depth.mp4` (depth on top, colour below; near = bright, beyond 3 m = black) |

## The student: seeing the fridge instead of being told (S1, built 2026-12-16, not trained)

> Update (2026-12-18): students have since been trained (`student/docs/experiment_log.md`). The
> custom DAgger loop (S1-train-001) was stopped; S1-train-002 (rsl_rl Distillation, model_2999)
> scores 92/500 = 18.4% [15.2, 22.0] held-out. The two-teacher student S2M-train-002 (model_20000)
> scores fridge 222/500 = 44.4% [40.1, 48.8], box carry 53/500 = 10.6% [8.2, 13.6].

The teacher policy cheats: every step the simulator tells it exactly where the handle is and how
far the door is open. A real robot doesn't get that. The **student** is a second policy that has to
do the same job from what the robot could actually sense: its own joints and IMU, the motion it is
supposed to copy, and the **head depth camera**.

How it learns (**DAgger**): the student drives the robot, and at every step the teacher (who still
gets the cheat information) says what it would have done. The student is trained to copy that.
Early on the teacher drives most of the time (`beta` = how often the teacher's action is used,
1.0 → 0 over the first 500 iterations), so the student first sees good behaviour, then has to cope
with its own mistakes, which is where copying alone usually breaks.

What the student gets, and why:

| Input | Student | Why |
|---|---|---|
| joints, IMU, gravity, last action | yes | the robot has these |
| the motion to copy (joint targets, phase, which hand) | yes | it comes from the clip, not from the fridge |
| "where the motion's torso should be facing" | yes, but **measured from where the robot started** | the teacher's version is placed using the true fridge position, which would leak it |
| "where the handle is in the motion" | yes, at the standard handle height | from the clip; the randomised ±1 cm handle height is hidden |
| handle position, door angle, contact forces | **no** | that is the cheat information |
| head depth, 64×36 pixels, last 2 frames | yes | the only way left to find the fridge |

The fridge is moved by up to ±5 cm and ±6° every training episode, so the depth image is the only
thing that tells the student where it actually is.

**What the camera sees** (eyeballed on dumped frames): mostly the floor, the robot's own hands and
legs, and the fridge on one side. The camera is tilted 48° down like the real G1's, so the handle
sits near the edge of the picture before the hand gets close. That may make the student's job hard.

Checks done: no cheat inputs in the student's list; a test where only the fridge position changes
shows the student's numbers stay identical while the teacher's and the depth image change; a
3-iteration training run and a 32-episode eval ran end to end (scores meaningless at 3 iterations,
not reported). Speed numbers: [student_benchmark.md](student_benchmark.md).

```bash
cd system1/skills/fridge
PYTHON=/home/sid/bheema_rl_env/bin/python fridge/scripts/train_student.sh --run-id S1-train-001 \
  --num-envs 2048 --max-iters 3000 --wandb
# eval (from the s2 root); --start-dist train turns the fridge offsets on, which is what tests the depth
PYTHON=/home/sid/bheema_rl_env/bin/python evals/run.sh fridge_student --ckpt <student model_N.pt> --start-dist train
PYTHON=/home/sid/bheema_rl_env/bin/python evals/run.sh fridge_student --ckpt <student model_N.pt> --start-dist train --condition zero
```
