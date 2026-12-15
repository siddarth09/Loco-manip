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
| **Eval** | 500 attempts on training clips and on a held-out person | ⚠️ 62% vs **0%** |

---

## 1. The robot

- A **29-joint G1** with simple rubber-ball hands. No fingers, so it *has* to hug.
- The leg motor settings come from **PLUTO**, where they were measured on a real G1. That makes the sim robot closer to the real one.
- Arm motors weren't measured, so their strength is randomised more widely.

## 2. The data: DiPLO

- DiPLO is a dataset of people carrying a large box, **already converted to the G1's body**.
- **29 clips from 5 people.** After removing broken ones: **14 training clips from 3 people**
  (each also mirrored left↔right), and **1 person (sub7) held out** for testing.
- The dataset doesn't say how big or heavy the box is. We worked out a **34 cm cube** from the data
  and assume **3 kg**, randomised between 1.5 and 4.5 kg.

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

## 6. What could fix it (not started)

- **Vary the motions themselves:** play clips faster or slower, and lift higher or lower,
  so the robot sees many styles.
- **More people:** add more DiPLO clips if any are usable.
- More training on the same 14 clips would most likely just memorise them better.

---

## Cheat sheet

```bash
cd skills/boxcarry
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
