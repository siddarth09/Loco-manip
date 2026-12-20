# Fridge skill — walkthrough

Running reference for what was built, why, and how to check it. Newest milestone at the bottom.

## M0a — data audit

**Data:** ParaHome (CC BY-NC-SA 4.0). Downloaded to `data/parahome/raw/` (git-ignored):
`metadata.json`, `joint_info.pkl`, `scan.zip` (object meshes), `seq.zip` (per-sequence body,
hand, object poses, joint states, text annotations), `smplx_seq.zip` (SMPL-X fits, unused).

**Articulation (from `joint_info.pkl`):** `refrigerator` has two revolute parts, `part1` and `part2`,
sharing one axis and pivot.

**Format (checked in the files):** 30 fps (875,395 frames / 486 min = 30.02). `joint_positions.pkl`
is (T, 73, 3) world positions in metres, z up: 23 Xsens body joints, then 25 left-hand and 25
right-hand joints. `joint_states.pkl` maps `<object>_<part>` → {frame: radians}.
`object_transformations.pkl` maps frame → {`<object>_<part>`: 4×4 world pose}. Per-frame action
labels are in `text_annotation.json` ("start end": "text").

**The fridge** is small: 1.13 m tall, 0.67 m deep. `part2` is the lower main door (0.02–0.76 m,
about 0.53 m wide); `part1` is the upper freezer door. Both hinge about the same vertical axis.

### `fridge/data/audit_parahome.py`

What: finds every "Open refrigerator" segment and measures it.
How: for each segment, the moving part is the one whose angle changes most; the door "starts"
at the first frame 2° away from its initial angle. At that frame, the active hand is the one whose
finger joints are nearest the door mesh (moved to that frame's door pose), and the grasp point is
that nearest door vertex.
Why: to know whether there is enough clean one-handed data before building anything.
Check: `.venv-retarget/bin/python -m fridge.data.audit_parahome` → `docs/parahome_audit.csv`.

A first version took the door vertex farthest from the hinge axis as the handle; that picked the
bottom corner (2.5 cm off the floor, 66 cm from every hand). Replaced by the nearest-to-hand rule.

**Results (162 segments):**

| | Value |
|---|---|
| Door opened | lower door 159, upper door 3 |
| Hand | left 87, right 75 |
| Duration | median 2.03 s (p10 1.43, p90 3.37) |
| Angle swept | median 80.5° (p10 52.6, p90 99.6) |
| Hand–door distance at door start | median 3 mm (p90 10 mm) |
| Grasp height | median 0.72 m |
| Grasp distance from hinge | median 0.48 m |
| Pelvis travel during segment | median 0.37 m (p10 0.13, p90 0.76) |

**Usable** (angle ≥ 60°, hand ≤ 5 cm from the door at door start, pelvis travel ≤ 0.3 m):
**59 segments**, all on the lower door: 28 right-hand (16 participants), 31 left-hand
(17 participants). **M0a gate (≥ 5 usable) passes.**

### `fridge/data/fridge_frame.py`

What: defines the fridge frame F used everywhere else, and writes `fridge/data/fridge_geometry.json`.
F has its origin on the floor below the hinge, z up the hinge axis, x pointing out of the closed
door toward the user. Computed from the fridge pose at a closed-door frame of sequence s1.
Check: `.venv-retarget/bin/python -m fridge.data.fridge_frame`.

**Environments:** `.venv-retarget/` (uv, Python 3.12: mink, mujoco 3.8.0, trimesh) for data and
retargeting; `/home/sid/bheema_rl_env` for mjlab and training. No pixi.

## M0c — fridge model

**What.** Our own primitive fridge (boxes + one capsule, no ParaHome meshes), in frame F
(`fridge/data/fridge_geometry.json`).

| File | Role |
|---|---|
| `fridge/assets/fridge.py` | `FridgeParams` + `fridge_spec(p)` (MjSpec), `fridge_xml(p)`, `fridge_entity_cfg(p)` (mjlab `EntityCfg`), `hookable_z_range(p)`. `python -m fridge.assets.fridge` writes the default `fridge/assets/fridge.xml`. |
| `fridge/assets/seal.py` | `seal_torque(q, tau_max, q0, q1)` (float / numpy / torch), `breakaway_force(r, tau_max, frictionloss)`. |
| `fridge/scripts/check_fridge.py` | CPU MuJoCo checks 1–5 (no robot), PASS/FAIL, renders test 4. |
| `fridge/scripts/check_fridge_scene.py` | Builds an mjlab `Scene` with box carry's G1 + the fridge entity; checks the door joint, the fridge/door exclude, the hand↔handle collision filter, and the torch seal path. |
| `fridge/assets/renders/check_hook.{mp4,png}` | Render of test 4. |

**How.**
- Root body `fridge` (no joint; mjlab auto-wraps it in a mocap base so fridge pose can be set per
  env): `cabinet` box behind the lower door (front 4 mm behind the door's back face) and
  `upper_door` box, fixed (no joint), 4 mm above the lower door.
- Child body `door`: hinge `door_hinge` about +z through the F origin, range 0..110°, positive =
  opening (free edge toward +x). `door_panel` box = the ParaHome lower-door bbox (0.158 m thick,
  0.528 m wide, z 0.023–0.761 m), 4.0 kg (+0.3 kg handle) → hinge inertia 0.43 kg·m² incl.
  armature. Damping 1.0 N·m·s/rad, frictionloss 0.5 N·m, armature 0.01, joint-limit solref
  (0.01, 1) = 2·dt at dt 0.005.
- Handle: vertical capsule bar `handle_bar` (r 0.015 m, length 0.30 m, centre z 0.60 m) at
  0.47 m from the hinge axis, on two box standoffs; **clear gap 0.08 m** between door face and bar
  surface. Site `handle_grasp` on the bar axis at z 0.67 m. With the 0.035 m hand capsule held
  horizontally, the hookable centre height between the standoffs is 0.535–0.685 m
  (`hookable_z_range()`). All handle geoms stay below the door top so they never touch the upper
  door.
- Collisions: all fridge geoms use the default contype/conaffinity 1 (collide with every robot
  geom), condim 3, friction 0.8; the `fridge`↔`door` body pair is excluded, and the clearances
  (min 2.7 mm x-gap to the cabinet, 4.0 mm z-gap to the upper door over 0..110°, check 5b) mean
  they would not touch anyway.
- Seal: MuJoCo has no breakaway joint, so the magnetic seal is a hinge torque applied every physics
  step: τ = −τ_max for q ≤ q0, linear to 0 at q1, 0 above. CPU: `data.qfrc_applied[dof] =
  seal_torque(q)`. mjlab (M1): the same function on torch tensors, written into `qfrc_applied`
  from an event/action term. Not in the MJCF.

**Why these numbers.**
- τ_max = 18 N·m, q0 = 1°, q1 = 4°: a household fridge door typically needs about 20–60 N at the
  handle to break the seal; 18 N·m at the 0.47 m lever arm plus the 0.5 N·m frictionloss gives
  (18 + 0.5)/0.47 = 39.4 N, the middle of that range. The seal's pull dies over a few mm of
  gasket travel; 4° is ≈ 3.3 cm at the handle. τ_max, q0/q1, damping, friction and door mass are
  intended DR parameters (M1).
- 4 kg door: a lower fridge door with shelves; the inertia is that of a uniform box of the bbox.
- Gap 0.08 m: the hand capsule is 0.07 m in diameter; 0.08 m leaves 5 mm each side. **This is
  wider than a real fridge handle gap (~3–5 cm); it is a sim design choice so the fingerless rubber
  hand can hook the bar, and must be disclosed in any write-up.**
- Handle height: humans in ParaHome grasp ≈0.72 m high, ≈0.48 m from the hinge. Our bar is at
  0.47 m from the hinge, but its hookable range tops out at 0.685 m (bar kept below the 0.761 m
  door top), so the hand target is ≈3–5 cm lower than the human grasp. The retarget (M0b) must
  constrain the hand to the handle, not to the raw human wrist height.

**How to check.**
```
cd system1/skills/fridge
MUJOCO_GL=egl /home/sid/bheema_rl_env/bin/python -m fridge.scripts.check_fridge
PYTHONPATH=/home/sid/projects25/src:../boxcarry:. /home/sid/bheema_rl_env/bin/python -m fridge.scripts.check_fridge_scene
```

**Measured results** (`check_fridge.py`, dt 0.005, implicitfast, 10 solver iterations; 6/6 PASS):
- Breakaway force at the handle (force normal to the door at `handle_grasp`, ramped 5 N/s):
  q > q0 at 40.7 N, q > q1 at 41.2 N (analytic 39.4 N; the ramp's dynamics add ~1 N).
- (1) Rest 3 s, gravity + seal: max |q| 0.0575°, final −0.0220° (joint-limit penetration under the
  seal torque). PASS.
- (5) At rest: max |qvel| after 1 s 2.5e-18 rad/s, min q −0.0575°, 0 contacts. PASS.
- (5b) Clearance over 0..110°: 2.7 mm to the cabinet, 4.0 mm to the upper door. PASS.
- (2) 50 % pull (20.4 N) for 4 s: max q 0.000°. PASS.
- (3) 150 % pull (61.1 N): q > 60° at 0.23 s; max 111.9° (1.9° past the 110° stop when the door
  hits it under a sustained push). PASS.
- (4) Mocap capsule r 0.035 m, length 0.08 m, axis horizontal along the door face, started
  in the gap behind the bar at z 0.67 m and moved on a 30°/s arc about the hinge to 80°:
  door max 80.7°, hook–handle contact 2.68 s, max normal force on the handle 72.0 N, still in
  handle contact when q passed 60°. The 0.94 s of hook–panel contact happens after the hand stops
  at 80° and the door coasts into it, not during the pull. PASS.
- (info) Same capsule translated straight along +x at 0.2 m/s with fixed yaw: the door stops at
  21.7°; the capsule slides off the bar's free side. A hook only holds if the hand follows the
  door's arc / turns with it, which a policy has to learn.
- `check_fridge_scene.py`: the scene compiles with box carry's identified G1 (34 bodies); finds
  `fridge/door_hinge` and the `fridge/fridge`↔`fridge/door` exclude, and the hand↔handle
  collision filter passes (hand capsule r 0.035 m). Robot hand geoms are condim 1, so hand–handle
  contacts use condim 3 and friction 1.0 (MuJoCo takes the max). Test 4's capsule was given
  the same condim 1 / friction 1.0. PASS.

**Limits / not yet tested.** Test 4 uses an infinitely strong kinematic hand on a scripted arc:
it proves the geometry hooks, not that the G1 can produce ~40–70 N at the hand while balancing
(that is M0d). The seal is a torque model, not a contact gasket; door-against-cabinet contact is
excluded, so a door slammed shut stops at the joint limit. No GPU / mujoco_warp step of the
fridge was run in M0c.

## M0b — retargeting

ParaHome "Open refrigerator" segments -> G1 reference motions at 50 Hz in the fridge frame F,
box-carry motion format, with the M0c handle as the contact target. Revised six
times (2026-12-12): v2 added true door start, per-clip placement search, door-overlap gate,
soft-limit cost, wrist orientation during the hook; v3 = critic fixes; v4 = door-frame post-release
hand path + train-split exclusion; v5 = temporal continuity after the M0d replay found joint jumps;
v6 = synthesized return to neutral (removed in v7); v7 = clip ends at release + 0.1 s, retreat learned
by the policy (lists below). Numbers below are v7, from `check_retarget.py` and
`docs/retarget_report.csv`.

### Files

| File | What |
|---|---|
| `fridge/data/parahome_io.py` | Loaders, Xsens joint naming, fridge frame per sequence, segment windows + true door start |
| `fridge/data/retarget.py` | Targets, placement search, mink IK, 50 Hz resampling, npz writer, `split.yaml` |
| `fridge/data/check_retarget.py` | Gates + diagnostics per clip -> `docs/retarget_report.csv`; mp4 renders |
| `fridge/data/motions/<seq>_<start>.npz` | 59 clips (git-ignored: derived ParaHome data, CC BY-NC-SA, not redistributed) |
| `fridge/data/split.yaml` | Train/eval split by participant, dropped clips |
| `fridge/data/renders/*.mp4` | 4 rendered clips |

Run (retarget venv, from `skills/fridge`):

```
PYTHONPATH=. .venv-retarget/bin/python -m fridge.data.retarget --workers 8      # ~6 min, 59 clips
MUJOCO_GL=egl PYTHONPATH=. .venv-retarget/bin/python -m fridge.data.check_retarget --render 1
```

### Critic fixes (v3)

1. **Release defined physically.** v2 released at the end of the human's 4 cm finger-to-door run, while
   the door was often still being driven (critic: 26/58 clips went > 15° past what a free door could
   coast to). Now release = max(human finger-contact end, earliest frame k from door start such that
   a free coast from (q_k, qdot_k) stops within 5° of the reference's max angle after k). Coast model:
   I qdd = -b qd - f sign(qd) + seal(q), I = 0.4308 kg m² (compiled M0c hinge dof incl. armature),
   b = 1.0, f = 0.5, hinge stop 110°. The hook target stays on the handle until this release.
   The coast rule set the release in 34/59 clips (later than the human contact end).
2. **Door start = onset of the main opening.** Last frame ≤ closed + 2° before the first crossing of
   closed + 10° (searching from the closed minimum before the segment), plus one. Changed vs v2:
   s36_690 (+10 frames; v2 latched onto a 0.7 -> 2.8 -> 1.6° tug). Vs the audit's door start, 12/59
   clips differ (−9 … +10 frames).
3. **Swing-foot height.** Swing ankle target = the ankle's own scaled height above its stance
   level (v2 used min(ankle, ball), so a dragged ankle stayed on the floor), plus a 3 cm sine lift
   over each swing run that travels > 3 cm or touches the clip edge. New **drag gate**: foot xy
   travel on frames with ankle height < 2 cm above stance and xy speed > 0.3 m/s ≤ 5 cm per foot.
4. **Closed angle zeroed.** `door_angle` = clip(q − q_closed, 0°, 110°) per clip (q_closed −1.02 …
   +0.85°). Door angle at contact onset 2.02–4.61° (median 2.74°). Max 4.61° (s46_1830) is above the
   seal's q1 = 4°.
   The drop rule now uses the zeroed angle (> 5° above closed at onset), so **s46_1830 is no
   longer dropped** (4.6° above its closed value; 5.3° raw). 0 clips dropped.
5. **Stance at clip edges.** The stance mask is edge-padded before closing/opening, so frame 0 keeps
   its stance label and is included in the skate gate.

### Clip scope: ends at release + 0.1 s; retreat learned by the policy, not in the reference (v7)

Decision (Sid, after v6): **the retreat from the handle is learned by the policy, not put in the
reference.**
- Every clip ends 0.1 s (5 frames at 50 Hz) after the release index (`clip_end_index`).
- Up to the clip end, `door_angle` is the free-coast prediction from the reference state at release
  (`coast_traj`, same model as the release rule).
- The active hand keeps the v5 hook targets until the end: hook blend ramping off over 0.2 s from the
  human contact end.
- Removed from v6:
  - the synthesized 1.5 s return to neutral;
  - the post-release slide/out path;
  - the door-band copies in the IK;
  - the radial band pushes;
  - the band gate.
- Kept: per-frame step cap, door-start fix, zeroed angle, approach staging, coast-consistent release,
  and the 4 cm active-arm vs handle soft margin.
- The v4/v5 post-release hand path (back-out, palm blend, free-edge routing, door look-ahead) is gone
  too, because no post-release human motion is left in the clips. The v4 and v5 sections below
  describe history.
- New npz field **`retreat_needed`** (bool): the active hand-capsule centre at the last frame is inside
  the handle gap box in D. That box is door face < x < bar outer surface, |y + handle_dist| < 6 cm,
  and z within the bar length. It is True in 56/59 clips; False in s188_240, s189_3390, s96_4050.
  Not fixed: the policy learns it.
- **17 clips have 0 frames after release** and s80_2790 has 4. In those clips the release index is
  the clip's last frame: either the coast-consistency search ran to the end of the window, or the
  human contact lasted to the window end. They end with the hand still on the handle.

**Drag regression (v5), cause.**
- In s198_2910, s126_2250 and s134_3330, the v5 drag frames after release were *stance* frames: the
  ankle oscillated about 1 cm while the per-frame step cap was binding.
- The v7 cut removes those frames. Drag is 53/59 again, the same count as v4.
- The stance/step-cap interaction itself is not fixed.

### Temporal continuity (v5)

The M0d replay showed joints moving up to 2.0 rad in one 50 Hz frame, with the hand passing through
the door between frames that each looked fine.
- **Cause.** The IK already solved at 50 Hz, warm-started from the previous frame, and `VelocityLimit`
  was in every QP including the fallbacks. But that limit caps the step per IK *iteration* (0.2 rad),
  and a frame runs 25 iterations, so a joint could move up to 5 rad per output frame. The jumps came
  from the hand being held in front of the door by collision avoidance while its target (the human
  palm reaching into the fridge) was already behind the door. When the IK found a way around the
  free edge, the arm snapped through in one or two frames.
- **Fixes:**
  1. **Per-frame step box** (`FrameStepLimit`): |q_t − q_{t−1}| ≤ 0.15 rad on all 29 joints. It holds
     across all iterations of a frame and is in every QP, including every fallback, together with the
     joint limits. If even the all-soft QP is infeasible, the frame keeps the previous pose; this is
     counted in `ik_qp_fallbacks`. The npz field `step_cap_bound` marks frames where the box binds.
  2. **Hand path around the door** (`route_around_door`, after release). The active-hand target
     follows its goal in the door frame at ≤ 2.5 m/s. It goes around the free edge (front corner, then
     back corner, 8.5 cm margin from the panel/handle slab) instead of through the slab.
  3. **Approach clearance.** The staging points moved further from the bar: beside the bar 0.12 m
     (was 0.10), outside it 0.13 m (was 0.06, which left the capsule inside the bar's x-extent). The
     phases are now 0.3 / 0.15 / 0.2 s. The wrist-orientation task now ramps in on the side approach,
     not only during the hook.
- **New gates in `check_retarget.py`:**
  - max joint step ≤ 0.15 rad/frame;
  - inter-frame overlap: the same ≤ 1 cm door/handle rule, evaluated at 4 sub-frames between each
    pair of frames (joints and base position linear, base quaternion nlerp, door angle linear). The
    contact exclusion applies only when both frames are inside the contact window.

### Post-release path and split exclusion (v4)

1. **Hand path after release, in D.** After the hook is released: (a) unhook along −tip_sign·y_D by
   0.10 m (0.15 s). The capsule sits between the bar and the door face, so backing out along +x_D
   first would drive it through the bar; this lateral slide is kept from v2. (b) Back out
   +0.09 m along +x_D (0.1 s), then hold that door-frame point for 0.2 s, moving with the door.
   (c) Blend to the human palm over 0.5 s (free-edge detour as before). From (a) on, every active-hand
   target is expressed in D and pushed out along +x_D (`clear_door`) so that it stays ≥ hand
   radius + 3 cm in front of the door panel, and in front of the bar when it is within the bar's
   y/z extent (+ capsule half-length). The push ramps smoothly over 10 cm at the edges. The active-hand
   cost stays at 20 for the rest of the clip.
2. **Door look-ahead for collision.** Once the hand has backed out, the IK's collision geometry
   (hard limit + soft push-out) uses door angle min(max q over the next 0.1 s, q + 5°) instead of q.
   The robot then starts clearing before the swinging door reaches it. A first try that applied the
   look-ahead right at release made the in-gap hand collide with the bar (worse, reverted).
3. **Train exclusion.** `check_retarget.py` (run on the default motions dir) rewrites `split.yaml`:
   `train_all` = all non-held-out clips; `train` = `train_all` minus `excluded`. `excluded` = train
   clips failing the skate or drag gate, with the reason. Eval clips are kept; `eval_gate_status` gives
   their per-gate pass flags. `retarget.py` rewrites `split.yaml` without these keys, so always run
   the check after regenerating. No larger artificial swing lift was added.

### parahome_io.py

- **Joint names.** `joint_positions.pkl` is (T, 73, 3): 23 Xsens body joints, 25 left-hand, 25
  right-hand joints. Order from ParaHome `visualize/utils.py` (`body_order`, `ljt_order`,
  `rjt_order`): 0 pHipOrigin, 1 jL5S1, 2 jL4L3, 3 jL1T12, 4 jT9T8, 5 jT1C7, 6 jC1Head,
  7–10 right T4Shoulder/Shoulder/Elbow/Wrist, 11–14 left T4Shoulder/Shoulder/Elbow/Wrist,
  15–18 right Hip/Knee/Ankle/BallFoot, 19–22 left Hip/Knee/Ankle/BallFoot; consistent with
  `render.py` (14 left wrist, 10 right wrist, 5 head, 0 pelvis). Hand: Wrist, First..Fifth CMC, then
  per finger MCP/PIP/DIP/Tip (Fifth, Fourth, Third, Second), thumb FirstMCP/IP/FirstTip.
- **Fridge frame per sequence.** `T_wF` from `fridge_frame.world_from_F` at the sequence's
  most-closed lower-door frame. The fridge base pose differs between sequences but is static within
  each (drift 0.0000 m in every usable sequence).
- **Segments.** Audit filter (range ≥ 60°, hand ≤ 5 cm, pelvis travel ≤ 0.3 m): 59 segments.
- **Door start.** Closed value = min door angle over the 3 s before the segment; door start = onset
  of the main opening (critic fix 2). Clips whose door is > 5° above closed at onset are dropped
  (none in v3).
- Window = [door start − 1.5 s, end + 1.0 s]; no window was clipped.

### retarget.py — how

1. **Scale.** s = 1.32 m / human stature (95th percentile of `head_tips` z); 0.737–0.883, median 0.826.
2. **Palm anchor.** Keypoints scaled about the active palm at door start and translated so the
   scaled palm lands on the hook target. The fridge is never moved or scaled.
3. **Placement search (v2).** One rigid offset (dx, dy, dyaw about the hook point at door start) per
   clip, applied to all body targets; the door, handle and hook target stay fixed in F. Grid
   dx −0.10…0.40 m, dy −0.25…0.25 m (0.05 m steps), dyaw −40…40° (10°). Each candidate is scored
   with a capsule proxy of the placed scaled skeleton against the swept door panel + handle boxes and
   the cabinet (palms as spheres; around contact the active forearm runs from the human elbow towards
   the hook target, hand end excluded), plus a reach check (active shoulder within 0.62 m of the hook
   over contact) and a small cost on the offset size. The identity placement and the 5 best proxy
   candidates are then run through the full IK and scored on the real gate metric (below); the pick is
   the lowest max door penetration among those with hand error ≤ 3 cm. Chosen offsets: dx 0–0.30 m
   (v5: median 0.15, max 0.40, i.e. away from the fridge), dy −0.25–0.20 m (median −0.05), dyaw −40–10°
   (median 0°); identity kept in 2 clips. The search and every IK-scored candidate are recorded in `source.placement_search`.
4. **Door.** `door_angle` = ParaHome `refrigerator_part2` minus the clip's closed value, splined to 50 Hz, clipped to the M0c range
   [0°, 110°] (`door_angle_raw` zeroed, unclipped; max 116.4°). Sign checked (positive opens, free
   edge to +x). Hinge-model error 0.00 cm.
5. **Contact target = M0c handle.** Hook target in the door frame D = capsule centre in the gap
   behind the bar (x = door face + gap/2, y = −handle_dist, z = grasp_z), rotated with the door.
   `handle_grasp_door` = the `handle_grasp` site; distance from it to the hook target is 5.5 cm by
   design. The human grasp vertex is kept only as `human_grasp_vertex_door`.
6. **Contact timing.** Onset = door start. Release = critic fix 1 (physical coast consistency, never
   before the human's finger-contact end). Stored (also `source.release_human_index`,
   `source.release_coast_index`, `source.coast_stop_err_deg`): `release_index`, `door_angle_at_release`, `ref_contact_window`.
   Hand path: palm -> 0.12 m beside and 0.13 m outside the hook (0.3 s) -> beside the bar in the gap plane
   (0.15 s) -> hook (0.2 s, ends at onset); release per v4/v5 below.
   If the human's palm ends up behind the door plane, that last leg detours around the free edge
   (waypoint 10 cm beyond it), computed in the door frame.
7. **Feet.** Stance from height + speed (edge-padded morphology); stance xy/yaw locked to the run mean,
   flat on the floor; steps follow the human's steps (scaled and placed); swing height per critic fix 3. Stance feet are IK equality constraints.
8. **IK (mink, daqp).** Per 50 Hz output frame (targets splined to 50 Hz first), warm-started, 25 iterations (100 on frame 0), damping 0.05,
   per-iteration joint step ≤ 0.2 rad (v2: without it the soft collision task produced large steps and
   stance feet slipped up to 49 cm in one frame). Costs: pelvis pose, torso orientation, hands (active
   20 during approach/contact/release, else 2), elbows 0.3, posture 0.05, and (v2):
   - **soft-limit cost** 5 on joints beyond 0.87 of their range (one-sided; mjlab's soft limit is 0.9);
   - **wrist orientation** (cost 5 × hook blend): the hand capsule axis is rotated onto ±y_D (parallel
     to the door face, perpendicular to the bar), roll about the axis free;
   - **soft push-out** (cost 50): residual on robot geom vs door/handle/cabinet pairs closer than
     1.5 cm (0.4 cm for the active hand; active hand vs handle skipped while hooking). Needed because
     mink's collision limit only forbids getting closer: it cannot undo an overlap created when the
     door moves between frames.
   Hard limits: joint limits, per-iteration step limit, per-frame step box 0.15 rad (v5), mink collision avoidance (robot vs fridge, 1 cm; active hand
   0.3 cm). If a QP is infeasible the collision limit is dropped, then the stance constraints
   (the joint limits and both step limits are never dropped; `ik_qp_fallbacks`: max 3200, s18_3450).
9. **Outputs.** Box-carry fields, same 29 joints / 30 bodies (`DIPLO_JOINTS`/`DIPLO_BODIES` from
   `boxcarry/data/diplo.py`, asserted). **World frame = F.** `object_*` = `handle_grasp` site pose.
   Extra: `door_angle`, `door_vel`, `contact_hand`, `contact_window`, `ref_contact_window`,
   `release_index`, `door_angle_at_release`, `grasp_point_door` (hook target in D), `placement_F`,
   `door_pen_m` / `static_pen_m` per frame, stance masks, `height_scale`, `source` (JSON).
10. **Split.** Held-out participants fixed at p11, p21, p29 (v1 choice): 11 eval clips (7 right,
    4 left), 48 train before exclusion, 40 after. `excluded`, all for the drag gate (cm): s126_2250 5.57,
    s127_660 5.69, s134_3330 6.55, s188_240 14.67, s189_3390 6.03 (also skate 2.31), s18_3450 76.64,
    s198_2910 12.37, s1_3180 12.56. `dropped` is empty.

### check_retarget.py — results (59 clips, v7)

Gates are computed over each clip as cut: 97–226 frames, median 147.

| Gate | Pass | Measured |
|---|---|---|
| median hand-to-hook error over the contact window ≤ 3 cm | 59/59 | per-clip median 0.005–0.734 cm; per-clip max 0.024–3.219 cm |
| joint-limit violation ≤ 1e-3 rad | 59/59 | 0 |
| stance-foot xy drift ≤ 2 cm | 59/59 | max 1.966 cm (s18_3450) |
| foot drag ≤ 5 cm | 53/59 | fails s18_3450 80.89, s188_240 14.67, s1_3180 12.56, s108_573 6.46, s127_660 5.69, s57_3030 5.61 cm |
| per-frame door/handle penetration ≤ 1 cm | 58/59 | max 1.02 cm (s189_3390, left wrist vs panel, after release) |
| joint step ≤ 0.15 rad/frame | 59/59 | cap binds in 1820 of 8878 frames (per clip median 28, max 100) |
| inter-frame overlap ≤ 1 cm | 57/59 | fails s135_270 4.27 cm (left hand vs bar, approach, frame 51), s189_3390 1.05 cm |
| NaN | 0 | |
| all gates | 51/59 | train 42/48, eval 9/11 |

- Split: train 44 after excluding 4 for drag (s127_660, s188_240, s18_3450, s1_3180). Eval clips
  failing a gate: s108_573 (drag), s57_3030 (drag).
- Other numbers:
  - soft-limit frames: median 15;
  - hand-axis tilt in contact: median 0.1°, max 3.4°;
  - hand–handle penetration in contact: max 0.61 cm;
  - cabinet penetration: max 1.54 cm (not gated);
  - door at release: 44.8–110° (median 80.1°);
  - IK fallbacks: max 3200 (s18_3450).
- The replay test was not rerun for v7. The coordinator is changing its tail rule (robot contacts
  off after the clip end, the 60° check includes the coast).

Renders (`fridge/data/renders/`): the three v1 clips s108_573, s101_1290, s28_2250 (v1 rule: first
right-hand clip, first left-hand clip, largest max hand error), plus the clip with the largest per-frame or inter-frame overlap
s135_270 (v7). Robot, M0c fridge, door at the reference angle, red sphere = hook target.

## M0d — replay test

**What.** `fridge/scripts/replay_test.py` forces the G1 onto each reference clip and simulates the
M0c fridge door dynamically. It checks whether the reference's contact geometry, on its own, opens
the door: no policy and no balance, so the robot can't fall and has unlimited strength.

**Data used.** The M0b v4 references (npz written 2026-12-12 12:16–12:19, `retarget_report.csv` and
`split.yaml` with `excluded` from the same run): **59 clips**, 42 pass all M0b gates. Split: 48 train
(4 of them `excluded`: s127_660, s137_2010, s188_240, s1_3180), 11 eval.

**How.**
- Scene: `~/mjlab/.../unitree_g1/xmls/g1.xml` (the joint order is asserted equal to the npz
  `DIPLO_JOINTS`; FK of `joint_pos` + pelvis pose reproduces `body_pos_w` with 0.000 cm max error)
  plus `fridge_spec()` attached under a frame (prefix `fr_`), in frame F. dt 0.005 s, implicitfast,
  4 physics steps per 50 Hz frame, no floor.
- Robot forcing: before every physics step, set qpos (pelvis pos lerp, quat slerp, joints lerp between
  50 Hz frames) and a qvel that matches it (the slope of the frame segment; the free-joint angular
  velocity is in the body frame). Then `mj_step`. Contacts are therefore computed on the forced pose.
  To keep contact impulses from slowing the robot within a step, robot bodies get ×1000 mass/inertia
  and gravcomp. Robot geoms are contype 2 / conaffinity 1, so they collide only with the fridge (no
  self-collision). Consequence: contact *forces* are those of an infinitely stiff robot. Only the
  door-side quantities (angle, penetration) are physically meaningful.
- Door: MJCF hinge (damping, frictionloss, armature, limit) + `seal_torque(q)` written into
  `qfrc_applied` every step. The door starts at 0.
- After the clip, the last pose is held for 1 s (`tail_*` columns, info only; not used for pass).
- Per run, recorded in `docs/replay_report.csv`: max / end door angle, seal broken (q > 4°) and
  whether the active hand touched the door within the 10 steps (50 ms) before the crossing,
  hand–handle contact time, first time ≥ 60°, max robot–door penetration and its pair/phase/time,
  non-active geom max normal force and penetration, `closing_drop_deg` (door angle lost to closing
  robot contact torque while the reference door is not closing; `pushed_closed` if > 2°), and the
  reference's largest per-frame joint step.
- **Pass:** door ≥ 60° within the clip, seal broken during active-hand contact, robot–door
  penetration ≤ 2 cm (all robot geoms, active hand included).
- Robustness: 16 seeded perturbations per clip (seed 0): seal τ_max ×U[0.7, 1.3], hinge damping
  ×U[0.5, 2], door mass ×U[0.75, 1.5] (`FridgeParams.door_mass`, so inertia scales too), fridge
  offset U±1 cm in x/y, yaw U±2° about the hinge axis. **The spec asks for 512 GPU envs; this is
  59 × 16 = 944 CPU runs (multiprocessing), plus 59 nominal runs.**

**Why.** This is box-carry lesson 1: check that the interaction happens in this simulator before
training on it.

**How to run** (about 1 min of sim on 22 workers, plus the 3 renders):
```
cd system1/skills/fridge
MUJOCO_GL=egl PYTHONPATH=. /home/sid/bheema_rl_env/bin/python -m fridge.scripts.replay_test
```
Options: `--n-perturb`, `--seed`, `--workers`, `--clips`, `--render 0`.

**Results (v4 data, 2026-12-12).** The gate (≥ 90%) **FAILS.**

| Subset | clips | nominal pass | perturbed pass |
|---|---|---|---|
| all | 59 | 18/59 (30.5%) | 302/944 (32.0%) |
| M0b pass_all | 42 | 15/42 (35.7%) | 231/672 (34.4%) |
| M0b fail | 17 | 3/17 (17.6%) | 71/272 (26.1%) |
| train | 48 | 13/48 (27.1%) | 229/768 (29.8%) |
| train, not excluded | 44 | 12/44 (27.3%) | 214/704 (30.4%) |
| excluded | 4 | 1/4 (25.0%) | 15/64 (23.4%) |
| eval | 11 | 5/11 (45.5%) | 73/176 (41.5%) |
| right hand | 28 | 12/28 (42.9%) | 211/448 (47.1%) |
| left hand | 31 | 6/31 (19.4%) | 91/496 (18.3%) |
| M0b pass_all, right | 22 | 9/22 (40.9%) | 158/352 (44.9%) |
| M0b pass_all, left | 20 | 6/20 (30.0%) | 73/320 (22.8%) |

**What works.** The hook opens the door. In nominal runs the seal broke in 59/59 clips, during
active-hand contact in 56/59. The door reached ≥ 60° within the clip in 59/59 (max 67.1–118.0°,
median 95.7°). The sim door at the reference release frame matches the reference door angle within
2° in 58/59 clips (median |error| 0.43°). Ignoring the penetration criterion, 56/59 nominal and
921/944 perturbed runs would pass. The perturbations barely change the outcome.

**Why it fails: robot–door penetration > 2 cm** (41/59 nominal, 638/944 perturbed; 27 of the 42
M0b-pass_all clips fail on it nominally). Fail reasons, nominal: penetration only 38, seal broken
by another geom 3. Perturbed: penetration only 619, seal broken by another geom 23. Penetration
sweep for the nominal pass count: ≤ 2 cm → 18, ≤ 3 cm → 23, ≤ 5 cm → 35, ≤ 10 cm → 45,
≤ 15 cm → 56 (perturbed: 302 / 424 / 570 / 776 / 921 of 944). So most failures are deep (23 of the
41 nominal are > 5 cm), not marginal. Two mechanisms:
1. **Reference joint jumps (M0b data issue).** Every clip (59/59) has at least one frame where a
   joint moves > 0.4 rad in one 50 Hz frame (> 20 rad/s). The median over clips of the largest step
   is 1.33 rad/frame. These are arm reconfigurations (shoulder yaw / wrist roll / wrist yaw flips)
   that keep the hand on target at the 50 Hz samples, so M0b's per-frame overlap check can't see
   them. Interpolated between frames, though, the hand sweeps through the door. Example s108_573:
   between frames 68 and 69, right_shoulder_yaw goes −0.14 → −1.37 rad (still present in v4). On
   the v2 data the same jump also took right_wrist_roll −0.06 → −1.02 rad and put the hand 3.5 cm
   inside the door panel at the mid-frame substep, with the hand at the same place at both frames.
   In 37 of the 41 nominal penetration failures, the worst penetration happens in a frame with
   such a jump.
2. **Post-release retreat into the door** (worst-penetration phase: post-release 29, approach 10,
   contact 2). After release the retreating hand / arm moves into the door's path. In 24 of the 29
   post-release cases the robot also pushes the door toward closed (`pushed_closed`). The v4
   door-frame retreat did not fix this in the forced replay (on v3 data: 24 post-release, 37
   penetration failures). Pairs: active hand vs door panel (left 14, right 11), left shoulder
   yaw (4), right wrist vs handle bar (2).
Left-hand clips are hit harder (25 of the 41 nominal penetration failures).
Seal broken without active-hand contact in the 50 ms before the crossing (nominal): s126_2250
(torso touching the door), s146_2820 (left wrist), s21_1170 (head). In all three the hand had
reached the bar 75–430 ms earlier.

**Renders** (`fridge/scripts/renders/`, nominal physics; rule in `renders.json`): the first
nominal-passing right-hand clip by id `pass_right_s110_5601.mp4`, the first left-hand clip
`pass_left_s101_3264.mp4`, and the worst failure = lowest nominal max door angle,
`worst_fail_s126_2250.mp4` (door max 67.1°: it still reaches 60°, but the seal was broken while
the torso was in contact, and a 6.0 cm left-hand–panel penetration happens after release).

**Earlier runs.** On v2 data the result was 19/58 nominal and 272/928 perturbed; on v3 it was 22/59
and 354/944. Both were superseded by the v4 numbers above.

**Limits.** The kinematic robot has unlimited strength and can't fall: passing here is necessary,
not sufficient. Contact forces with the ×1000-mass robot are not physical (nominal non-active max
force median 73.2 kN), so the `nonactive_hard_hit` (> 50 N) flag only says that a contact happened.
The penetration gate counts every robot–door contact, including transient ones on a door that is
free to swing. CPU MuJoCo, not mujoco_warp.

**Next (before M1).** Fix the reference, not the gate: (1) M0b needs a joint-velocity limit or an
interpolated (substep) collision check, so that per-frame IK can't flip the arm configuration;
(2) the post-release retreat must clear the door's simulated motion, not the reference angle.
Then rerun this test.

### M0d v4 (2026-12-12): replay on the v7 clips — GATE PASSED

**Scope change (Sid's decision):** the reference clips end 0.1 s after the hand releases the door.
The retreat from the handle and the return to standing are **learned by the policy**, not tracked.
The replay test changed to match: during the clip the 2 cm robot–door penetration rule applies
(approach, hook, pull); after the clip the robot's collisions are switched off for 2 s
(`TAIL_S = 2.0`) so the door coasts freely, standing in for the policy getting out of the way, and
the 60° check includes that coast. So this gate shows that the references approach, hook and pull
the door open correctly; it does **not** test the retreat. The earlier script version is in the
session scratchpad (`replay_test_v1.py`).

| Subset | Clips | Nominal | Perturbed (16 per clip) |
|---|---|---|---|
| all | 59 | 57/59 (96.6%) | 873/944 (**92.5%**, gate ≥ 90%) |
| pass all M0b gates | 51 | 50/51 | 775/816 (95.0%) |
| train, not excluded | 44 | 42/44 | 644/704 (91.5%) |
| eval | 11 | 11/11 | 173/176 (98.3%) |
| right / left hand | 28 / 31 | 27/28 / 30/31 | 92.0% / 92.9% |

- Seal broken by the active hand in 59/59 nominal runs; door ≥ 60° (ignoring penetration) in
  59/59 nominal, 928/944 perturbed.
- Failures (perturbed, 71): penetration > 2 cm 55 (43 approach, 15 contact: hand vs handle bar),
  seal broken by another body part 9, released early and door below 60° 6, seal intact 1.
- No reference joint jumps (max step 0.15 rad/frame).
- Contact forces with the ×1000-mass forced robot aren't physical (max non-active force 48 kN is
  an artefact); only contact occurrence is meaningful.
- 17 clips release on their last frame (hand still driving the door at the clip end).
- Renders: `fridge/scripts/renders/` (pass right s108_573, pass left s101_1290, worst s135_270).

Run: `MUJOCO_GL=egl PYTHONPATH=. /home/sid/bheema_rl_env/bin/python -m fridge.scripts.replay_test`

## M1 — training environment

Tasks `Fridge-G1-Teacher` (train split, DR) and `Fridge-G1-Teacher-Eval` (eval split, nominal),
registered by `fridge/tasks/__init__.py`. The structure copies box carry's (`env_cfg.py` composer +
`cfg/*.py` builders + YAML). Nothing is imported from `../boxcarry` at runtime: the pieces that are
needed were copied into `fridge/`. PLUTO is imported the way box carry imports it.

**Status: built, partly checked, not benchmarked, no smoke training run.** The critic fixes (1–6,
listed in the experiment log under "M1 critic fixes") were made as file edits only. They were
syntax-checked with `py_compile` / `bash -n`; none of the fixed code has been run. One full run of
`check_env.py` finished (512 envs, before the thermal limits were set). A second run (512 envs) and a
third (64 envs, under the thermal guard) were killed at CPU package 102 °C and 105 °C. After two
thermal trips, no further GPU job was started. That means no rerun of the corrected seal check, no
VRAM benchmark and no smoke training. The numbers below are from the one completed run
(`logs/check_env.log` was overwritten by the killed third run and is partial).

### Files

| File | What / how / why |
|---|---|
| `fridge/tasks/config/fridge.yaml` | Every task number: split, episode length, free phase, mid-task start prob, placement DR, success thresholds, DR ranges, reward weights, terminations. Copied into `<run>/params/` by `train.py`. |
| `fridge/tasks/config/robot.yaml`, `fridge/assets/arm_gain_scale.json` | Box carry's arm-gain model, copied unchanged (same robot as box carry). |
| `fridge/tasks/robot.py` | Box carry `robot.py` with renamed functions: PLUTO identified G1 + per-joint arm gains; action scale 0.25·effort/kp. |
| `fridge/tasks/joints.py` | `G1_JOINTS` / `G1_BODIES`: npz joint/body order (equals box carry's `DIPLO_*`; checked equal once by import). |
| `fridge/tasks/links.py` | Robot link groups (HAND / NONHAND / FEET = 18 collision bodies, `check_links`), `CONTACT_OBS_BODIES` (9), `HAND_LINKS` / `HAND_GEOMS` (rubber-hand capsule per side). |
| `fridge/tasks/dr.py` | `per_joint_pd_gains` (box carry's fix for the mjlab `dr.pd_gains` scope bug), `seal_tau`, `handle_height`, `push_contact_scaled`. |
| `fridge/tasks/seal_action.py` | `SealAction`: an action term with zero action dimensions. mjlab calls `ActionManager.apply_action()` before **every physics step** (inside the decimation loop), so `apply_actions()` writes `seal_torque(q, τ_max·scale)` into `qfrc_applied[door dof]` at 200 Hz from the current qpos. **The seal is per physics step, not per env step: no approximation.** Action dimension stays 29. |
| `fridge/tasks/motion.py` | `FridgeMotionCommand` (subclass of mjlab `MotionCommand`, as box carry). See below. |
| `fridge/tasks/mdp.py` | Contact helpers, success components, obs terms, terminations (falls; tracking-deviation terms gated to the clip; `motion_end`). |
| `fridge/rewards/fridge_rewards.py` | Reward terms (table below). |
| `fridge/tasks/metrics.py` | Success components, `_pg` variants, latched episode facts, failure taxonomy. |
| `fridge/tasks/cfg/*.py` | Builders: scene (robot + delay, fridge entity, seal action, contact sensors), command, observations, rewards, terminations, metrics, events. |
| `fridge/tasks/env_cfg.py` | `fridge_env_cfg(subset, nominal, play)`. `nominal`: no events at all (no DR, no pushes, no base-COM / encoder / friction DR), no obs noise, no mid-task starts, no placement offset, actuator delay fixed at `eval.delay_steps` = 0. |
| `fridge/tasks/rl_cfg.py` | PLUTO mimic PPO (box carry's settings), experiment `fridge_g1_teacher`, tensorboard, save every 500. |
| `fridge/scripts/{env.sh,train.sh,train.py,play.sh,play.py}` | Box carry's scripts adapted. `env.sh` finds PLUTO by walking up from the repo until a directory contains `pluto/` (override with `PLUTO_PARENT`); `PYTHON` defaults to `python`. `train.sh` supports `--resume <logs/rsl_rl/fridge_g1_teacher/<run>/model_N.pt>` (anchored regex, as box carry). `train.sh` and `play.sh` print the interpreter they resolve `PY` to. |
| `fridge/scripts/check_env.py` | M1 checks (results below). |
| `fridge/scripts/bench/vram_benchmark.py` | Box carry's benchmark, plus steps/s and s/iter parsing and a thermal guard (waits to cool before each size, kills the run at GPU ≥ 80 °C / CPU ≥ 90 °C). Child cleanup (critic fix 3): `stop_group` sends SIGTERM to the process group, then SIGKILL if it is still alive after 30 s. The same function runs in a `finally` around the poll loop, and the child gets `PR_SET_PDEATHSIG=SIGKILL`, so a training process cannot outlive the benchmark. Not run. |

### Motion command (`motion.py`)

- **Clips:** all clips of the subset are concatenated on the GPU, one sampled uniformly per episode.
  `time_steps` runs past the clip. The reference shown is frame `min(time_steps, T−1)`.
- **Free phase:** `time_steps > T−1` is the free phase, 2.0 s = 100 steps. There is no tracking
  reward or termination; the reference command holds the last frame; `phase[1] = 1`.
- **Episode end:** `motion_end` (time_out) at `time_steps = T−1+100`.
- **World frame = F.** The fridge root is mjlab's auto-mocap body.
- **Placement DR:** a per-env rigid transform E = yaw U(±3°) about the hinge axis plus xy U(±2 cm)
  plus the env origin. The mocap fridge is placed at E, and every reference quantity is E applied to
  the clip.
- **Pre-contact start** (frame 0 = 1.5 s before door start in every clip):
  - door at 0 rad, at rest;
  - robot at ref(0) + env origin, **not** E, so it must correct for the placement (as box carry's box offset);
  - root velocity noise (mjlab tracking range); no pose or joint noise (as box carry).
- **Mid-task start** (p = 0.3, train only):
  - frame uniform in `ref_contact_window` [door start, release], capped at T−2;
  - robot at E·ref(t0) (coupled to the fridge, so the hand stays on the handle);
  - door at `door_angle[t0]`, `door_vel[t0]`;
  - no noise.
  - The seal is a pure function of q, so the seal state is automatically consistent: beyond q1 iff the reference is.
- **Episode tracker `track()`:** runs once per env step, first called from the terminations, so
  rewards and metrics in the same step see the update. It keeps:
  - running max door angle (`door_max`, `door_max_prev`);
  - `touched` = active hand–bar force > 1 N;
  - `reached` = hand capsule centre < 6 cm from the hook point;
  - `hooked` = touched while the hand centre is in the handle gap box.
- **Handle gap box** (door frame, same definition as `retarget.py` `retreat_needed`):
  door face < x < bar outer surface, |y + 0.47| < 6 cm, z within the bar (+ handle dz DR).

### Observations (dims printed by `check_env.py`)

- Actor **181** = mjlab tracking actor without state estimation (command 58, motion_anchor_ori_b 6,
  base_ang_vel 3, joint_pos 29, joint_vel 29, actions 29), plus:
  - projected_gravity 3;
  - motion_handle_pose_b 9 (reference handle pose, door at the reference angle, in the reference anchor frame);
  - motion_door_angle 1;
  - active_hand one-hot 2;
  - door_angle 1 (privileged);
  - handle_pose_b 9 (actual handle site in the pelvis frame, privileged);
  - phase 2 (clip progress, free flag).
  - No contact forces.
- Critic **356** = mjlab tracking critic (command 58, anchor pos 3 / ori 6, body_pos 42, body_ori 84,
  lin/ang vel 3+3, joints 29+29, actions 29), plus:
  - the 33 fridge actor terms above;
  - free_progress 1;
  - door_vel 1;
  - door_constraint_torque 1 (`qfrc_constraint` on the door dof / 20 N·m, clipped ±5). The fridge–door
    pair is excluded, so the only door contacts are the robot's. This is therefore the robot's hinge
    torque plus the hinge joint-limit and frictionloss constraint torques;
  - hand_bar_forces 6 (both hands vs bar, pelvis frame, /100 N, clipped ±5);
  - door_contact_forces 27 (the 9 `CONTACT_OBS_BODIES` vs the door body);
  - fridge_dr_params 7 (seal scale, damping scale, mass scale, handle dz, dx, dy, dyaw).
- Action **29** (joint position). The seal term adds 0 dimensions.
- Critic 356 is the 355 printed by `check_env.py` before the critic fixes plus this 1-dim term.
  It is counted, not run.

### Rewards (weights in `fridge.yaml`; mjlab multiplies every term by step_dt = 0.02)

Weights below are the M1 values (runs 1–2). Run 3 (M2-train-003) changed hook_progress 4.0 → 2.0,
free_upright 0.5 → 2.0, free_posture 0.5 → 1.0, fall −10 → −50 and base_stability −0.05 → −0.15
(`docs/experiment_log.md`, 2026-12-14); `fridge.yaml` has the current values.

| Term | Definition | Weight |
|---|---|---|
| motion_global_root_pos / root_ori / body_pos / body_ori / body_lin_vel / body_ang_vel | mjlab tracking kernels (box-carry stds) × in_clip | 1.0 / 0.5 / 1.0 / 1.0 / 1.0 / 1.0 |
| door_angle_tracking | exp(−((q − q_ref)/0.25)²) × in_clip | 1.0 |
| hook_progress | [ref contact window] × [active hand–bar force > 1 N] × clip(Δ(episode max q)/dt, 0, 3 rad/s). Only new maxima pay, so the episode total ≤ weight × (max q − start q) | 4.0 |
| hand_out_of_gap | active hand centre outside the gap box × free × opened | 1.0 |
| free_door_contact | any robot–door force > 1 N × free | −1.0 |
| free_posture | exp(−mean((q − q_default)²)/0.3²) × free × opened (q_default = robot init_state pose) | 0.5 |
| free_upright | exp(−\|g_xy\|²/0.2²) × free × opened | 0.5 |
| door_below_target | clip((60° − q)/60°, 0, 1) × free | −1.0 |
| door_pushed_closed | robot–door contact × clip(−q̇, 0, 2), off while the reference door is closing | −1.0 |
| base_stability | \|ω_xy\|² + \|g_xy − g_ref,xy\|², g_ref = reference pelvis (clip) / upright (free) | −0.05 |
| action_rate_l2, joint_limit, self_collisions, energy | as box carry | −0.1, −10, −10, −2e-4 |
| success_bonus | 1 on the last step if success (gives 200 × 0.02 = 4.0) | 200 |
| fall | fall_height or fall_orientation fired | −10 |

"opened" = the episode's max door angle ≥ 60° (critic fix 4). The free-phase positives (≈ 4.0 per
episode at full value, as much as the success bonus) are not paid to a policy that never opens the
door. The free-phase penalties (free_door_contact, door_below_target) are not gated.

All 21 terms are separate `RewardTermCfg`s, so each is logged as `Episode_Reward/<name>` (term list
printed by the check).

### Terminations

- `motion_end` (time_out);
- `fall_height` (pelvis < 0.35 m);
- `fall_orientation` (1.0 rad from the reference pelvis tilt, or |g_z| backstop 0.2);
- mjlab `anchor_pos` (z 0.25 m), `anchor_ori` (0.8), `ee_body_pos` (z 0.25 m, feet + wrists): all
  three gated to the clip, off in the free phase;
- mjlab `time_out` (7.0 s, above the longest episode of 226 + 100 steps).
- **`is_finite_horizon = True`** (`env_cfg.py`, critic fix 1). The episode end at clip + free phase
  is part of the task. Before this fix, mjlab passed `time_outs` to rsl_rl, and PPO bootstrapped
  V(s_last) at `motion_end` as if the episode were cut off. That inflated the end-of-episode terms
  (success bonus, free-phase terms) by about 1/(1−γ). Now `dones` still ends the episode (the
  wrapper sends terminated | truncated) and no value is bootstrapped. `motion_end` keeps
  `time_out=True` so the metrics can still tell completed episodes from early terminations.

### Success, metrics, taxonomy

- **Success:** on the last step, door ≥ 60° AND upright (pelvis > 0.55 m, tilt < 30°) AND active hand
  out of the gap box.
- **Logged:** `success` and the components `end_door`, `end_upright`, `end_retreat`, `end_end`. Each has a
  `_pg` variant, as do `touched`, `reached`, `hooked`, `seal_broken`, `door_max_open`.
  `precontact_start` is also logged. All of these use reduce = last.
- **`_pg` convention (box carry's):** value × [pre-contact start]. The pre-contact rate is
  mean(x_pg) / mean(precontact_start).
- **Taxonomy (`fail_*_pg`, one per failed pre-contact episode):**
  - early termination: (a) never touched; (f) touched, door max < 60°; `fell_after_open` (extra
    category, not in CLAUDE.md §3);
  - time limit reached: (g) door max ≥ 60° but an end condition failed; (b) never touched;
    (c) touched, never hooked; (d) hooked, door max ≤ q1; (e) hooked, q1 < door max < 60°.
  - Early terminations include tracking-deviation terminations (see `Episode_Termination/*`).

### DR (train task only, from iteration 0)

| Parameter | Range | Mode |
|---|---|---|
| seal τ_max | ×U[0.7, 1.3] | reset |
| hinge damping | ×U[0.5, 2] (`dr.joint_damping`, scale of the MJCF value) | reset |
| door body mass + inertia | ×U[0.75, 1.5] (`pseudo_inertia`) | startup (a reset would trigger set_const for all envs every step) |
| fridge placement | xy U(±2 cm), yaw U(±3°) about the hinge | reset (command) |
| handle height (bar, standoffs, site) | U(±1 cm). The bar top must stay below the door top (+1.1 cm room); at −1 cm the reference hook height 0.67 m is still 0.5 cm inside the hookable range | reset |
| PLUTO actuator DR | legs/waist/arm kp/kd per joint (`per_joint_pd_gains`), armature, frictionloss, damping, delay 0–4 physics steps | startup |
| friction | feet 0.3–1.2, upper body 0.4–1.0 | startup |
| base COM, encoder bias | mjlab tracking | startup |
| pushes | mjlab tracking velocity push every 1–3 s; range × 0.5 inside the reference contact window | interval |

Why the pushes are halved in contact: a full ±0.5 m/s pelvis kick while the hand is hooked behind
the bar can tear the hook out or drive the arm through the bar. The full range is kept outside
contact. Hinge frictionloss is not randomised (the spec allows "damping/friction"; damping only).

### Checks (`check_env.py`, the one completed run: 512 envs, 300 steps per policy)

| Check | Result |
|---|---|
| door joint `fridge/door_hinge`, link groups = 18 collision bodies, sensors (hand_bar 2 primaries, door 18) | PASS |
| `_pg` metrics are 0 at every step of every mid-task-start env (zero, random, reference-action rollouts) | PASS: 0 violations. Episode ends: zero 2012 pre-contact / 838 mid-task; random 2901 / 1205; reference 2589 / 1055 |
| no NaN in obs/reward | PASS (all three) |
| mid-task starts: door at the reference angle | PASS: max error 0.00 deg; door > q1 in 498/512 |
| mid-task starts: seal state consistent | PASS |
| mid-task starts: hand at the handle | PASS: hand centre → hook point median 0.59 cm, p90 0.98, max 3.40; hand in gap box 1.000. After one reference-action step, hand–bar force > 1 N in only 0.031 of envs (median 0 N, max 62.2 N): the hook point is the gap centre, so the capsule sits about 5 mm from the bar until it pulls |
| Eval task: no events, no mid-task starts, 11 clips | PASS |
| seal torque | **FAIL in that run, from a check bug, not an env bug.** All 361 closed envs had qfrc < 0, range −23.36 … 0 N·m (= 18 × 1.298 at the top of the DR range); tau_scale 0.703–1.298. The value comparison used the post-step angle against a torque computed before the last substep. Fixed (the check now calls `apply_actions()` and compares with the current q), **not rerun**. |

- Reference door angle after a 2 s free coast from the clip end (retarget coast model): min 25.7°,
  median 90.6°. Below 60° in 1/44 train clips: **s20_3000 (25.7°)**. Its reference door is closing at
  the clip end, so tracking that clip cannot end in success.
- **Critic fix 2:** s20_3000 is excluded from `train` (`split.yaml` `excluded`; 43 train clips). The
  exclusion lives in `check_retarget.py` `MANUAL_EXCLUDE`, so regenerating the split keeps it.
- **Eval clips s108_573 and s110_3720** have the same property (reference door at clip end 59.1° /
  52.3°; the critic's coast estimates are 38–50° / 32–43°). They are kept in eval and noted in
  `split.yaml` `eval_notes` (from `check_retarget.py` `EVAL_NOTES`). On these 2 of 11 eval clips the
  reference alone cannot meet "≥ 60° at episode end"; a policy can still succeed by keeping the door
  open.
- **M0d vs M1 criterion.** M0d's replay gate counted the **peak** door angle (≥ 60° at any time,
  including the post-clip coast). M1 success requires ≥ 60° **at the end of the episode**. The 92.5%
  M0d pass rate is therefore not an upper bound for M1 success.
- Untrained rollouts (episode-end means over ended episodes; zero / random / reference-joint-target actions):
  - success_pg 0.000 / 0.000 / 0.000;
  - fail_a_pg 0.634 / 0.627 / 0.640;
  - fail_f_pg 0.064 / 0.079 / 0.070.
  - Most episodes end by falling (or by tracking-deviation termination) before contact.

**How to check (when the machine is cool, with a thermal watchdog):**
```
cd system1/skills/fridge
PYTHONPATH=.:/home/sid/projects25/src /home/sid/bheema_rl_env/bin/python -m fridge.scripts.check_env --num-envs 64
```

## S1 — depth student (DAgger), pipeline built 2026-12-16, not trained

Distils the run-3 teacher (`M2-train-003/model_47997.pt`, held-out nominal 366/500) into a policy
that reads no privileged fridge state. Nothing has been trained; no student result exists yet.

Update (2026-12-18): students have since been trained (`student/docs/experiment_log.md`). The
custom DAgger loop (S1-train-001) was stopped; S1-train-002 (rsl_rl Distillation, model_2999)
scores 92/500 = 18.4% [15.2, 22.0] held-out. The two-teacher student S2M-train-002 (model_20000)
scores fridge 222/500 = 44.4% [40.1, 48.8], box carry 53/500 = 10.6% [8.2, 13.6].

### Files

| File | What |
|---|---|
| `fridge/tasks/config/student.yaml` | teacher ckpt, reference mode, depth (backend, 64×36, 0.05–3 m, 2 frames, train-time noise/dropout), network, DAgger schedule |
| `fridge/tasks/student_obs.py` | `motion_anchor_ori_odom`, `motion_handle_pose_nominal`, `HeadDepth` (frame-stack term), `MountedPinholePatternCfg`, `head_depth_sensor_cfg` |
| `fridge/tasks/cfg/student.py` | `fridge_student_env_cfg`: teacher env cfg + depth sensor + `student` / `depth` groups; `PRIVILEGED_TERMS` list |
| `fridge/tasks/__init__.py` | registers `Fridge-G1-Student` (train cfg, same DR/pushes/mid-task starts/placement DR as the teacher) and `Fridge-G1-Student-Eval` (eval clips, nominal) |
| `fridge/tasks/student_policy.py` | `build_teacher` (rsl_rl `MLPModel`, frozen, deterministic mean), `build_student` (rsl_rl `CNNModel`), `load_student` |
| `fridge/scripts/train_student.py`, `train_student.sh` | DAgger loop, logging, checkpoints, resume |
| `fridge/scripts/check_student.py` | obs check + placement-invariance check + depth PNG dump |
| `fridge/scripts/bench/student_depth_benchmark.py` | camera vs raycast steps/s → `docs/student_benchmark.md` |
| `s2/evals/adapters/fridge_student.py` | eval adapter (student policy loader, depth ablation) |
| `s2/evals/core/runner.py`, `core/obs_check.py`, `adapters/__init__.py`, `run.sh`, `sweep.sh`, `report.py` | small hooks: adapter `load_policy`, skip absent obs groups + check the `student` group, `fridge_student` skill name |

### Observation groups in the student env

- `actor`: the teacher's 181-dim obs, **corruption off** (labels come from the clean teacher; the
  teacher was trained with obs noise, zero noise is inside that distribution).
- `student` (171): `command` 58 (reference joint pos/vel), `motion_anchor_ori_odom` 6,
  `base_ang_vel` 3, `joint_pos` 29, `joint_vel` 29, `actions` 29, `projected_gravity` 3,
  `motion_door_angle` 1, `active_hand` 2, `phase` 2, `motion_handle_pose_nominal` 9. Train task:
  same per-term noise as the teacher's actor (mjlab tracking Unoise on IMU/joints).
- `depth` [2, 36, 64]: `HeadDepth`, newest frame first.
- `critic`: dropped.

Excluded (asserted at cfg build, and listed by `check_student.py`): `handle_pose_b`, `door_angle`,
`door_vel`, `door_constraint_torque`, `hand_bar_forces`, `door_contact_forces`, `fridge_dr_params`,
`free_progress`, `motion_anchor_pos_b`, `motion_anchor_ori_b`, `motion_handle_pose_b`,
`base_lin_vel`, `body_pos`, `body_ori`.

### Reference terms: what leaks the fridge pose and what doesn't

`motion.py` places every reference quantity with the per-episode fridge transform E (yaw about the
hinge + xy offset, ±6°, ±5 cm). Pre-contact starts put the robot at `ref(0) + env origin`, **not**
at E; mid-task starts put it at `E * ref(t0)`.

- Teacher `motion_anchor_ori_b` = E-placed reference torso orientation in the robot torso frame. At
  a pre-contact start it is exactly the fridge yaw offset. **Leaks**; not given to the student.
- Student `motion_anchor_ori_odom`: same quantity with the reference placed by S instead of E, where
  S = E for mid-task starts and S = env origin for pre-contact starts. In both cases S is "the
  transform that put the robot where it started", so the term equals
  `robot(t)^-1 * robot(t0) * ref_clip(t0)^-1 * ref_clip(t)`: the reference's motion since the start,
  re-anchored to the robot's start pose. It depends only on the clip and the robot's own odometry.
  On hardware this needs torso yaw odometry over a ≤ 7 s episode (IMU yaw drift), and the
  robot has to start roughly at the clip's start pose relative to the fridge (the precondition that
  a `walk_to` skill would have to meet).
- `motion_handle_pose_b` (reference handle in the reference torso frame) is E-invariant (both sides
  are E-placed) but includes the ±1 cm handle-height DR. The student gets
  `motion_handle_pose_nominal`, the same with the handle at its nominal height.
- `command`, `motion_door_angle`, `phase`, `active_hand`: from the clip only.

Placement-invariance check (`check_student.py`, 64 envs, raycast backend; the camera-backend run also passed, eval clips, placement DR on at train
ranges, no velocity noise; all 11 clips had ≥ 2 envs; offsets up to 6.6 cm / 6.0°). Max spread
between envs on the same clip at step 0:

| vector | spread |
|---|---|
| student, all 171 dims | 5.4e-07 (float noise in `motion_handle_pose_nominal`; every other term 0.0) |
| teacher `motion_anchor_ori_b` | 0.180 |
| teacher `handle_pose_b` | 0.199 |
| depth | 0.778 |

So the student's non-image input carries no placement information at a pre-contact start; the
depth image does.

### Depth

- Mount: the D435 pose from `cfg/camera.py` on `torso_link`, fovy 58°, 64×36 → 89.2° horizontal.
- Value: z-depth clipped to [0.05, 3] m, divided by 3; no return / beyond 3 m → 1.0. Train task
  only: N(0, 1 cm) additive noise and 2% per-pixel dropout (→ 0.0, like sensor holes). Eval/play:
  no augmentation.
- Frame stack: 2 consecutive frames (20 ms apart). Reset envs fill the stack with their first
  frame. Updated once per env step (`common_step_counter` stamp), so repeated obs calls in a step
  don't shift the stack.
- Backend: camera (mujoco_warp depth render, `use_textures=False`). The raycast backend
  (`RayCastSensor` on `torso_link`, mount pose folded into the ray pattern, ray distance × cos →
  z-depth, rows flipped to top-first) gives the same image; it is kept as an option. Numbers:
  `docs/student_benchmark.md`.
- What it sees (frames at steps 0/40/80/120/180 of one teacher episode, 160×90 RGB, and the 64×36
  depth frames from `check_student.py`): floor, own hands/forearms and legs, the fridge side/door on
  the right; the handle is near the image edge until the hand is close, and the opened door fills
  the upper right later.

### Network

rsl_rl `CNNModel`: CNN on `depth` (conv 16-5×5/2, 32-3×3/2, 32-3×3/2, ELU, flatten → 576)
concatenated with the normalised 171-dim `student` vector → MLP 512-256-128 → 29 actions,
deterministic. 565,645 parameters. Teacher: 1024-512-256-128 MLP, 181 inputs.

### DAgger loop (`train_student.py`)

- Per iteration: 24 env steps × N envs. Every step: teacher mean action from `actor` (label);
  student action; executed action = teacher with probability beta (independent per env per step),
  else student. Student obs normaliser updated from rollout obs.
- beta: linear 1.0 → 0.0 over iterations 0–500, then 0.
- Update: MSE(student, teacher mean) on the iteration's rollout (online DAgger, no aggregation
  across iterations), 2 epochs × 4 minibatches, Adam 5e-4, grad-norm clip 1.0. Depth stored fp16.
- Env, DR, pushes, mid-task starts (0.3), placement DR, start velocity noise: the teacher's train
  task unchanged. Mid-task-start episodes are trained on too; only `_pg` metrics count.
- Logs (tensorboard, `--wandb` syncs it): `Loss/mse`, `Loss/rollout_action_mse` (student vs
  teacher on visited states, before the update), `DAgger/beta`, `DAgger/teacher_action_frac`,
  `Perf/*`, and every `Episode_Metrics/*`, `Episode_Termination/*`, `Episode_Reward/*` key the env
  logs, averaged the same way as rsl_rl's logger (so `success_pg`, `precontact_start`, door metrics
  and the `fail_*_pg` taxonomy are directly comparable with the teacher's curves). Note:
  `success_pg` etc. mix teacher and student actions while beta > 0.
- Checkpoints: `model_<it>.pt` every 250 iterations, the first iteration and the last; contains the
  student state, optimiser, iteration, the student cfg, obs shapes and the teacher ckpt path.
  `--resume` continues the counter in a new run dir. `params/` holds student.yaml, fridge.yaml,
  robot.yaml, split.yaml, env.yaml (resolved env cfg), run.yaml.

### Eval

`evals/run.sh fridge_student --ckpt <model_N.pt> [--start-dist train] [--condition C]`: same env
protocol, recorder, success, phases, Wilson CIs and summary as `fridge`; default task
`Fridge-G1-Student-Eval`. Conditions: `nominal`, physics ranges, and `zero` / `freeze` applied to
the **depth** input (all zeros / first frame held), which replaces the object-observation ablation.
`noise:` / `delay:` are rejected (they corrupt object-pose obs the student doesn't have).

Important: the nominal held-out eval has **no fridge placement offset**, so a student that ignores
depth and just follows the reference could score well there. The perception test is
`--start-dist train` (placement ±5 cm / ±6° + start velocity noise), with and without `zero`.

### Checks run (2026-12-16, GPU shared with the box-carry job)

| Check | Result |
|---|---|
| student obs contain no privileged term | PASS (list above) |
| placement invariance at step 0 | PASS (table above) |
| camera vs raycast give the same image | PASS by eye + step-0 depth mean 0.4238 / 0.4237 |
| `build_teacher` = rsl_rl runner inference policy | PASS, max abs action difference 0.0 over 20 steps × 16 envs |
| DAgger smoke: 3 iterations, 64 envs, then `--resume` for 2 more | PASS: checkpoints written, iteration counter continued (3, 4), 83 scalar tags incl. all `Episode_Metrics/*_pg`. Run dirs deleted afterwards |
| eval smoke: `fridge_student`, 32 envs, nominal and `zero`, `--start-dist train`, `--check-obs 2` | PASS: all harness checks true, `depth_ablation` recorded in `options`, student obs = clean recompute (0.0). Success numbers from a 3-iteration student are meaningless and not reported |

How to check:
```
cd system1/skills/fridge
PYTHONPATH=.:/home/sid/projects25/src MUJOCO_GL=egl /home/sid/bheema_rl_env/bin/python \
  -m fridge.scripts.check_student --num-envs 64 [--backend camera|raycast]
```
