# system2/scene: RoboCasa kitchen scenes

`robocasa_kitchen.py` builds one RoboCasa kitchen that contains a refrigerator, renders
it headlessly to PNG, and writes the ground-truth scene state to `scene.json`. The JSON
is the reference that the System 2 VLM scene description is scored against, and what
the mock VLM returns in tests.

## What it builds

- Task: `FridgeKitchen`, a subclass of RoboCasa's atomic `OpenFridge` task. RoboCasa
  samples one object inside the fridge (`door_obj`) and 1 to 3 distractors on the counter
  next to the fridge. The subclass adds 2 more counter objects from the
  fruit/vegetable/drink/dairy groups. The fridge door starts closed.
- Robot: RoboCasa needs a robot in the env. It uses the default `PandaOmron` (Panda arm
  on a mobile base). Its geoms are made fully transparent before rendering, so it does
  not show in the images. Its collision geoms are still in the sim. Pass `--show-robot`
  to render it.
- Views (800x600, `fovy` 60 deg, MuJoCo free cameras):
  - `view_front`: G1 eye height (1.25 m), 2.6 m in front of the fridge, facing it.
  - `view_wide`: fridge and the object counter together, 3.5 m back.
  - `view_counter`: 1.4 m from the counter that holds the most objects, looking down at
    them from eye height.
  - `view_overview`: oblique top view with the walls hidden, looking in the direction
    the fridge faces (so the fridge wall is at the back).
  Eye-height views are pulled in along their ray if a wall is between the camera and the
  target (`mj_ray` against the wall geoms).

## Install (done 2026-12-19)

With pixi (from the repository root): `pixi run -e robocasa robocasa-assets` once, then
`pixi run -e robocasa export-kitchen` for the live demo's kitchen. The manual venv install
below is the one the recorded results used.

Follows the RoboCasa README (github.com/robocasa/robocasa). It recommends Python 3.11
through conda. Conda is not installed here, so a uv-managed CPython 3.11 already on the
machine was used with `python -m venv`. Nothing was installed into other envs and no
sudo was used.

```sh
cd system2
python3.11 -m venv .venv-robocasa   # any CPython 3.11
.venv-robocasa/bin/pip install --upgrade pip
mkdir -p scene/third_party && cd scene/third_party
git clone --depth 1 https://github.com/ARISE-Initiative/robosuite      # master, as RoboCasa requires
git clone --depth 1 https://github.com/robocasa/robocasa
(cd robosuite && ../../../.venv-robocasa/bin/pip install -e .)
(cd robocasa  && ../../../.venv-robocasa/bin/pip install -e .)
cd ../..
env -u PYTHONPATH .venv-robocasa/bin/python -m robocasa.scripts.setup_macros
yes y | env -u PYTHONPATH .venv-robocasa/bin/python -m robocasa.scripts.download_kitchen_assets
```

Versions installed:

| Package | Version / commit |
|---|---|
| Python | 3.11.16 (uv-managed CPython) |
| robocasa | 1.0.1, commit `8471065f52d088a0070d310c0d6ed599d099089e` (2026-12-03) |
| robosuite | 1.5.2, master commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (2026-07-11) |
| mujoco | 3.3.1 (pinned by robocasa; robosuite alone would install 3.9.0, which pip downgraded) |
| numpy / numba / scipy | 2.2.5 / 0.61.2 / 1.15.3 (pinned by robocasa) |
| torch / lerobot / gymnasium | 2.7.1 / 0.3.3 / 0.29.1 (robocasa dependencies, not used here) |

`pip check` reports no broken requirements when it runs without the ROS `PYTHONPATH`.

## Disk use

| Item | Size |
|---|---|
| `.venv-robocasa` (mostly torch + CUDA wheels pulled in by lerobot) | 7.2 GB |
| `third_party/robocasa` incl. assets | 23 GB |
|   `objects/aigen_objs` | 13 GB |
|   `objects/objaverse` | 6.2 GB |
|   `objects/lightwheel` | 1.5 GB |
|   `fixtures` | 1.4 GB |
|   `generative_textures` | 1.2 GB |
|   `textures` | 0.5 GB |
| `third_party/robosuite` | 0.9 GB |

The downloads came to about 22 GB, not the "~10 GB" the RoboCasa README states. The
default object registries are `objaverse` and `lightwheel`, so the 13 GB `aigen_objs`
pack is not used by this script. It can be deleted if space is needed (not done).

## Run

```sh
cd system2/scene
env -u PYTHONPATH MUJOCO_GL=egl ../.venv-robocasa/bin/python robocasa_kitchen.py \
    --layout 40 --style 58 --seed 1 --out out/l40_s58_seed1
```

Args: `--layout` (RoboCasa layout id), `--style` (style id), `--seed`, `--out DIR`,
optional `--width`/`--height` (default 800x600), `--show-robot` and `--box`.

`--box` adds a static cardboard-brown box (0.336 x 0.336 x 0.340 m, the box-carry box from
`system1/skills/boxcarry/boxcarry/data/diplo.yaml`) on the floor in front of the fridge, at the
first candidate offset clear of fixture footprints. It is visual only (geom group 1, no
contacts) and is recorded in `scene.json` as `box_0` (`on: floor`):

```sh
env -u PYTHONPATH MUJOCO_GL=egl ../.venv-robocasa/bin/python robocasa_kitchen.py \
    --layout 40 --style 58 --seed 1 --box --out out/l40_s58_seed1_box
``` One scene took 5.7 s
wall time (layout 40) on this machine. Re-running the same layout/style/seed gave an
identical `scene.json`. Use `MUJOCO_GL=osmesa` if EGL is not
available (not tested).

Saved outputs:

- `out/l11_s34_seed0/`: layout 11, style 34, bottom-freezer fridge in a nook beside
  tall cabinets. 39 fixtures, 5 objects (jam in the fridge; broccoli, tongs, garlic,
  cream cheese stick on `counter_2`).
- `out/l40_s58_seed1/`: layout 40, style 58, French-door fridge. 24 fixtures, 4 objects
  (jug in the fridge; broccoli, garlic, potato on `counter_1`).
- `out/l40_s58_seed1_box/`: the same kitchen with `--box`; `box_0` at (2.40, -3.59) in front
  of the stove, beside the fridge, visible in the front, wide and overview views.

## scene.json

```json
{"source": "robocasa", "layout": 40, "style": 58, "seed": 1, "frame": "world, metres",
 "task_lang": "Open the fridge doors.", "robot_visible": false,
 "fixtures": [{"id": "fridge_0", "category": "fridge", "position": [3.3015, -4.2895, 0.89],
               "yaw": -1.5705, "size": [w, d, h], "state": {"door_open": false},
               "robocasa_name": "fridge_right_group", "robocasa_class": "FridgeFrenchDoor"}, ...],
 "objects": [{"id": "potato_0", "category": "potato", "position": [3.4667, -2.7039, 0.9513],
              "on": "counter_1", "relation": "on", "hidden_behind_door": false,
              "robocasa_name": "extra_counter_2"}, ...],
 "cameras": [{"name": "view_front", "image": "view_front.png", "pos": [...], "lookat": [...],
              "fovy": 60.0, "width": 800, "height": 600, "walls_hidden": false}, ...]}
```

- Ids are `category_index`. Indices are assigned in sorted RoboCasa-name order for
  fixtures and in sampling order for objects, so they are stable for a given
  layout/style/seed.
- Fixture `position` is the RoboCasa fixture origin (body centre). `yaw` is the
  rotation about z; the fixture front faces `(sin yaw, -cos yaw)`.
- Fixture categories come from the RoboCasa class (`isinstance`). Walls, floors, wall
  accessories (light switches, outlets) and cabinet panels are not exported.
- `state.door_open` is exported for fridges, cabinets, microwaves, ovens and
  dishwashers that have door joints (RoboCasa `is_open`, threshold 0.90 of range). Drawer
  state is not exported.
- Object `position` is the root-body position after 20 zero-action control steps.
  `on` is the fixture RoboCasa used to place the object. `relation` is `"in"` for
  enclosing fixtures (fridge, cabinet, drawer, ...) and `"on"` otherwise.
  `hidden_behind_door` is true when the object is inside a fixture whose door is
  closed. Such objects cannot be seen in any view, so a VLM should not be expected to
  report them.

## Licenses

- RoboCasa code: MIT (`third_party/robocasa/LICENSE`). Per the RoboCasa README, its
  assets and datasets are CC BY 4.0 (attribution required).
- robosuite code: MIT (`third_party/robosuite/LICENSE`).
- Object assets: the asset READMEs point to the NVIDIA Hugging Face dataset
  `nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`. The terms of that
  dataset have not been checked. Objaverse objects come from Sketchfab uploads that carry
  their own per-object Creative Commons licenses (some may be NC or SA). The terms of the
  AI-generated (`aigen`) objects and generative textures have not been verified either.
  Check them before publishing images or datasets made from these assets.

## Known issues

- The ROS Jazzy `PYTHONPATH` (Python 3.12 site-packages) leaks into the venv. Pip
  printed a spurious `generate-parameter-library-py requires typeguard` conflict because
  of it. Run with `env -u PYTHONPATH`. The script also imports with it set, but that is
  not guaranteed.
- `mujoco.Renderer` shows collision geoms (group 0, red/green) unless they are disabled.
  The script turns group 0 off, as robosuite does.
- The overview for layout 11 is cluttered: a tall cabinet run sits in front of the
  fridge from that angle. The eye-height views are the ones meant for the VLM.
- Objects are small in `view_front` and `view_wide`. Use `view_counter` to identify
  them.
- The Panda is hidden only visually. A G1 is not in the scene. Putting the G1 into a
  RoboCasa kitchen is separate work.
- robosuite warns that `robosuite_models`, `mink` and `mimicgen` are not installed.
  None of them is needed for this script.
