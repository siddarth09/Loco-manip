"""Build an mjlab Scene (CPU) with box carry's identified G1 + the fridge entity; print wiring.

  PYTHONPATH=/home/sid/projects25/src:../boxcarry:. python -m fridge.scripts.check_fridge_scene
"""

from __future__ import annotations

import sys

import torch

from mjlab.scene import Scene, SceneCfg

from fridge.assets import seal
from fridge.assets.fridge import DOOR_BODY, DOOR_JOINT, FRIDGE_BODY, HANDLE_BAR, fridge_entity_cfg


def main() -> int:
    from boxcarry.tasks.robot import get_boxcarry_robot_cfg

    scene = Scene(
        SceneCfg(num_envs=1, entities={"robot": get_boxcarry_robot_cfg(),
                                       "fridge": fridge_entity_cfg()}),
        device="cpu",
    )
    m = scene.compile()
    ok = True

    jn = f"fridge/{DOOR_JOINT}"
    has_joint = jn in [m.joint(i).name for i in range(m.njnt)]
    print(f"door joint {jn}: {'found' if has_joint else 'MISSING'}")
    ok &= has_joint

    pairs = {(m.body(a).name, m.body(b).name)
             for a, b in zip(m.exclude_signature >> 16, m.exclude_signature & 0xFFFF)}
    ex = (f"fridge/{FRIDGE_BODY}", f"fridge/{DOOR_BODY}") in pairs
    print(f"fridge/door contact exclude: {ex}")
    ok &= ex

    bar, hand = m.geom(f"fridge/{HANDLE_BAR}").id, m.geom("robot/left_hand_collision").id
    collide = bool((m.geom_contype[bar] & m.geom_conaffinity[hand])
                   or (m.geom_contype[hand] & m.geom_conaffinity[bar]))
    print(f"hand capsule radius={m.geom_size[hand][0]:.3f} m, hand<->handle collision filter: {collide}")
    ok &= collide

    q = torch.tensor([0.0, 0.02, 0.05, 0.1])
    print(f"seal_torque(torch {q.tolist()}) = {seal.seal_torque(q).tolist()}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
