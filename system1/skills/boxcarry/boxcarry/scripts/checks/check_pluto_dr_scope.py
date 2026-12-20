"""Measures the per-actuator kp/kd DR spread PLUTO's mimic DR task applies.

dr.pd_gains selects actuators by asset_cfg.actuator_ids; joint_names does not
narrow it, so every gain term hits all actuators and the last one wins.

    python -m boxcarry.scripts.checks.check_pluto_dr_scope [--num-envs 256]
"""

from __future__ import annotations

import argparse

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import pluto.mimic  # noqa: F401  Registers Pluto-Mimic-*.

# Intended kp ranges from pluto/mjlab_g1/randomisation.py and
# pluto/mimic/randomisation.py.
INTENDED = {"leg": (0.95, 1.05), "arm": (0.92, 1.06), "waist": (0.75, 1.25)}


def group(name: str) -> str:
    """PLUTO DR group of an actuator name."""
    if name.startswith("waist"):
        return "waist"
    if any(k in name for k in ("hip", "knee", "ankle")):
        return "leg"
    return "arm"


def main() -> None:
    """Entry point; see the module docstring."""
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Pluto-Mimic-Dance17-G1-DR")
    p.add_argument("--num-envs", type=int, default=256)
    args = p.parse_args()

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    gain_terms = [k for k, v in cfg.events.items()
                  if v.func.__name__ == "pd_gains"]
    print("pd_gains terms, in application order:", gain_terms)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    m = env.sim.model
    gain0 = env.sim.get_default_field("actuator_gainprm")
    bias0 = env.sim.get_default_field("actuator_biasprm")
    kp = (m.actuator_gainprm[:, :, 0] / gain0[None, :, 0]).cpu()
    kd = (m.actuator_biasprm[:, :, 2] / bias0[None, :, 2]).cpu()
    names = env.scene["robot"].actuator_names
    n_bad = 0
    print(f"{'actuator':<28}{'grp':>6}{'kp_min':>8}{'kp_max':>8}"
          f"{'kd_min':>8}{'kd_max':>8}  intended kp")
    for i, n in enumerate(names):
        g = group(n)
        lo, hi = INTENDED[g]
        ok = kp[:, i].min() >= lo - 1e-6 and kp[:, i].max() <= hi + 1e-6
        n_bad += not ok
        print(
            f"{n:<28}{g:>6}{kp[:, i].min():>8.3f}{kp[:, i].max():>8.3f}"
            f"{kd[:, i].min():>8.3f}{kd[:, i].max():>8.3f}  {lo}-{hi}"
            f"{'' if ok else '  OUTSIDE'}"
        )
    print(f"actuators outside intended kp range: {n_bad}/{len(names)}")
    env.close()


if __name__ == "__main__":
    main()
