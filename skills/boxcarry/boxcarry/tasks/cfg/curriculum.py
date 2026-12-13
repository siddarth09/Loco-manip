"""Box-mass curriculum term (train subset only); drives the reset-mode box_mass event."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from boxcarry.tasks.cfg.events import BOX_MASS_EVENT
from boxcarry.tasks.cfg.metrics import OFF_FLOOR_METRIC
from boxcarry.tasks.curriculum import box_mass_curriculum
from boxcarry.tasks.rl_cfg import boxcarry_ppo_runner_cfg


def set_mass_curriculum(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    bx = y["box"]
    mc = bx["mass_curriculum"]
    lo, hi = (float(x) for x in bx["mass_range_kg"])
    levels = tuple(tuple(float(v) for v in lv) for lv in mc["levels_kg"])
    assert levels[-1] == (lo, hi), (levels[-1], (lo, hi))
    cfg.curriculum = {"box_mass": CurriculumTermCfg(
        func=box_mass_curriculum,
        params={
            "levels_kg": levels, "nominal_kg": float(bx["mass_nominal_kg"]),
            "event_name": BOX_MASS_EVENT,
            "advance_frac": float(mc["advance_off_floor_frac"]),
            "ema_alpha": float(mc["ema_alpha"]),
            "min_iters_per_level": int(mc["min_iters_per_level"]),
            "fallback_iters_per_level": int(mc["fallback_iters_per_level"]),
            "steps_per_iter": int(boxcarry_ppo_runner_cfg().num_steps_per_env),
            "off_floor_metric": OFF_FLOOR_METRIC,
        },
    )}
