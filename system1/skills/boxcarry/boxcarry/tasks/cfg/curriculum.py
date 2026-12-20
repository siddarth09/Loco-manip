"""Box-mass, robustness, clip-sampling and live-reward curriculum terms.

Train subset only.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from boxcarry.tasks.cfg.events import BOX_MASS_EVENT, HELDOUT_MASS_KG
from boxcarry.tasks.cfg.metrics import OFF_FLOOR_METRIC
from boxcarry.tasks.cfg.terminations import FAILURE_TERMS
from boxcarry.tasks.curriculum import (
    BoxMassCurriculum,
    ClipSampling,
    RobustnessCurriculum,
)
from boxcarry.tasks.live_rewards import LiveRewards
from boxcarry.tasks.rl_cfg import boxcarry_ppo_runner_cfg


def _steps_per_iter() -> int:
    return int(boxcarry_ppo_runner_cfg().num_steps_per_env)


def set_mass_curriculum(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Replaces cfg.curriculum with the box-mass curriculum.

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).

    Raises:
        AssertionError: If the last level is not box.mass_range_kg or a level
            from start_level on reaches the held-out eval masses.
    """
    box = y["box"]
    mc = box["mass_curriculum"]
    lo, hi = (float(x) for x in box["mass_range_kg"])
    levels = tuple(tuple(float(v) for v in lv) for lv in mc["levels_kg"])
    start = int(mc.get("start_level", 0))
    assert 0 <= start < len(levels), start
    assert levels[-1] == (lo, hi), (levels[-1], (lo, hi))
    assert all(HELDOUT_MASS_KG[0] < a <= b < HELDOUT_MASS_KG[1]
               for a, b in levels[start:]), levels
    cfg.curriculum = {"box_mass": CurriculumTermCfg(
        func=BoxMassCurriculum,
        params={
            "levels_kg": levels,
            "nominal_kg": float(box["mass_nominal_kg"]),
            "event_name": BOX_MASS_EVENT,
            "advance_frac": float(mc["advance_off_floor_frac"]),
            "ema_alpha": float(mc["ema_alpha"]),
            "min_iters_per_level": int(mc["min_iters_per_level"]),
            "fallback_iters_per_level": int(mc["fallback_iters_per_level"]),
            "steps_per_iter": _steps_per_iter(),
            "off_floor_metric": OFF_FLOOR_METRIC,
            "start_level": start,
        },
    )}


def set_robustness_curriculum(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Appends the robustness curriculum after box_mass, whose level it reads.

    Args:
        cfg: Env cfg with only the box_mass curriculum term set.
        y: Task YAML (boxcarry.yaml).
    """
    rc = y["robustness"]["curriculum"]
    levels = tuple(float(v) for v in rc["levels"])
    assert levels[0] == 0.0 and levels[-1] == 1.0, levels
    assert list(levels) == sorted(levels), levels
    assert list(cfg.curriculum) == ["box_mass"], list(cfg.curriculum)
    start = int(rc.get("start_level", 0))
    assert 0 <= start < len(levels), start
    cfg.curriculum["robustness"] = CurriculumTermCfg(
        func=RobustnessCurriculum,
        params={
            "levels": levels,
            "advance_success": float(rc["advance_success"]),
            "ema_alpha": float(rc["ema_alpha"]),
            "min_iters_per_level": int(rc["min_iters_per_level"]),
            "fallback_iters_per_level": int(rc["fallback_iters_per_level"]),
            "steps_per_iter": _steps_per_iter(),
            "success_reward_term": "success_bonus",
            "wait_for_mass_top": bool(rc["wait_for_mass_top"]),
            "mass_term": "box_mass",
            "start_level": start,
        },
    )


def set_clip_sampling(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Adds the clip-sampling term (clip_sampling, success_placed in the YAML).

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).
    """
    cs, sp = y["clip_sampling"], y["success_placed"]
    cfg.curriculum["clip_sampling"] = CurriculumTermCfg(
        func=ClipSampling,
        params={
            "mode": str(cs["mode"]),
            "floor": float(cs["floor"]),
            "ema_alpha": float(cs["ema_alpha"]),
            "ema_init": float(cs["ema_init"]),
            "low_z_max_m": float(sp["low_z_max_m"]),
            "xy_tol_m": float(sp["xy_tol_m"]),
            "success_reward_term": "success_bonus",
            "failure_terms": FAILURE_TERMS,
        },
    )


def set_live_rewards(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Adds the live reward-weight term (active with S2_LIVE_REWARDS)."""
    lr = y.get("live_rewards", {})
    cfg.curriculum["live_rewards"] = CurriculumTermCfg(
        func=LiveRewards,
        params={"poll_s": float(lr.get("poll_s", 10.0)),
                "steps_per_iter": _steps_per_iter()},
    )
