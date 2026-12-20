"""Metric terms (Episode_Metrics/<name>), replacing the tracking metrics."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from boxcarry.rewards import box_rewards
from boxcarry.tasks import metrics as task_metrics
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR
from boxcarry.tasks.cfg.terminations import FAILURE_TERMS

# Read by the box-mass curriculum (tasks/cfg/curriculum.py).
OFF_FLOOR_METRIC = "box_off_floor"
# Reset-explosion check: failure termination within this many steps (0.5 s).
EARLY_FAIL_STEPS = 25


def set_metrics(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    """Replaces cfg.metrics with the box-carry metrics."""
    rw = y["rewards"]
    lifted = float(y["box"]["lifted_m"])
    sensor = {"sensor_name": BOX_CONTACT_SENSOR,
              "force_n": float(y["box"]["contact_force_n"])}
    multi = {**sensor, "lifted_m": lifted,
             "min_links": int(rw["multi_link_contact"]["min_links"])}
    cfg.metrics = {
        "nonhand_links_in_contact": MetricsTermCfg(
            func=task_metrics.m_nonhand_links, params=sensor),
        "box_lifted": MetricsTermCfg(
            func=task_metrics.m_box_lifted, params={"lifted_m": lifted}),
        "nonhand_links_x_lifted": MetricsTermCfg(
            func=task_metrics.m_nonhand_links_x_lifted,
            params={**sensor, "lifted_m": lifted}),
        "multi_link_x_lifted": MetricsTermCfg(
            func=task_metrics.m_multi_link_x_lifted, params=dict(multi)),
        OFF_FLOOR_METRIC: MetricsTermCfg(
            func=task_metrics.BoxOffFloor, params={"lifted_m": lifted}),
        "squeeze_gate": MetricsTermCfg(
            func=task_metrics.m_squeeze_gate, params={"lifted_m": lifted}),
        "box_height_progress": MetricsTermCfg(
            func=box_rewards.BoxHeightProgress,
            params={"max_rate": float(rw["box_height_progress"]["max_rate"])}),
        "box_pos_error": MetricsTermCfg(func=task_metrics.m_box_pos_error),
        "success": MetricsTermCfg(
            func=task_metrics.m_success, reduce="last"),
        "pregrasp_start": MetricsTermCfg(
            func=task_metrics.m_pregrasp_start, reduce="last"),
        "box_off_floor_pg": MetricsTermCfg(
            func=task_metrics.m_box_off_floor_pg, params={"lifted_m": lifted}),
        "success_pg": MetricsTermCfg(
            func=task_metrics.m_success_pg, reduce="last"),
        "multi_link_x_lifted_pg": MetricsTermCfg(
            func=task_metrics.m_multi_link_x_lifted_pg, params=dict(multi)),
    }
    if "success_placed" in y:
        sp = y["success_placed"]
        cfg.metrics["success_placed_pg"] = MetricsTermCfg(
            func=task_metrics.m_success_placed_pg,
            params={"low_z_max_m": float(sp["low_z_max_m"]),
                    "xy_tol_m": float(sp["xy_tol_m"]),
                    "failure_terms": FAILURE_TERMS},
            reduce="last")
        cfg.metrics["prelift_start"] = MetricsTermCfg(
            func=task_metrics.m_prelift_start, reduce="last")
        cfg.metrics["success_placed_prelift"] = MetricsTermCfg(
            func=task_metrics.m_success_placed_prelift,
            params=dict(cfg.metrics["success_placed_pg"].params),
            reduce="last")
        for name, prelift in (("early_fail_prelift", True),
                              ("early_fail_pg", False)):
            cfg.metrics[name] = MetricsTermCfg(
                func=task_metrics.m_early_fail,
                params={"failure_terms": FAILURE_TERMS,
                        "max_steps": EARLY_FAIL_STEPS, "prelift": prelift},
                reduce="last")
