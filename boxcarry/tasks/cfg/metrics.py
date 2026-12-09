"""Metrics (Episode_Metrics/<name>); replaces the tracking task's metrics dict."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from boxcarry.rewards import box_rewards as R
from boxcarry.tasks import metrics as MT
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR

# Read by the box-mass curriculum (tasks/cfg/curriculum.py).
OFF_FLOOR_METRIC = "box_off_floor"


def set_metrics(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    rw = y["rewards"]
    lifted = float(y["box"]["lifted_m"])
    sensor = {"sensor_name": BOX_CONTACT_SENSOR, "force_n": float(y["box"]["contact_force_n"])}
    mlc = int(rw["multi_link_contact"]["min_links"])
    cfg.metrics = {
        "nonhand_links_in_contact": MetricsTermCfg(func=MT.m_nonhand_links, params=sensor),
        "box_lifted": MetricsTermCfg(func=MT.m_box_lifted, params={"lifted_m": lifted}),
        "nonhand_links_x_lifted": MetricsTermCfg(
            func=MT.m_nonhand_links_x_lifted, params={**sensor, "lifted_m": lifted}),
        "multi_link_x_lifted": MetricsTermCfg(
            func=MT.m_multi_link_x_lifted, params={**sensor, "lifted_m": lifted, "min_links": mlc}),
        OFF_FLOOR_METRIC: MetricsTermCfg(func=MT.m_box_off_floor, params={"lifted_m": lifted}),
        "squeeze_gate": MetricsTermCfg(func=MT.m_squeeze_gate, params={"lifted_m": lifted}),
        "box_height_progress": MetricsTermCfg(
            func=R.box_height_progress,
            params={"max_rate": float(rw["box_height_progress"]["max_rate"])}),
        "box_pos_error": MetricsTermCfg(func=MT.m_box_pos_error),
        "success": MetricsTermCfg(func=MT.m_success, reduce="last"),
        "pregrasp_start": MetricsTermCfg(func=MT.m_pregrasp_start, reduce="last"),
        "box_off_floor_pg": MetricsTermCfg(func=MT.m_box_off_floor_pg, params={"lifted_m": lifted}),
        "success_pg": MetricsTermCfg(func=MT.m_success_pg, reduce="last"),
        "multi_link_x_lifted_pg": MetricsTermCfg(
            func=MT.m_multi_link_x_lifted_pg,
            params={**sensor, "lifted_m": lifted, "min_links": mlc}),
    }
