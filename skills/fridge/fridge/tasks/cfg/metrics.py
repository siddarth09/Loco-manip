"""Metric terms (Episode_Metrics/<name>); replaces the tracking metrics."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from fridge.tasks import metrics as mt
from fridge.tasks.cfg.common import success_params

SUCCESS_PARTS = ("success", "door", "upright", "retreat", "end")
FACTS = ("touched", "reached", "hooked", "seal_broken", "door_max_open")


def set_metrics(cfg: ManagerBasedRlEnvCfg, task_cfg: dict) -> None:
    """Replaces cfg.metrics with the fridge metrics (dict order = log order)."""
    success_kw = success_params(task_cfg)
    force_n = float(task_cfg["fridge"]["contact_force_n"])
    metrics: dict[str, MetricsTermCfg] = {
        "precontact_start": MetricsTermCfg(
            func=mt.m_precontact_start, reduce="last"),
    }
    for part in SUCCESS_PARTS:
        name = "success" if part == "success" else f"end_{part}"
        for pg in (False, True):
            metrics[name + ("_pg" if pg else "")] = MetricsTermCfg(
                func=mt.m_success_part, reduce="last",
                params={"part": part, "pg": pg, **success_kw})
    for fact in FACTS:
        for pg in (False, True):
            metrics[fact + ("_pg" if pg else "")] = MetricsTermCfg(
                func=mt.m_episode_fact, reduce="last",
                params={"fact": fact, "pg": pg,
                        "open_target_deg": success_kw["open_target_deg"]})
    for category in mt.FAILURE_CATEGORIES:
        metrics[f"fail_{category}_pg"] = MetricsTermCfg(
            func=mt.m_failure, reduce="last",
            params={"category": category, **success_kw})
    metrics["door_max_deg"] = MetricsTermCfg(
        func=mt.m_door_max_deg, reduce="last")
    metrics["door_angle_deg"] = MetricsTermCfg(func=mt.m_door_angle_deg)
    metrics["hand_bar_contact"] = MetricsTermCfg(
        func=mt.m_hand_bar_contact, params={"force_n": force_n})
    metrics["door_contact"] = MetricsTermCfg(
        func=mt.m_door_contact, params={"force_n": force_n})
    metrics["free_hand_in_gap"] = MetricsTermCfg(func=mt.m_free_hand_in_gap)
    metrics["seal_torque"] = MetricsTermCfg(func=mt.m_seal_torque)
    cfg.metrics = metrics
