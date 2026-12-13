"""Metrics (Episode_Metrics/<name>); replaces the tracking task's metrics dict."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from fridge.tasks import metrics as MT
from fridge.tasks.cfg.common import success_params

SUCCESS_PARTS = ("success", "door", "upright", "retreat", "end")
FACTS = ("touched", "reached", "hooked", "seal_broken", "door_max_open")


def set_metrics(cfg: ManagerBasedRlEnvCfg, y: dict) -> None:
    sp = success_params(y)
    fn = float(y["fridge"]["contact_force_n"])
    m: dict[str, MetricsTermCfg] = {
        "precontact_start": MetricsTermCfg(func=MT.m_precontact_start, reduce="last"),
    }
    for part in SUCCESS_PARTS:
        name = "success" if part == "success" else f"end_{part}"
        for pg in (False, True):
            m[name + ("_pg" if pg else "")] = MetricsTermCfg(
                func=MT.m_success_part, reduce="last", params={"part": part, "pg": pg, **sp})
    for fact in FACTS:
        for pg in (False, True):
            m[fact + ("_pg" if pg else "")] = MetricsTermCfg(
                func=MT.m_episode_fact, reduce="last",
                params={"fact": fact, "pg": pg, "open_target_deg": sp["open_target_deg"]})
    for cat in MT.FAILURE_CATEGORIES:
        m[f"fail_{cat}_pg"] = MetricsTermCfg(
            func=MT.m_failure, reduce="last", params={"category": cat, **sp})
    m["door_max_deg"] = MetricsTermCfg(func=MT.m_door_max_deg, reduce="last")
    m["door_angle_deg"] = MetricsTermCfg(func=MT.m_door_angle_deg)
    m["hand_bar_contact"] = MetricsTermCfg(func=MT.m_hand_bar_contact, params={"force_n": fn})
    m["door_contact"] = MetricsTermCfg(func=MT.m_door_contact, params={"force_n": fn})
    m["free_hand_in_gap"] = MetricsTermCfg(func=MT.m_free_hand_in_gap)
    m["seal_torque"] = MetricsTermCfg(func=MT.m_seal_torque)
    cfg.metrics = m
