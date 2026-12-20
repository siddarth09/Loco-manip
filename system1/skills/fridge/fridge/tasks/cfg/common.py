"""Task YAML access and cfg helpers shared by the cfg builders."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

TASK_YAML = Path(__file__).resolve().parents[1] / "config" / "fridge.yaml"


@cache
def task_yaml() -> dict:
    """Returns fridge/tasks/config/fridge.yaml, parsed once."""
    return yaml.safe_load(TASK_YAML.read_text())


def success_params(task_cfg: dict) -> dict:
    """Keyword args of success_components() from the task YAML."""
    return {
        "open_target_deg": float(task_cfg["fridge"]["open_target_deg"]),
        "min_pelvis_z_m": float(task_cfg["success"]["upright_min_pelvis_z_m"]),
        "max_tilt_deg": float(task_cfg["success"]["upright_max_tilt_deg"]),
    }
