"""Task YAML access and shared cfg helpers."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

TASK_YAML = Path(__file__).resolve().parents[1] / "config" / "fridge.yaml"


@cache
def task_yaml() -> dict:
    return yaml.safe_load(TASK_YAML.read_text())


def success_params(y: dict) -> dict:
    return {
        "open_target_deg": float(y["fridge"]["open_target_deg"]),
        "min_pelvis_z_m": float(y["success"]["upright_min_pelvis_z_m"]),
        "max_tilt_deg": float(y["success"]["upright_max_tilt_deg"]),
    }
