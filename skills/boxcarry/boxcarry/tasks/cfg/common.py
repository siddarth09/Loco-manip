"""Task YAML access and names shared by the cfg builders."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

TASK_YAML = Path(__file__).resolve().parents[1] / "config" / "boxcarry.yaml"
BOX_CONTACT_SENSOR = "box_contact"


@cache
def task_yaml() -> dict:
    """Returns the parsed boxcarry.yaml, cached per process."""
    return yaml.safe_load(TASK_YAML.read_text())
