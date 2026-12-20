"""Skill adapters, imported lazily (each needs its skill on PYTHONPATH)."""

from __future__ import annotations

import importlib
from types import ModuleType

SKILLS = ("boxcarry", "fridge", "fridge_student", "multi_student_fridge",
          "multi_student_boxcarry")


def load(skill: str) -> ModuleType:
    """Imports the adapter module for skill.

    Raises:
        ValueError: unknown skill.
    """
    if skill not in SKILLS:
        raise ValueError(f"unknown skill {skill!r}; one of {SKILLS}")
    return importlib.import_module(f"evals.adapters.{skill}")
