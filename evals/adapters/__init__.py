"""Skill adapters; imported lazily (each needs its skill package on PYTHONPATH)."""

from __future__ import annotations

import importlib

SKILLS = ("boxcarry", "fridge")


def load(skill: str):
    if skill not in SKILLS:
        raise ValueError(f"unknown skill {skill!r}; one of {SKILLS}")
    return importlib.import_module(f"evals.adapters.{skill}")
