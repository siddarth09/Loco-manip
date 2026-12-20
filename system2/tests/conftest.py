"""Shared fixtures: fake teacher runners so tests need no GPU."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SYSTEM2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SYSTEM2))

from s2sys.registry import SkillRegistry  # noqa: E402
from s2sys.sim.teacher_runner import EpisodeOutcome  # noqa: E402
from s2sys.skills.boxcarry import CarryBox  # noqa: E402
from s2sys.skills.fridge import OpenFridgeDoor  # noqa: E402
from s2sys.world import WorldState  # noqa: E402

EXAMPLE_SCENE = SYSTEM2 / "examples/kitchen_basic/scene.json"


def fridge_record(success=True, phase="", terms="motion_end", **kw):
    rec = {"success": success, "fail_phase": phase, "clip": "s55_4230",
           "term": terms.split("|")[0], "terms_fired": terms,
           "episode_s": 5.1, "door_max_deg": 75.0, "door_final_deg": 70.0,
           "touched": True, "hooked": True, "opened": True,
           "end_upright": True, "end_retreat": True, "time_to_open_s": 3.0}
    rec.update(kw)
    return rec


def box_record(success=True, phase="", terms="motion_end", **kw):
    rec = {"success": success, "fail_phase": phase, "clip": "sub7_x",
           "term": terms.split("|")[0], "terms_fired": terms,
           "episode_s": 6.7, "touched": True, "off_floor": True,
           "success_hold": success, "max_box_low_z_m": 0.4, "lifted_s": 4.0,
           "final_box_pos_err_m": 0.05, "box_mass_kg": 3.0,
           "start_box_pos": [0.35, 0.0, 0.17],
           "end_box_pos": [0.35, -1.5, 0.17]}
    rec.update(kw)
    return rec


class FakeRunner:
    """Returns queued records as EpisodeOutcomes."""

    def __init__(self, records):
        self.records = list(records)
        self.construct_s = None
        self.seeds = []

    @property
    def built(self):
        return self.construct_s is not None

    def build(self, seed=0):
        self.construct_s = 1.5
        return self.construct_s

    def close(self):
        pass

    def run_episode(self, seed, max_wall_s, video=None):
        self.seeds.append(seed)
        rec = self.records.pop(0)
        if isinstance(rec, Exception):
            raise rec
        fell = "fall_height" in rec["terms_fired"]
        return EpisodeOutcome(record=rec, steps=250, wall_s=0.1,
                              timed_out=rec.pop("_timed_out", False),
                              fell=fell)


def make_registry(fridge_records=(), box_records=()):
    registry = SkillRegistry()
    registry.register(OpenFridgeDoor(FakeRunner(fridge_records)))
    registry.register(CarryBox(FakeRunner(box_records), teacher="fake",
                               clips="eval", measured="n/a"))
    return registry


@pytest.fixture
def world():
    return WorldState.load(EXAMPLE_SCENE)
