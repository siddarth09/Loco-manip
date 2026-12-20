from __future__ import annotations

import json

from conftest import box_record, fridge_record, make_registry
from s2sys import contract
from s2sys.runlog import RunLog
from s2sys.runtime import Limits, Runtime


def _runtime(world, tmp_path, registry, **kw):
    return Runtime(registry, world, RunLog(tmp_path / "log.jsonl"), **kw)


def test_success_applies_effects_and_logs(world, tmp_path):
    rt = _runtime(world, tmp_path, make_registry([fridge_record()]),
                  base_seed=10)
    result = rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert result.success and result.failure_category == ""
    assert world.fixtures["fridge_0"].state["door_open"] is True
    assert "fridge_0.door_open=true" in result.effects
    assert result.construct_s == 1.5 and result.metrics["seed"] == 10
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    entry = json.loads(lines[0])
    assert entry["event"] == "skill_call" and entry["seed"] == 10
    assert "symbolically" in entry["sim_note"]


def test_invalid_params_do_not_run(world, tmp_path):
    registry = make_registry([fridge_record()])
    rt = _runtime(world, tmp_path, registry)
    result = rt.call("open_fridge_door",
                     {"fridge_id": "fridge_0", "speed": 2})
    assert result.failure_category == contract.INVALID_PARAMS
    assert registry.get("open_fridge_door").runner.seeds == []


def test_preconditions_block(world, tmp_path):
    world.fixtures["fridge_0"].state["door_open"] = True
    registry = make_registry([fridge_record()], [box_record()])
    rt = _runtime(world, tmp_path, registry)
    r1 = rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    r2 = rt.call("open_fridge_door", {"fridge_id": "counter_0"})
    r3 = rt.call("carry_box", {"box_id": "box_9", "destination_id": "x"})
    assert [r.failure_category for r in (r1, r2, r3)] == [
        contract.PRECONDITION] * 3
    assert "already open" in r1.reason
    assert "not a fridge" in r2.reason
    assert "box_9" in r3.reason and "'x' is not a fixture" in r3.reason
    assert registry.get("open_fridge_door").runner.seeds == []


def test_failure_maps_phase_and_fall_blocks_later_calls(world, tmp_path):
    fell = fridge_record(success=False, phase="after_open",
                         terms="fall_height|anchor_pos")
    rt = _runtime(world, tmp_path, make_registry([fell], [box_record()]))
    r1 = rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert not r1.success and r1.failure_category == "after_open"
    assert "fell" in r1.reason and "robot.status=fallen" in r1.effects
    assert world.fixtures["fridge_0"].state["door_open"] is False
    r2 = rt.call("carry_box", {"box_id": "box_0",
                               "destination_id": "counter_0"})
    assert r2.failure_category == contract.PRECONDITION
    assert "fallen" in r2.reason


def test_timeout_category(world, tmp_path):
    rec = fridge_record(success=False, phase="pull", _timed_out=True)
    rt = _runtime(world, tmp_path, make_registry([rec]))
    result = rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert result.failure_category == contract.TIMEOUT


def test_unknown_skill_and_step_limit(world, tmp_path):
    rt = _runtime(world, tmp_path, make_registry([fridge_record()]),
                  limits=Limits(max_calls=2))
    assert rt.call("fly", {}).failure_category == "unknown_skill"
    assert rt.call("open_fridge_door", {"fridge_id": "fridge_0"}).success
    assert rt.exhausted() == "step_limit"
    assert rt.call("open_fridge_door",
                   {"fridge_id": "fridge_0"}).failure_category == "step_limit"


def test_skill_exception_becomes_runtime_error(world, tmp_path):
    rt = _runtime(world, tmp_path,
                  make_registry([RuntimeError("cuda gone")]))
    result = rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert result.failure_category == contract.RUNTIME_ERROR
    assert "cuda gone" in result.reason
    events = [json.loads(line)["event"] for line in
              (tmp_path / "log.jsonl").read_text().splitlines()]
    assert events == ["skill_exception", "skill_call"]


def test_box_success_is_symbolic(world, tmp_path):
    rt = _runtime(world, tmp_path, make_registry([], [box_record()]))
    result = rt.call("carry_box", {"box_id": "box_0",
                                   "destination_id": "counter_0"})
    box = world.objects["box_0"]
    assert result.success
    assert (box.near, box.on, box.position) == ("counter_0", "floor", None)
    assert "box moved 1.50 m in sim" in result.reason
    assert "box_0.near=counter_0 (symbolic)" in result.effects
    assert "symbolic placement" in result.planner_text()


def test_seeds_increase_per_call(world, tmp_path):
    registry = make_registry([fridge_record(success=False, phase="hook"),
                              fridge_record()])
    rt = _runtime(world, tmp_path, registry, base_seed=5)
    rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    rt.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert registry.get("open_fridge_door").runner.seeds == [5, 6]
