from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import EXAMPLE_SCENE, box_record, fridge_record, make_registry
from s2sys.perception.vlm import MockVLM
from s2sys.task_runner import TaskConfig, run_task
from s2sys.tasks import TASKS, ensure_box
from s2sys.world import WorldState

ROBOCASA_SCENE = (Path(__file__).resolve().parents[1]
                  / "scene/out/l11_s34_seed0/scene.json")


@pytest.mark.parametrize("planner", ["scripted", "mock"])
def test_fridge_then_box_success(tmp_path, planner):
    cfg = TaskConfig(task="fridge_then_box", planner=planner,
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry([fridge_record()], [box_record()]))
    assert summary["task_success"] is True
    assert summary["failure_attribution"] == ""
    assert [c["skill"] for c in summary["calls"]] == ["open_fridge_door",
                                                      "carry_box"]
    assert "No hardware validation" in summary["notes"]["statement"]
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk["task_success"] is True
    events = [json.loads(line)["event"] for line in
              (tmp_path / "run_log.jsonl").read_text().splitlines()]
    assert events[0] == "run_start" and events[-1] == "run_end"


def test_skill_failure_attributed(tmp_path):
    cfg = TaskConfig(task="box_to_counter", planner="mock",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry(
        [], [box_record(success=False, phase="lift")]))
    assert summary["task_success"] is False
    assert summary["failure_attribution"] == "skill (carry_box: lift)"


def test_infeasible_task_no_calls(tmp_path):
    cfg = TaskConfig(task="box_on_counter", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry())
    assert summary["n_calls"] == 0 and not summary["task_success"]
    assert summary["failure_attribution"].startswith("planner (no_plan")


def test_mock_vlm_path_scores(tmp_path):
    cfg = TaskConfig(task="open_fridge", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    truth = json.loads(EXAMPLE_SCENE.read_text())
    summary = run_task(cfg, make_registry([fridge_record()]),
                       vlm=MockVLM(truth))
    assert summary["vlm_score"]["fridge_found"] is True
    assert summary["task_success"] is True


def test_task_checks(world):
    assert TASKS["open_fridge"].check(world)[0] is False
    world.fixtures["fridge_0"].state["door_open"] = True
    assert TASKS["open_fridge"].check(world)[0] is True
    assert ensure_box(world) == []


@pytest.mark.skipif(not ROBOCASA_SCENE.exists(),
                    reason="RoboCasa scene not generated")
def test_robocasa_scene_gets_box():
    world = WorldState.load(ROBOCASA_SCENE)
    notes = ensure_box(world, (1.0, 2.0))
    assert world.objects["box_0"].injected and "injected" in notes[0]
    assert TASKS["fridge_then_box"].check(world)[0] is False


def _result(skill, success, category="", effects=()):
    from s2sys.contract import SkillResult
    return SkillResult(skill=skill, params={}, success=success,
                       failure_category=category, effects=list(effects))


def test_attribution_cases():
    from s2sys.task_runner import attribute_failure
    fell = _result("carry_box", False, "carry_place",
                   ["robot.status=fallen"])
    blocked = _result("carry_box", False, "precondition")
    assert attribute_failure(False, [fell, blocked], "end_turn") == (
        "skill (carry_box: carry_place, robot fell)")
    retried = [_result("open_fridge_door", False, "hook"),
               _result("open_fridge_door", True)]
    assert attribute_failure(False, retried, "end_turn").startswith(
        "planner (end_turn")
    assert attribute_failure(False, [blocked], "end_turn") == (
        "planner (precondition)")
    assert attribute_failure(True, [blocked], "end_turn") == ""


def test_vlm_scene_graded_on_truth(tmp_path):
    truth = json.loads(EXAMPLE_SCENE.read_text())
    wrong = json.loads(json.dumps(truth))
    wrong["fixtures"][0]["position"] = [9.0, 9.0, 0.0]
    cfg = TaskConfig(task="open_fridge", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry([fridge_record()]),
                       vlm=MockVLM(wrong))
    assert summary["calls"][0]["success"] is True
    assert summary["task_success"] is False
    assert "match no ground-truth entity" in summary["grading_notes"][0]
    first = json.loads((tmp_path / "run_log.jsonl").read_text()
                       .splitlines()[0])
    assert first["event"] == "run_start"


def test_vlm_scene_note_reaches_planner(tmp_path):
    truth = json.loads(EXAMPLE_SCENE.read_text())
    cfg = TaskConfig(task="open_fridge", planner="mock",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    run_task(cfg, make_registry([fridge_record()]), vlm=MockVLM(truth))
    lines = [json.loads(line) for line in
             (tmp_path / "run_log.jsonl").read_text().splitlines()]
    start = next(e for e in lines if e["event"] == "planner_start")
    assert "vision model" in start["first_message"]


def test_perception_failure_recorded(tmp_path):
    class BrokenVLM:
        last_usage = None

        def describe(self, images, cameras):
            raise ValueError("VLM positions not [x, y, z]")

    cfg = TaskConfig(task="open_fridge", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry(), vlm=BrokenVLM())
    assert summary["failure_attribution"] == "perception"
    assert (tmp_path / "summary.json").exists()


def test_missing_category_does_not_crash(tmp_path):
    scene = json.loads(EXAMPLE_SCENE.read_text())
    scene["fixtures"] = [f for f in scene["fixtures"]
                         if f["category"] != "counter"]
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    cfg = TaskConfig(task="box_to_counter", planner="scripted",
                     scene_path=path, out_dir=tmp_path / "run")
    summary = run_task(cfg, make_registry())
    assert summary["planner_result"]["stop"] == "scene_lookup_error"
    assert summary["task_success"] is False


def test_out_dir_reuse_refused(tmp_path):
    cfg = TaskConfig(task="box_on_counter", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    run_task(cfg, make_registry())
    with pytest.raises(FileExistsError):
        run_task(cfg, make_registry())


def test_vlm_missing_box_not_injected(tmp_path):
    truth = json.loads(EXAMPLE_SCENE.read_text())
    assert any(o["category"] == "box" for o in truth["objects"])
    blind = {**truth, "objects": [o for o in truth["objects"]
                                  if o["category"] != "box"]}
    cfg = TaskConfig(task="fridge_then_box", planner="scripted",
                     scene_path=EXAMPLE_SCENE, out_dir=tmp_path)
    summary = run_task(cfg, make_registry([fridge_record()], [box_record()]),
                       vlm=MockVLM(blind))
    assert summary["vlm_score"]["objects"]["per_category"]["box"][
        "matched"] == 0
    assert summary["task_success"] is False
    world = next(json.loads(line) for line in
                 (tmp_path / "run_log.jsonl").read_text().splitlines()
                 if json.loads(line)["event"] == "world_init")["world"]
    assert not any(o["category"] == "box"
                   for o in world["objects"].values())
