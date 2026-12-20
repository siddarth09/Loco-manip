from __future__ import annotations

import pytest

from conftest import EXAMPLE_SCENE
from s2sys.world import SceneObject, WorldState


def test_loads_example(world):
    assert set(world.fixtures) == {"fridge_0", "counter_0"}
    assert world.fixtures["fridge_0"].state == {"door_open": False}
    assert world.objects["box_0"].on == "floor"


def test_text_is_deterministic_and_lists_ids(world):
    text = world.to_text()
    assert text == WorldState.load(EXAMPLE_SCENE).to_text()
    for entity in ("fridge_0", "counter_0", "box_0", "door_open=false"):
        assert entity in text


def test_inject_marks_object_and_rejects_duplicates(world):
    world.inject_object(SceneObject("box_1", "box", [0, 0, 0.17]))
    assert world.objects["box_1"].injected
    assert "[added by runtime]" in world.to_text()
    with pytest.raises(ValueError):
        world.inject_object(SceneObject("box_1", "box", [0, 0, 0.17]))


def test_bad_scenes_rejected():
    base = {"source": "t", "frame": "world, metres", "fixtures": [],
            "objects": []}
    with pytest.raises(ValueError):
        WorldState.from_scene({k: v for k, v in base.items()
                               if k != "objects"})
    with pytest.raises(ValueError):
        WorldState.from_scene({**base, "objects": [
            {"id": "a", "category": "box", "position": [0, 0]}]})
    with pytest.raises(ValueError):
        WorldState.from_scene({**base, "fixtures": [
            {"id": "a", "category": "fridge", "position": [0, 0, 0]},
            {"id": "a", "category": "fridge", "position": [1, 0, 0]}]})


def test_copy_is_deep(world):
    other = world.copy()
    other.fixtures["fridge_0"].state["door_open"] = True
    assert world.fixtures["fridge_0"].state["door_open"] is False
