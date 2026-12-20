"""Live kitchen: planner parsing/loop, tool dispatch, layout and nav (no sim)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from s2sys.live import layout, nav, ollama_planner, perception, skills
from s2sys.live.layout import Pose2


# Layout.


def test_pose_compose_inverse():
    a = Pose2(1.0, -2.0, 0.7)
    b = Pose2(0.3, 0.4, -1.2)
    ab = a.compose(b)
    back = ab.compose(b.inverse())
    assert back.x == pytest.approx(a.x) and back.y == pytest.approx(a.y)
    assert back.yaw == pytest.approx(a.yaw)
    p = np.array([0.5, -0.1])
    assert np.allclose(a.apply(b.apply(p)), ab.apply(p))


def test_fridge_placement_faces_robocasa_front():
    rc = {"position": [4.736, -4.018, 0.875], "yaw": -math.pi / 2,
          "size": [0.78, 0.80, 1.75]}
    geom = {"body": {"min": [-0.6, -0.54, 0.0], "max": [0.07, 0.02, 1.1]},
            "lower_door": {"min": [-0.1, -0.51, 0.0], "max": [0.06, 0.02, 0.8]}}
    f = layout.fridge_placement(rc, geom)
    assert math.cos(f.yaw) == pytest.approx(-1.0, abs=1e-6)  # faces -x
    face = f.apply(np.array([0.06, -0.26]))
    assert face[0] == pytest.approx(4.736 - 0.40)
    assert face[1] == pytest.approx(-4.018)


def test_box_placement_lands_clip_end():
    end_clip = np.array([1.68, -0.26, 0.17])
    b = layout.box_placement(end_clip, end_xy=(3.0, -3.0), carry_yaw=0.5)
    assert np.allclose(b.apply(end_clip)[:2], [3.0, -3.0])


# Nav.


def test_astar_routes_around_obstacle():
    grid = nav.Grid([nav.Rect(2.0, -2.5, 0.0, 0.3, 1.5)], inflate=0.3,
                    lo=(0, -5), hi=(4, 0), cell=0.05)
    path = grid.astar([0.8, -2.5], [3.2, -2.5])
    assert path is not None and len(path) >= 3
    for a, b in zip(path, path[1:]):
        assert grid.line_free(a, b)


def test_astar_unreachable():
    grid = nav.Grid([nav.Rect(2.0, -2.5, 0.0, 0.2, 5.0)], inflate=0.3,
                    lo=(0, -5), hi=(4, 0), cell=0.05)
    assert grid.astar([0.8, -2.5], [3.2, -2.5]) is None


def test_follow_twist_turns_in_place_when_behind():
    g = nav.WalkGains()
    tw = nav.follow_twist(Pose2(0, 0, 0), [-1.0, 0.1], g)
    assert tw[0] == 0.0 and abs(tw[2]) >= g.w_min
    tw = nav.follow_twist(Pose2(0, 0, 0), [1.0, 0.0], g)
    assert tw[0] >= g.v_min and tw[2] == pytest.approx(0.0)


def test_approach_twist_reports_remaining_distance():
    g = nav.WalkGains()
    tw, along = nav.approach_twist(Pose2(0, 0, 0), Pose2(0.5, 0.0, 0.0), g)
    assert along == pytest.approx(0.5) and tw[0] == pytest.approx(g.v_approach)


# Planner parsing.


def test_parse_native_tool_calls():
    msg = {"content": "", "tool_calls": [
        {"function": {"name": "walk_to", "arguments": {"target_id": "box_0"}}},
        {"function": {"name": "carry_box", "arguments": '{"box_id": "box_0"}'}}]}
    calls = ollama_planner.parse_calls(msg)
    assert calls == [("walk_to", {"target_id": "box_0"}),
                     ("carry_box", {"box_id": "box_0"})]


def test_parse_json_in_text():
    msg = {"content": 'I will open it. {"name": "open_fridge_door", '
                      '"arguments": {"fridge_id": "fridge_0"}}'}
    assert ollama_planner.parse_calls(msg) == [
        ("open_fridge_door", {"fridge_id": "fridge_0"})]


def test_parse_ignores_unknown_json_and_prose():
    assert ollama_planner.parse_calls({"content": '{"a": 1} done.'}) == []
    assert ollama_planner.parse_calls({"content": "All done."}) == []


def test_strip_think():
    assert ollama_planner.strip_think("<think>x\ny</think> ok") == "ok"


# Tool dispatch.


class FakeKitchen:
    """LiveKitchen stand-in: skills succeed and move state symbolically."""

    def __init__(self, fridge_ok=True):
        self.pose = Pose2(1.0, -3.0, 0.0)
        self.fridge_pose = Pose2(4.4, -4.28, math.pi)
        self.door = 0.0
        self.box = (Pose2(2.0, -2.8, 0.0), 0.17)
        self.fridge_ok = fridge_ok
        self.ran: list[str] = []

    def robot_pose(self):
        return self.pose

    def door_deg(self):
        return self.door

    def box_pose(self):
        return self.box

    def fallen(self):
        return False

    def fridge_start(self):
        return Pose2(3.65, -3.97, 0.1)

    def box_start(self):
        return Pose2(1.77, -2.89, 0.0)

    def _out(self, ok, reason, category=""):
        return skills.SkillOutcome(ok, category, reason, 1.0, 0.1, {})

    def walk_to(self, goal):
        self.ran.append("walk")
        self.pose = goal
        return self._out(True, "reached")

    def open_fridge(self):
        self.ran.append("fridge")
        if self.fridge_ok:
            self.door = 100.0
            return self._out(True, "door opened")
        return self._out(False, "never touched the handle", "approach")

    def carry_box(self):
        self.ran.append("box")
        self.box = (Pose2(3.4, -3.1, 0.0), 0.17)
        return self._out(True, "box carried")


def test_validate_schema():
    assert skills.validate("walk_to", {"target_id": "box_0"}) is None
    assert "unknown tool" in skills.validate("fly", {})
    assert "missing" in skills.validate("walk_to", {})
    assert "unexpected" in skills.validate("find_objects", {"x": "1"})
    assert "strings" in skills.validate("walk_to", {"target_id": 3})


def test_dispatch_requires_find_and_walk_first():
    k = FakeKitchen()
    sk = skills.LiveSkills(k)
    r = sk.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert not r["ok"] and r["error"] == "precondition"
    assert "find_objects" in r["reason"]
    assert sk.call("find_objects", {})["ok"]
    r = sk.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert not r["ok"] and "walk_to" in r["reason"]
    assert k.ran == []
    r = sk.call("open_fridge_door", {"fridge_id": "box_0"})
    assert not r["ok"] and "not a fridge" in r["reason"]


def test_dispatch_full_plan_and_door_already_open():
    k = FakeKitchen()
    sk = skills.LiveSkills(k)
    for name, args in [("find_objects", {}),
                       ("walk_to", {"target_id": "fridge_0"}),
                       ("open_fridge_door", {"fridge_id": "fridge_0"}),
                       ("walk_to", {"target_id": "box_0"}),
                       ("carry_box", {"box_id": "box_0"})]:
        assert sk.call(name, args)["ok"], name
    assert k.ran == ["walk", "fridge", "walk", "box"]
    sk.call("walk_to", {"target_id": "fridge_0"})
    r = sk.call("open_fridge_door", {"fridge_id": "fridge_0"})
    assert not r["ok"] and "already open" in r["reason"]


def test_find_objects_falls_back_to_ground_truth_on_vlm_error():
    def broken():
        raise RuntimeError("ollama down")

    sk = skills.LiveSkills(FakeKitchen(), perceive=broken)
    r = sk.call("find_objects", {})
    assert r["ok"] and "vision model failed" in r["source"]
    assert {o["id"] for o in r["objects"]} == {"fridge_0", "box_0"}


def test_perception_match_labels_misses():
    truth = {"objects": [
        {"id": "fridge_0", "category": "fridge", "position": [4.4, -4.3, 0]},
        {"id": "box_0", "category": "box", "position": [2.0, -2.8, 0.17]}]}
    vlm = {"fixtures": [{"category": "fridge", "position": [4.2, -4.0, 0]}],
           "objects": [{"category": "box", "position": [-1.0, 3.0, 0]}]}
    out = {o["id"]: o for o in perception.match(vlm, truth)}
    assert out["fridge_0"]["position_source"] == "vlm"
    assert out["fridge_0"]["vlm_error_m"] == pytest.approx(0.36, abs=0.01)
    assert out["box_0"]["position_source"].startswith("ground truth")


# Planner loop with a scripted transport.


def _reply(calls=None, text=""):
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": a}}
                             for n, a in calls]
    return {"message": msg, "prompt_eval_count": 10, "eval_count": 5}


def test_planner_loop_runs_one_call_per_turn():
    replies = iter([
        _reply([("find_objects", {}), ("walk_to", {"target_id": "fridge_0"})]),
        _reply([("walk_to", {"target_id": "fridge_0"})]),
        _reply([("open_fridge_door", {"fridge_id": "fridge_0"})]),
        _reply(text="The fridge is open."),
    ])
    bodies = []

    def chat(body):
        bodies.append(json.loads(json.dumps(body)))
        return next(replies)

    k = FakeKitchen()
    sk = skills.LiveSkills(k)
    planner = ollama_planner.OllamaPlanner(sk.call, chat=chat,
                                           unload=lambda: None)
    out = planner.run("open the fridge")
    assert out.stop == "final_answer" and out.final_text == "The fridge is open."
    assert [c[0] for c in out.tool_calls] == ["find_objects", "walk_to",
                                              "open_fridge_door"]
    tool_msgs = [m for m in bodies[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[1]["content"])["error"] == "not_run"
    assert out.tokens == {"prompt": 40, "eval": 20}
    assert bodies[0]["tools"][0]["function"]["name"] == "find_objects"


def test_planner_step_limit():
    def chat(body):
        return _reply([("find_objects", {})])

    planner = ollama_planner.OllamaPlanner(
        skills.LiveSkills(FakeKitchen()).call, chat=chat, unload=lambda: None)
    out = planner.run("loop forever", max_steps=3)
    assert out.stop == "step_limit" and len(out.tool_calls) == 3


def test_planner_transport_error():
    import urllib.error

    def chat(body):
        raise urllib.error.URLError("refused")

    out = ollama_planner.OllamaPlanner(
        skills.LiveSkills(FakeKitchen()).call, chat=chat,
        unload=lambda: None).run("x")
    assert out.stop == "error" and "refused" in out.error


def _planner_with_log(replies, unload_before_skill=True):
    log = []
    it = iter(replies)

    def dispatch(name, args):
        log.append(f"skill:{name}")
        return {"ok": True}

    def chat(body):
        log.append("chat")
        return next(it)

    cfg = ollama_planner.OllamaConfig(unload_before_skill=unload_before_skill)
    planner = ollama_planner.OllamaPlanner(
        dispatch, cfg, chat=chat, unload=lambda: log.append("unload"))
    return planner, log


def test_planner_unloads_before_each_skill_and_at_end():
    planner, log = _planner_with_log([
        _reply([("find_objects", {})]),
        _reply([("walk_to", {"target_id": "fridge_0"})]),
        _reply(text="done"),
    ])
    planner.run("x")
    assert log == ["chat", "unload", "skill:find_objects", "chat", "unload",
                   "skill:walk_to", "chat", "unload"]


def test_planner_unloads_on_error_and_when_disabled():
    planner, log = _planner_with_log(
        [_reply([("find_objects", {})]), _reply(text="done")],
        unload_before_skill=False)
    planner.run("x")
    assert log == ["chat", "skill:find_objects", "chat", "unload"]

    import urllib.error

    def chat(body):
        raise urllib.error.URLError("refused")

    unloads = []
    ollama_planner.OllamaPlanner(
        lambda n, a: {}, chat=chat, unload=lambda: unloads.append(1)).run("x")
    assert unloads == [1]


def test_downscale_textures(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from PIL import Image

    from s2sys.live import scene

    img = np.zeros((64, 32, 3), np.uint8)
    img[:32] = 255
    Image.fromarray(img).save(tmp_path / "t.png")
    xml = f"""<mujoco><asset>
      <texture type="2d" name="big" file="{tmp_path / 't.png'}"/>
      <material name="m" texture="big"/></asset>
      <worldbody><geom size="1" material="m"/></worldbody></mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    assert scene.downscale_textures(spec, 16) == 1
    m = spec.compile()
    assert (m.tex_width[0], m.tex_height[0]) == (8, 16)
    ref = mujoco.MjSpec.from_string(xml).compile()
    full = ref.tex_data[:64 * 32 * 3].reshape(64, 32, 3)[::4, ::4]
    small = m.tex_data[:16 * 8 * 3].reshape(16, 8, 3)
    assert np.abs(full.astype(int) - small).mean() < 10
    assert scene.downscale_textures(spec, 16) == 0
