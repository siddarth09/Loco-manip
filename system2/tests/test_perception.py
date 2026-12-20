from __future__ import annotations

import json

from conftest import EXAMPLE_SCENE
from s2sys.perception.vlm import (VLM_OUTPUT_SCHEMA, ClaudeVLM, MockVLM,
                                  score_scene, to_scene)
from s2sys.planner.mock import MockClient, json_responder
from s2sys.registry import check_strict_schema

TRUTH = json.loads(EXAMPLE_SCENE.read_text())
VLM_OUT = {
    "fixtures": [
        {"id": "fridge_0", "category": "fridge", "position": [2.3, 0.2, 0],
         "yaw": 3.1, "door_open": False},
        {"id": "sink_0", "category": "sink", "position": [5, 5, 0],
         "yaw": 0.0, "door_open": None}],
    "objects": [{"id": "box_0", "category": "box",
                 "position": [0.9, -0.7, 0.2], "on": "floor"}],
}


def test_output_schema_is_strict():
    check_strict_schema(VLM_OUTPUT_SCHEMA)


def test_claude_vlm_request_and_parse(tmp_path):
    image = tmp_path / "view_front.png"
    image.write_bytes(b"\x89PNG fake")
    client = MockClient(json_responder(VLM_OUT))
    scene = ClaudeVLM(client).describe(
        [image], [{"name": "view_front", "pos": [0, 0, 1], "fovy": 60}])
    req = client.requests[0]
    content = req["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"
    assert req["output_config"]["format"]["schema"] == VLM_OUTPUT_SCHEMA
    assert req["thinking"] == {"type": "adaptive"}
    assert scene["fixtures"][0]["state"] == {"door_open": False}
    assert scene["fixtures"][1]["state"] == {}


def test_score_partial_scene():
    score = score_scene(to_scene(VLM_OUT, "t"), TRUTH)
    assert score["fridge_found"] is True
    assert score["fixtures"]["recall"] == 0.5
    assert score["fixtures"]["precision"] == 0.5
    assert score["fixtures"]["per_category"]["counter"]["matched"] == 0
    assert score["objects"]["recall"] == 1.0


def test_mock_vlm_scores_perfect():
    scene = MockVLM(TRUTH).describe([], [])
    score = score_scene(scene, TRUTH)
    assert score["fixtures"]["recall"] == score["objects"]["recall"] == 1.0
    assert score["fixtures"]["mean_xy_error_m"] == 0.0


def test_far_prediction_does_not_match():
    far = to_scene({**VLM_OUT, "fixtures": [
        {**VLM_OUT["fixtures"][0], "position": [9, 9, 0]}]}, "t")
    assert score_scene(far, TRUTH)["fridge_found"] is False


def test_bad_vlm_output_rejected():
    import pytest
    bad = {**VLM_OUT, "objects": [{"id": "fridge_0", "category": "box",
                                   "position": [0, 0], "on": "floor"}]}
    with pytest.raises(ValueError):
        to_scene(bad, "t")


def test_id_map():
    score = score_scene(to_scene(VLM_OUT, "t"), TRUTH)
    assert score["fixtures"]["id_map"] == {"fridge_0": "fridge_0"}


CAMERA = {"name": "view_front", "image": "view_front.png",
          "pos": [0.0, 0.0, 1.25], "lookat": [3.0, 0.0, 0.95], "fovy": 60.0,
          "width": 800, "height": 600}


def _ollama_reply(view_json):
    return {"message": {"role": "assistant", "content": view_json},
            "prompt_eval_count": 900, "eval_count": 120,
            "done_reason": "stop"}


class FakeOllama:
    """Records Ollama /api/chat payloads and returns queued replies."""

    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    def __call__(self, url, payload, timeout_s):
        self.calls.append((url, payload))
        if url.endswith("/api/generate"):
            return {"done": True}
        return _ollama_reply(self.contents.pop(0))


def _bbox_for(camera, xyz_bottom, half_w_px=40, h_px=80):
    from s2sys.perception.vlm import project_point
    u, v = project_point(camera, xyz_bottom)
    sx, sy = 1000 / camera["width"], 1000 / camera["height"]
    return [(u - half_w_px) * sx, (v - h_px) * sy, (u + half_w_px) * sx,
            v * sy]


def test_parse_json_reply_handles_fences_and_prose():
    from s2sys.perception.vlm import parse_json_reply
    text = 'Sure:\n```json\n{"fixtures": [], "objects": [{"a": 1}]}\n```'
    assert parse_json_reply(text)["objects"] == [{"a": 1}]
    assert parse_json_reply('I see {"fixtures": []} here')["fixtures"] == []
    import pytest
    with pytest.raises(ValueError):
        parse_json_reply("no json at all {broken")


def test_normalize_category():
    from s2sys.perception.vlm import normalize_category
    assert normalize_category("Refrigerator") == "fridge"
    assert normalize_category("boxes") == "box"
    assert normalize_category("Cardboard Box") == "box"
    assert normalize_category("counters") == "counter"
    assert normalize_category("coffee maker") == "coffee_machine"
    assert normalize_category("glass") == "glass"


def test_projection_round_trip():
    from s2sys.perception.vlm import project_point, ray_plane
    u, v = project_point(CAMERA, [2.0, 0.5, 0.0])
    hit = ray_plane(CAMERA, u, v, 0.0)
    assert abs(hit[0] - 2.0) < 1e-6 and abs(hit[1] - 0.5) < 1e-6
    assert ray_plane(CAMERA, 400, 0, 0.0) is None


def test_ollama_vlm_request_parse_and_locate(tmp_path):
    from s2sys.perception.vlm import OllamaVLM
    (tmp_path / "view_front.png").write_bytes(b"\x89PNG fake")
    reply = json.dumps({
        "fixtures": [{"category": "refrigerator", "door_open": False,
                      "bbox_2d": _bbox_for(CAMERA, [3.0, 0.0, 0.0])}],
        "objects": [{"category": "box", "on": "floor",
                     "bbox_2d": _bbox_for(CAMERA, [2.0, -0.5, 0.0])}]})
    fake = FakeOllama(["Here you go:\n```json\n" + reply + "\n```"])
    vlm = OllamaVLM(model="test-vl", post=fake)
    scene = vlm.describe([tmp_path / "view_front.png"], [CAMERA])
    url, payload = fake.calls[0]
    assert url.endswith("/api/chat") and payload["model"] == "test-vl"
    assert payload["stream"] is False and len(
        payload["messages"][0]["images"]) == 1
    fridge, box = scene["fixtures"][0], scene["objects"][0]
    assert fridge["id"] == "fridge_0" and fridge["state"] == {
        "door_open": False}
    assert box["id"] == "box_0" and box["on"] == "floor"
    assert abs(box["position"][0] - 2.0) < 0.02
    assert abs(box["position"][1] + 0.5) < 0.02
    assert box["detections"][0]["view"] == "view_front"
    assert len(box["detections"][0]["bbox_px"]) == 4
    score = score_scene(scene, {"fixtures": [
        {"id": "fridge_0", "category": "fridge", "position": [3.2, 0, 0]}],
        "objects": [{"id": "box_0", "category": "box",
                     "position": [2.0, -0.5, 0.17]}]})
    assert score["fridge_found"] and score["objects"]["recall"] == 1.0
    assert vlm.last_usage["views"][0]["eval_count"] == 120
    assert fake.calls[-1][1] == {"model": "test-vl", "keep_alive": 0}


def test_ollama_vlm_fuses_views_and_skips_bad_reply(tmp_path):
    from s2sys.perception.vlm import OllamaVLM
    cam2 = {**CAMERA, "name": "view_wide", "pos": [0.0, 1.0, 1.6]}
    for c in (CAMERA, cam2):
        (tmp_path / c["image"]).write_bytes(b"\x89PNG fake")
    good = [json.dumps({"fixtures": [], "objects": [
        {"category": "box", "on": "floor",
         "bbox_2d": _bbox_for(c, [2.0, -0.5, 0.0])}]}) for c in (CAMERA, cam2)]
    fake = FakeOllama([good[0], good[1], "sorry, I cannot"])
    cam3 = {**CAMERA, "name": "view_counter"}
    vlm = OllamaVLM(post=fake)
    scene = vlm.describe([tmp_path / "view_front.png"] * 3,
                         [CAMERA, cam2, cam3])
    assert len(scene["objects"]) == 1
    assert {d["view"] for d in scene["objects"][0]["detections"]} == {
        "view_front", "view_wide"}
    assert "error" in vlm.last_raw[2]


def test_ollama_vlm_all_replies_bad_raises(tmp_path):
    import pytest
    from s2sys.perception.vlm import OllamaVLM
    (tmp_path / "view_front.png").write_bytes(b"\x89PNG fake")
    vlm = OllamaVLM(post=FakeOllama(["nothing"]))
    with pytest.raises(RuntimeError):
        vlm.describe([tmp_path / "view_front.png"], [CAMERA])


def test_draw_overlays(tmp_path):
    from PIL import Image
    from s2sys.perception.overlay import draw_overlays
    Image.new("RGB", (800, 600), "white").save(tmp_path / "view_front.png")
    scene = {"fixtures": [], "objects": [{
        "id": "box_0", "category": "box", "position": [0, 0, 0],
        "detections": [{"view": "view_front", "label": "box",
                        "bbox_px": [100, 100, 200, 200]}]}]}
    out = draw_overlays(scene, [CAMERA], tmp_path, tmp_path)
    image = Image.open(tmp_path / out["view_front"])
    assert image.getpixel((100, 150)) != (255, 255, 255)


def test_ollama_reply_in_thinking_field(tmp_path):
    from s2sys.perception.vlm import OllamaVLM
    (tmp_path / "view_front.png").write_bytes(b"\x89PNG fake")
    body = json.dumps({"fixtures": [], "objects": [
        {"category": "box", "on": "floor",
         "bbox_2d": _bbox_for(CAMERA, [2.0, 0.0, 0.0])}]})

    def post(url, payload, timeout_s):
        if url.endswith("/api/generate"):
            return {}
        return {"message": {"content": "", "thinking": body}}

    scene = OllamaVLM(post=post).describe([tmp_path / "view_front.png"],
                                          [CAMERA])
    assert scene["objects"][0]["category"] == "box"
