from __future__ import annotations

from types import SimpleNamespace

from conftest import box_record, fridge_record, make_registry
from s2sys.planner.claude_planner import (FALLBACK_BETA, ClaudePlanner,
                                          PlannerConfig, cost_usd,
                                          echo_content)
from s2sys.planner.mock import MockClient, plan_responder
from s2sys.planner.scripted import ScriptedPlanner, plan_for
from s2sys.runlog import RunLog
from s2sys.runtime import Limits, Runtime

PLAN = [("open_fridge_door", {"fridge_id": "fridge_0"}),
        ("carry_box", {"box_id": "box_0", "destination_id": "fridge_0"})]


def _run(world, registry, responder, limits=Limits()):
    client = MockClient(responder)
    log = RunLog(None)
    runtime = Runtime(registry, world, log, limits=limits)
    out = ClaudePlanner(client, registry, log).run("do it", runtime)
    return client, runtime, out, log


def test_request_shape(world):
    client, _, out, _ = _run(world, make_registry([fridge_record()],
                                                  [box_record()]),
                             plan_responder(PLAN))
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"] == {"effort": PlannerConfig.effort}
    assert req["tool_choice"] == {"type": "auto",
                                  "disable_parallel_tool_use": True}
    assert all(t["strict"] for t in req["tools"])
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    assert "budget_tokens" not in str(req)
    assert "<scene>" in req["messages"][0]["content"]
    assert out.stop == "end_turn" and out.turns == 3
    assert out.usage["input_tokens"] == 0 and out.cost_usd == 0.0


def test_failure_returns_is_error_and_mock_stops(world):
    registry = make_registry(
        [fridge_record(success=False, phase="hook")], [box_record()])
    client, runtime, out, _ = _run(world, registry, plan_responder(PLAN))
    last_user = client.requests[-1]["messages"][-1]
    result = last_user["content"][0]
    assert result["is_error"] is True and "hook" in result["content"]
    assert runtime.calls == 1 and out.stop == "end_turn"
    assert "Stopping" in out.final_text


def test_success_tool_result_not_error(world):
    client, runtime, _, _ = _run(
        world, make_registry([fridge_record()], [box_record()]),
        plan_responder(PLAN))
    results = [m["content"][0] for m in client.requests[-1]["messages"]
               if m["role"] == "user" and isinstance(m["content"], list)]
    assert [r["is_error"] for r in results] == [False, False]
    assert runtime.world.objects["box_0"].near == "fridge_0"


def test_loop_bounded_by_runtime_limit(world):
    def always_call(_messages):
        return ("tool", "open_fridge_door", {"fridge_id": "counter_0"})

    _, runtime, out, _ = _run(world, make_registry(), always_call,
                              Limits(max_calls=3))
    assert out.stop == "step_limit" and out.turns == 5
    assert runtime.results[-1].failure_category == "step_limit"


def test_refusal_stops(world):
    registry = make_registry()
    client = MockClient(plan_responder(PLAN))
    refusal = client.message(("text", "")).model_copy(
        update={"stop_reason": "refusal"})
    client.beta.messages.create = lambda **_: refusal
    runtime = Runtime(registry, world, RunLog(None))
    out = ClaudePlanner(client, registry, RunLog(None)).run("x", runtime)
    assert out.stop == "refusal" and runtime.calls == 0


def test_echo_content_drops_internal_blocks_before_fallback():
    blocks = [SimpleNamespace(type=t) for t in
              ("thinking", "text", "tool_use", "fallback", "thinking",
               "tool_use")]
    kept = [b.type for b in echo_content(blocks)]
    assert kept == ["text", "fallback", "thinking", "tool_use"]
    assert echo_content(blocks[:2]) == blocks[:2]


def test_cost():
    assert cost_usd({"input_tokens": 1_000_000,
                     "output_tokens": 1_000_000}) == 24.0


def test_scripted_planner_stops_at_first_failure(world):
    registry = make_registry([fridge_record(success=False, phase="pull")],
                             [box_record()])
    runtime = Runtime(registry, world, RunLog(None))
    out = ScriptedPlanner().run("fridge_then_box", runtime)
    assert out.stop == "skill_failed" and runtime.calls == 1
    assert plan_for("fridge_then_box", world) == PLAN
    assert plan_for("box_on_counter", world) == []
