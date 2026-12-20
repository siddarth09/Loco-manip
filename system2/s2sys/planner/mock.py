"""MockClient: stands in for anthropic.Anthropic() without API calls.

`client.beta.messages.create(**kwargs)` records the request and returns a
real SDK BetaMessage built by a responder from the conversation so far. Usage
is all zeros: mock runs report no tokens or cost.
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Callable

from anthropic.types.beta import BetaMessage

# A step: ("tool", name, input) or ("text", final_text).
Step = tuple
Responder = Callable[[list[dict[str, Any]]], Step]


class _Messages:
    def __init__(self, client: MockClient):
        self._client = client

    def create(self, **kwargs: Any) -> BetaMessage:
        # Snapshot: the caller keeps appending to the same list.
        """Returns the responder's next message (same signature as messages.create)."""
        self._client.requests.append(
            {**kwargs, "messages": list(kwargs["messages"])})
        step = self._client.responder(kwargs["messages"])
        return self._client.message(step)


class _Beta:
    def __init__(self, client: MockClient):
        self.messages = _Messages(client)


class MockClient:
    """Fake Anthropic client driven by a responder function.

    Attributes:
        requests: Every create() kwargs, for assertions.
    """

    def __init__(self, responder: Responder, model: str = "mock"):
        self.responder = responder
        self.model = model
        self.requests: list[dict[str, Any]] = []
        self.beta = _Beta(self)
        self._ids = itertools.count(1)

    def message(self, step: Step) -> BetaMessage:
        """BetaMessage for one responder step."""
        n = next(self._ids)
        if step[0] == "tool":
            _, name, tool_input = step
            content = [{"type": "tool_use", "id": f"toolu_mock_{n}",
                        "name": name, "input": tool_input}]
            stop = "tool_use"
        else:
            content = [{"type": "text", "text": step[1]}]
            stop = "end_turn"
        return BetaMessage.model_validate({
            "id": f"msg_mock_{n}", "type": "message", "role": "assistant",
            "model": self.model, "content": content, "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}})


def _tool_results(messages: list[dict[str, Any]]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "user" and not isinstance(m["content"], str):
            out += [c for c in m["content"] if c.get("type") == "tool_result"]
    return out


def plan_responder(plan: list[tuple[str, dict[str, Any]]],
                   retries: int = 0) -> Responder:
    """Issues plan calls in order; re-issues a failed call up to `retries`
    times in total, then ends at the next error or the end of the plan.

    With retries=0 this is planner.scripted.ScriptedPlanner's policy, so mock
    and scripted runs of a task are comparable.
    """
    def respond(messages: list[dict[str, Any]]) -> Step:
        """Next scripted step for the conversation so far."""
        results = _tool_results(messages)
        errors = sum(1 for r in results if r.get("is_error"))
        done = len(results) - errors
        last = results[-1] if results else None
        if last is not None and last.get("is_error") and errors > retries:
            return ("text", "Stopping: the last skill call failed.\n"
                    + last["content"])
        if done < len(plan):
            name, params = plan[done]
            return ("tool", name, params)
        if not plan:
            return ("text", "No plan for this instruction (mock).")
        return ("text", "All planned calls succeeded (mock).")
    return respond


def json_responder(payload: dict[str, Any]) -> Responder:
    """Answers every request with payload as JSON text (VLM mock)."""
    return lambda _messages: ("text", json.dumps(payload))
