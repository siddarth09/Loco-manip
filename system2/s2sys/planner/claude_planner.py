"""Claude planner: manual tool-use loop on the Messages API.

Tools are the registered skills (strict). One tool call per turn; the
runtime executes it and the result goes back as a tool_result (is_error on
failure). The runtime's limits bound the loop.

Prompt layout for caching: tools -> system (breakpoint) -> messages (scene +
instruction, then tool turns; automatic breakpoint on the last block).
"""

from __future__ import annotations

import dataclasses
from typing import Any

from s2sys.planner import prompts
from s2sys.registry import SkillRegistry
from s2sys.runlog import RunLog
from s2sys.runtime import Runtime

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# USD per million tokens, claude-opus-5-5 (5-minute cache writes = 1.25x).
PRICE_PER_MTOK = {"input_tokens": 4.00, "output_tokens": 20.00,
                  "cache_read_input_tokens": 0.20,
                  "cache_creation_input_tokens": 5.00}
_MODEL_INTERNAL = ("thinking", "redacted_thinking", "tool_use")


@dataclasses.dataclass(frozen=True)
class PlannerConfig:
    """Request settings.

    Attributes:
        model: Model id.
        effort: output_config.effort (the model default is medium; set it).
        max_tokens: Per-response cap.
        fallbacks: Server-side refusal fallback mode.
    """

    model: str = MODEL
    effort: str = "high"
    max_tokens: int = 16000
    fallbacks: str = "default"


@dataclasses.dataclass
class PlannerOutcome:
    """How the planner loop ended.

    Attributes:
        stop: end_turn, refusal, max_tokens, step_limit, wall_limit or
            no_tool_call.
        final_text: Text of the last assistant turn.
        turns: Model requests made.
        usage: Summed usage fields over all requests.
        cost_usd: From usage and PRICE_PER_MTOK.
        models: Model that served each turn (differs after a fallback).
        refusal: stop_details of a refusal, if any.
    """

    stop: str
    final_text: str
    turns: int
    usage: dict[str, int]
    cost_usd: float
    models: list[str]
    refusal: dict[str, Any] | None = None


def cost_usd(usage: dict[str, int]) -> float:
    """Cost in USD of one usage block at Claude Opus 5.5 prices."""
    return sum(usage.get(k, 0) * p / 1e6 for k, p in PRICE_PER_MTOK.items())


def echo_content(content: list[Any]) -> list[Any]:
    """Assistant content to send back.

    After a mid-output fallback, model-internal blocks before the last
    fallback block are dropped; the fallback block stays in place.
    """
    marks = [i for i, b in enumerate(content) if b.type == "fallback"]
    if not marks:
        return list(content)
    last = marks[-1]
    return [b for i, b in enumerate(content)
            if i >= last or b.type not in _MODEL_INTERNAL]


def _dump(block: Any) -> dict[str, Any]:
    return block.model_dump(exclude_none=True, mode="json")


class ClaudePlanner:
    """Runs one instruction to completion through a Runtime."""

    def __init__(self, client: Any, registry: SkillRegistry, log: RunLog,
                 config: PlannerConfig = PlannerConfig()):
        """Creates the planner.

        Args:
            client: anthropic.Anthropic() or planner.mock.MockClient.
            registry: Skills, exposed as tools.
            log: Run log for requests, usage and transcripts.
            config: Request settings.
        """
        self.client = client
        self.registry = registry
        self.log = log
        self.config = config

    def _request(self, messages: list[dict[str, Any]]) -> Any:
        cfg = self.config
        return self.client.beta.messages.create(
            model=cfg.model,
            max_tokens=cfg.max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": cfg.effort},
            tools=self.registry.tool_definitions(),
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            system=[{"type": "text", "text": prompts.SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            cache_control={"type": "ephemeral"},
            messages=messages,
            betas=[FALLBACK_BETA],
            fallbacks=cfg.fallbacks,
        )

    def run(self, instruction: str, runtime: Runtime,
            scene_note: str = prompts.SCENE_EXACT) -> PlannerOutcome:
        """Plans and executes instruction until end_turn or a limit.

        Args:
            instruction: Task instruction.
            runtime: Runtime holding the world and limits.
            scene_note: Where the scene came from (prompts.SCENE_*).
        """
        messages: list[dict[str, Any]] = [{
            "role": "user",
            "content": prompts.user_message(runtime.world.to_text(),
                                            instruction, scene_note)}]
        usage: dict[str, int] = {k: 0 for k in PRICE_PER_MTOK}
        models: list[str] = []
        self.log.write("planner_start", model=self.config.model,
                       effort=self.config.effort,
                       prompt_version=prompts.PROMPT_VERSION,
                       first_message=messages[0]["content"])

        def outcome(stop: str, text: str = "",
                    refusal: dict[str, Any] | None = None) -> PlannerOutcome:
            out = PlannerOutcome(stop=stop, final_text=text,
                                 turns=len(models), usage=usage,
                                 cost_usd=cost_usd(usage), models=models,
                                 refusal=refusal)
            self.log.write("planner_end", **dataclasses.asdict(out))
            return out

        # Calls past max_calls are rejected by the runtime; the extra turns
        # let the model read that and report.
        for _ in range(runtime.limits.max_calls + 2):
            if runtime.elapsed_s() >= runtime.limits.max_wall_s:
                return outcome("wall_limit")
            response = self._request(messages)
            models.append(response.model)
            for key in usage:
                usage[key] += getattr(response.usage, key, None) or 0
            content = echo_content(response.content)
            text = "\n".join(b.text for b in content if b.type == "text")
            self.log.write("planner_turn", turn=len(models),
                           stop_reason=response.stop_reason,
                           model=response.model,
                           usage=response.usage.model_dump(mode="json"),
                           content=[_dump(b) for b in response.content])
            if response.stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                return outcome("refusal", text,
                               details.model_dump(mode="json")
                               if details else {})
            messages.append({"role": "assistant", "content": content})
            if response.stop_reason == "end_turn":
                return outcome("end_turn", text)
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "max_tokens":
                return outcome("max_tokens", text)
            calls = [b for b in content if b.type == "tool_use"]
            if not calls:
                return outcome("no_tool_call", text)
            results = []
            for call in calls:
                result = runtime.call(call.name, dict(call.input))
                results.append({"type": "tool_result",
                                "tool_use_id": call.id,
                                "content": result.planner_text(),
                                "is_error": not result.success})
            messages.append({"role": "user", "content": results})
        return outcome("step_limit")
