"""Local LLM planner: tool-calling loop on Ollama's /api/chat.

One tool call is executed per turn (extra calls in the same turn are
answered with an error asking for one at a time). If the model writes a JSON
call in its text instead of a tool call, that is parsed and run. The loop
stops on a turn without a call, or at the step / wall-clock limits, which
the loop (not the model) enforces.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from s2sys.live import skills

DEFAULT_MODEL = "qwen3:4b-instruct"
DEFAULT_URL = "http://localhost:11434"
PROMPT_VERSION = "live-v1"

SYSTEM_PROMPT = """\
You are the task planner for a Unitree G1 humanoid robot in a simulated \
kitchen. You complete the user's instruction by calling the robot's skills, \
which are your tools. The robot runs one skill at a time; each call returns \
JSON with "ok", a "reason" and the world state afterwards.

Rules:
- Call find_objects first and use only the ids it returns.
- Before open_fridge_door or carry_box, call walk_to on the same id.
- Make exactly one tool call per turn and read its result before the next.
- If a call returns ok=false with error "precondition" or \
"invalid_params", fix the order or arguments instead of repeating it.
- If a skill fails and the robot has not fallen, you may walk_to the \
object again and retry once. If the robot has fallen, stop.
- carry_box puts the box down at a spot fixed by its recorded motion (next \
to the fridge in this kitchen); you cannot choose another destination. If \
the instruction needs something no tool can do, say so and stop.
- When finished, reply without a tool call: one or two sentences saying \
what was done and whether the instruction was completed. Do not claim \
success the results do not show.

Example: "open the fridge and bring the box next to it" -> find_objects, \
walk_to(fridge_0), open_fridge_door(fridge_0), walk_to(box_0), \
carry_box(box_0), then report."""


@dataclasses.dataclass(frozen=True)
class OllamaConfig:
    """Request settings for /api/chat."""

    model: str = DEFAULT_MODEL
    url: str = DEFAULT_URL
    num_ctx: int = 8192
    temperature: float = 0.0
    num_predict: int = 512
    timeout_s: float = 300.0
    keep_alive: str = "10m"
    unload_before_skill: bool = True


@dataclasses.dataclass
class PlanOutcome:
    """How the loop ended.

    Attributes:
        stop: final_answer, step_limit, wall_limit or error.
        final_text: Last assistant text.
        turns: Model requests made.
        tool_calls: (name, args, result) per executed call.
        tokens: Summed prompt/eval token counts.
        llm_s: Wall time spent in model requests.
    """

    stop: str
    final_text: str
    turns: int
    tool_calls: list[tuple[str, dict, dict]]
    tokens: dict[str, int]
    llm_s: float
    error: str = ""


def ollama_tools() -> list[dict[str, Any]]:
    """skills.TOOLS in Ollama's /api/chat function-tool format."""
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": t["parameters"]}} for t in skills.TOOLS]


def parse_calls(message: dict[str, Any]) -> list[tuple[str, Any]]:
    """(name, args) calls from an /api/chat message.

    Native tool_calls first; else a JSON object in the text with
    name/tool and arguments/args/parameters keys.
    """
    calls = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                pass
        calls.append((fn.get("name", ""), args))
    if calls:
        return calls
    text = message.get("content") or ""
    for blob in _json_objects(text):
        name = blob.get("name") or blob.get("tool")
        if isinstance(name, str) and name in skills.TOOL_NAMES:
            args = (blob.get("arguments") or blob.get("args")
                    or blob.get("parameters") or {})
            calls.append((name, args))
            break
    return calls


def _json_objects(text: str) -> list[dict]:
    """Top-level {...} objects that parse as JSON, in order."""
    out, depth, start = [], 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    return out


def strip_think(text: str) -> str:
    """Removes <think>...</think> blocks from a model reply."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


class OllamaPlanner:
    """Runs the tool loop for one instruction.

    Args:
        dispatch: (name, args) -> result dict (LiveSkills.call).
        cfg: Request settings.
        on_event: Called with (kind, payload) for live printing: "assistant"
            (text), "call" ((name, args)), "result" ((name, result)).
        chat: Injected transport for tests: (body dict) -> response dict.
        unload: Injected model unload for tests; defaults to keep_alive 0.
    """

    def __init__(self, dispatch: Callable[[str, Any], dict],
                 cfg: OllamaConfig = OllamaConfig(),
                 on_event: Callable[[str, Any], None] | None = None,
                 chat: Callable[[dict], dict] | None = None,
                 unload: Callable[[], None] | None = None):
        self.dispatch = dispatch
        self.cfg = cfg
        self.on_event = on_event or (lambda kind, payload: None)
        self.chat = chat or self._http_chat
        self.unload = unload or self._http_unload
        self.transcript: list[dict[str, Any]] = []

    def _http_chat(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.cfg.url}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
            return json.loads(r.read())

    def _http_unload(self) -> None:
        """Frees the planner model's VRAM (keep_alive 0)."""
        req = urllib.request.Request(
            f"{self.cfg.url}/api/generate", data=json.dumps(
                {"model": self.cfg.model, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except (urllib.error.URLError, OSError):
            pass

    def run(self, instruction: str, max_steps: int = 12,
            max_wall_s: float = 900.0) -> PlanOutcome:
        """Runs the tool-calling loop.

        The planner model is unloaded when the loop returns or raises, except
        on KeyboardInterrupt: the unload request can block while Ollama
        finishes the aborted generation.

        Args:
            instruction: The typed task.
            max_steps: Tool-call limit.
            max_wall_s: Wall-clock limit in seconds.

        Returns:
            The loop outcome (stop reason, final text, calls, token counts).
        """
        interrupted = False
        try:
            return self._run(instruction, max_steps, max_wall_s)
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if not interrupted:
                self.unload()

    def _run(self, instruction: str, max_steps: int,
             max_wall_s: float) -> PlanOutcome:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction}]
        self.transcript = messages
        calls: list[tuple[str, dict, dict]] = []
        tokens = {"prompt": 0, "eval": 0}
        t0 = time.time()
        llm_s = 0.0
        turns = 0
        final = ""
        while True:
            if len(calls) >= max_steps:
                return PlanOutcome("step_limit", final, turns, calls, tokens,
                                   llm_s)
            if time.time() - t0 > max_wall_s:
                return PlanOutcome("wall_limit", final, turns, calls, tokens,
                                   llm_s)
            body = {"model": self.cfg.model, "messages": messages,
                    "tools": ollama_tools(), "stream": False, "think": False,
                    "keep_alive": self.cfg.keep_alive,
                    "options": {"num_ctx": self.cfg.num_ctx,
                                "temperature": self.cfg.temperature,
                                "num_predict": self.cfg.num_predict}}
            t_req = time.time()
            try:
                resp = self.chat(body)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                return PlanOutcome("error", final, turns, calls, tokens,
                                   llm_s, error=f"ollama request failed: {e}")
            llm_s += time.time() - t_req
            turns += 1
            tokens["prompt"] += int(resp.get("prompt_eval_count") or 0)
            tokens["eval"] += int(resp.get("eval_count") or 0)
            msg = resp.get("message", {})
            text = strip_think(msg.get("content", ""))
            parsed = parse_calls(msg)
            assistant = {"role": "assistant", "content": msg.get("content", "")}
            if msg.get("tool_calls"):
                assistant["tool_calls"] = msg["tool_calls"]
            messages.append(assistant)
            if text and not (parsed and not msg.get("tool_calls")):
                self.on_event("assistant", text)
                final = text
            if not parsed:
                return PlanOutcome("final_answer", final, turns, calls, tokens,
                                   llm_s)
            name, args = parsed[0]
            self.on_event("call", (name, args))
            if self.cfg.unload_before_skill:
                self.unload()
            result = self.dispatch(name, args)
            self.on_event("result", (name, result))
            calls.append((name, args if isinstance(args, dict) else {},
                          result))
            messages.append({"role": "tool", "tool_name": name,
                             "content": skills.to_json(result)})
            for extra, _ in parsed[1:]:
                messages.append({"role": "tool", "tool_name": extra,
                                 "content": json.dumps({
                                     "ok": False, "error": "not_run",
                                     "reason": "one tool call per turn; "
                                               "this call was not run"})})
