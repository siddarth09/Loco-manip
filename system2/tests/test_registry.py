from __future__ import annotations

import pytest

from conftest import FakeRunner, make_registry
from s2sys.registry import SkillRegistry, check_strict_schema
from s2sys.skills.fridge import OpenFridgeDoor


def test_tool_definitions_are_strict_and_ordered():
    tools = make_registry().tool_definitions()
    assert [t["name"] for t in tools] == ["open_fridge_door", "carry_box"]
    for tool in tools:
        assert tool["strict"] is True
        assert tool["input_schema"]["additionalProperties"] is False
        assert set(tool["input_schema"]["required"]) == set(
            tool["input_schema"]["properties"])
        assert "eval" not in tool and tool["description"]


def test_duplicate_rejected():
    registry = SkillRegistry()
    registry.register(OpenFridgeDoor(FakeRunner([])))
    with pytest.raises(ValueError):
        registry.register(OpenFridgeDoor(FakeRunner([])))


@pytest.mark.parametrize("schema", [
    {"type": "object", "properties": {"a": {"type": "string"}},
     "required": ["a"]},
    {"type": "object", "properties": {"a": {"type": "string"}},
     "required": [], "additionalProperties": False},
    {"type": "object", "properties": {"a": {"type": "number",
                                            "minimum": 0}},
     "required": ["a"], "additionalProperties": False},
])
def test_non_strict_schemas_rejected(schema):
    with pytest.raises(ValueError):
        check_strict_schema(schema)


def test_missing_contract_field_rejected():
    class NoReport(OpenFridgeDoor):
        eval_report = ""

    with pytest.raises(ValueError, match="eval_report"):
        SkillRegistry().register(NoReport(FakeRunner([])))
