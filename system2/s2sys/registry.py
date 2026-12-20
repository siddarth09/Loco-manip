"""Skill registry: contract checks and Anthropic tool definitions."""

from __future__ import annotations

from typing import Any

from s2sys.contract import Skill

_REQUIRED_ATTRS = ("name", "description", "params_schema",
                   "failure_categories", "start_distribution", "timeout_s",
                   "eval_report")


def check_strict_schema(schema: dict[str, Any], path: str = "params") -> None:
    """Checks a schema is usable with strict tool use.

    Every object must set additionalProperties false and require all of its
    properties; numeric/string constraints are rejected (strict mode does
    not support them).

    Raises:
        ValueError: The first violation found.
    """
    unsupported = {"minimum", "maximum", "multipleOf", "minLength",
                   "maxLength", "exclusiveMinimum", "exclusiveMaximum"}
    bad = unsupported & set(schema)
    if bad:
        raise ValueError(f"{path}: unsupported in strict mode: {sorted(bad)}")
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            raise ValueError(f"{path}: additionalProperties must be false")
        props = schema.get("properties", {})
        if set(schema.get("required", [])) != set(props):
            raise ValueError(f"{path}: every property must be required")
        for key, sub in props.items():
            check_strict_schema(sub, f"{path}.{key}")
    if schema.get("type") == "array" and "items" in schema:
        check_strict_schema(schema["items"], f"{path}[]")


class SkillRegistry:
    """Ordered set of skills, keyed by name."""

    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        """Adds a skill after checking it fills the contract.

        Raises:
            ValueError: Missing contract field, bad schema or duplicate name.
        """
        missing = [a for a in _REQUIRED_ATTRS if not getattr(skill, a, None)]
        if missing:
            raise ValueError(f"{type(skill).__name__} missing {missing}")
        if skill.name in self._skills:
            raise ValueError(f"skill {skill.name!r} already registered")
        check_strict_schema(skill.params_schema)
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill:
        """The skill called name.

        Raises:
            KeyError: Unknown skill.
        """
        return self._skills[name]

    def names(self) -> list[str]:
        """Registered skill names, in registration order."""
        return list(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def close(self) -> None:
        """Closes every skill (sim envs, renderers)."""
        for skill in self._skills.values():
            skill.close()

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Anthropic tool definitions, one per skill, in registration order.

        Deterministic so the tools prefix stays cacheable.
        """
        return [{"name": s.name, "description": s.description,
                 "input_schema": s.params_schema, "strict": True}
                for s in self._skills.values()]
