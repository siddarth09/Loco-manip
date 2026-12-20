"""Statements every System 2 result carries (the project honesty rules)."""

STATEMENT = (
    "All results are in simulation. Skills and the planner use privileged "
    "simulation state (object poses, articulation states) not available on "
    "hardware without perception. Student policies were distilled in "
    "simulation only. No hardware validation performed.")

EPISODE_NOTE = (
    "Each skill call runs in its own simulation episode of that skill's "
    "eval env (System 1 teacher, not the distilled student), starting from "
    "a mocap-clip-specific pose; skills are not goal-conditioned and there "
    "is no walk_to skill. World state is carried between calls "
    "symbolically (e.g. fridge_0.door_open=true, box_0 near a destination). "
    "Privileged sim state, no real robot.")

ROBOT_MODEL_NOTE = (
    "The G1 actuator model is hardware-identified for the legs only; arms "
    "use identified gain scales; waist and hands are nominal.")


def notes() -> dict[str, str]:
    """The notes as a dict for logs and summaries."""
    return {"statement": STATEMENT, "episodes": EPISODE_NOTE,
            "robot_model": ROBOT_MODEL_NOTE}
