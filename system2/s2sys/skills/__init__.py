"""The registered skills and the System 1 teachers behind them."""

from __future__ import annotations

from pathlib import Path

from s2sys.registry import SkillRegistry
from s2sys.sim.teacher_runner import TeacherRunner, TeacherSpec
from s2sys.skills.boxcarry import CarryBox
from s2sys.skills.fridge import OpenFridgeDoor

SYSTEM1 = Path(__file__).resolve().parents[3] / "system1"

FRIDGE_TEACHER = TeacherSpec(
    skill="fridge",
    ckpt=SYSTEM1 / "skills/fridge/logs/rsl_rl/fridge_g1_teacher"
    / "2026-12-14_13-55-44_M2-train-003/model_47997.pt",
    task="Fridge-G1-Teacher-Eval")
BOXCARRY_LOGS = SYSTEM1 / "skills/boxcarry/logs/rsl_rl/boxcarry_g1_teacher"
# Box-carry teachers: checkpoint and measured results (system1/evals).
# Runs 5 onward keep holding the box at the clip end (no put-down).
BOXCARRY_CKPTS = {
    "run6": (BOXCARRY_LOGS / "2026-12-17_06-40-41_M3-train-006/model_65500.pt",
             {"eval": "81/500 = 16.2%", "train": "500/500, but the box is "
              "never put down (0/500 on the floor at the clip end)"}),
    "run4": (BOXCARRY_LOGS / "2026-12-08_14-43-02_M3-train-004/model_43499.pt",
             {"eval": "0/500", "train": "311/500, box put down in all 311"}),
    "run7b": (BOXCARRY_LOGS / "2026-12-19_18-44-18_M3-train-007b/model_55000.pt",
              {"eval": "18/500 = 3.6% placed (41/500 carried)",
               "train": "433/500 = 86.6% placed (498/500 carried)"}),
}
BOXCARRY_TASKS = {"eval": "Boxcarry-G1-Teacher-Eval",
                  "train": "Boxcarry-G1-Teacher"}


def boxcarry_spec(teacher: str, clips: str) -> TeacherSpec:
    """Box-carry teacher on held-out ("eval") or training ("train") clips."""
    return TeacherSpec(skill="boxcarry", ckpt=BOXCARRY_CKPTS[teacher][0],
                       task=BOXCARRY_TASKS[clips],
                       tracked_entities=("robot", "box"))


def teacher_registry(render: bool = False, device: str = "cuda:0",
                     box_teacher: str = "run6",
                     box_clips: str = "eval") -> SkillRegistry:
    """Registry with both skills, each backed by its own teacher env.

    Args:
        render: Record an mp4 per call.
        device: Torch device.
        box_teacher: Key of BOXCARRY_CKPTS.
        box_clips: "eval" (held-out clips) or "train" (training clips).
    """
    registry = SkillRegistry()
    registry.register(OpenFridgeDoor(
        TeacherRunner(FRIDGE_TEACHER, device=device, render=render)))
    ckpt, results = BOXCARRY_CKPTS[box_teacher]
    registry.register(CarryBox(
        TeacherRunner(boxcarry_spec(box_teacher, box_clips), device=device,
                      render=render),
        teacher=f"{ckpt.parent.name.split('_')[-1]} {ckpt.stem}",
        clips=box_clips, measured=results[box_clips]))
    return registry
