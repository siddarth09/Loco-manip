"""Eval condition strings: parts joined by '+'.

  nominal | noise:<sigma_pos_m> | delay:<ms> | freeze | zero
  | <physics>:<lo>,<hi>
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

ROT_DEG_PER_CM = 1.0


@dataclass
class Condition:
    """Parsed eval condition."""

    text: str
    noise_pos_m: float = 0.0
    delay_ms: float = 0.0
    ablation: str | None = None  # freeze | zero
    physics: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def noise_rot_rad(self) -> float:
        """Rotation noise std (rad): 1 deg per cm of position noise."""
        return math.radians(self.noise_pos_m * 100.0 * ROT_DEG_PER_CM)

    @property
    def corrupts(self) -> bool:
        """True if the condition corrupts the object observation."""
        return (self.noise_pos_m > 0 or self.delay_ms > 0
                or self.ablation is not None)

    def delay_steps(self, step_dt: float) -> int:
        """Delay in policy steps.

        Raises:
            ValueError: the delay is not a whole number of steps.
        """
        k = self.delay_ms / 1000.0 / step_dt
        if abs(k - round(k)) > 1e-6:
            raise ValueError(
                f"delay {self.delay_ms} ms is not a multiple of step_dt "
                f"{step_dt * 1000} ms")
        return int(round(k))

    @property
    def tag(self) -> str:
        """Short condition name used in result directory names."""
        return (self.text.replace(":", "").replace(",", "-")
                .replace("+", "_"))


def parse(text: str, physics_keys: tuple[str, ...]) -> Condition:
    """Parses a condition string.

    Args:
        text: condition string, e.g. "noise:0.02+friction:0.3,0.5".
        physics_keys: physics parts the skill adapter supports.

    Raises:
        ValueError: unknown part or invalid combination.
    """
    cond = Condition(text=text)
    for part in text.split("+"):
        key, _, value = part.partition(":")
        if key == "nominal" and not value:
            continue
        if key == "noise":
            cond.noise_pos_m = float(value)
        elif key == "delay":
            cond.delay_ms = float(value)
        elif key in ("freeze", "zero") and not value:
            if cond.ablation:
                raise ValueError("one ablation per condition")
            cond.ablation = key
        elif key in physics_keys:
            lo, hi = (float(x) for x in value.split(","))
            if lo > hi:
                raise ValueError(f"{key}: lo > hi")
            cond.physics[key] = (lo, hi)
        else:
            raise ValueError(f"unknown condition part {part!r} "
                             f"(physics keys: {physics_keys})")
    if cond.ablation and (cond.noise_pos_m > 0 or cond.delay_ms > 0):
        raise ValueError("freeze/zero cannot be combined with noise/delay")
    if cond.noise_pos_m < 0 or cond.delay_ms < 0:
        raise ValueError("negative noise/delay")
    return cond
