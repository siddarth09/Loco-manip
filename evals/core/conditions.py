"""Eval condition strings: parts joined by '+'.

  nominal | noise:<sigma_pos_m> | delay:<ms> | freeze | zero | <physics>:<lo>,<hi>
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

ROT_DEG_PER_CM = 1.0


@dataclass
class Condition:
    text: str
    noise_pos_m: float = 0.0
    delay_ms: float = 0.0
    ablation: str | None = None                     # freeze | zero
    physics: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def noise_rot_rad(self) -> float:
        return math.radians(self.noise_pos_m * 100.0 * ROT_DEG_PER_CM)

    @property
    def corrupts(self) -> bool:
        return self.noise_pos_m > 0 or self.delay_ms > 0 or self.ablation is not None

    def delay_steps(self, step_dt: float) -> int:
        k = self.delay_ms / 1000.0 / step_dt
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"delay {self.delay_ms} ms is not a multiple of step_dt {step_dt * 1000} ms")
        return int(round(k))

    @property
    def tag(self) -> str:
        return self.text.replace(":", "").replace(",", "-").replace("+", "_")


def parse(text: str, physics_keys: tuple[str, ...]) -> Condition:
    c = Condition(text=text)
    for part in text.split("+"):
        k, _, v = part.partition(":")
        if k == "nominal" and not v:
            continue
        if k == "noise":
            c.noise_pos_m = float(v)
        elif k == "delay":
            c.delay_ms = float(v)
        elif k in ("freeze", "zero") and not v:
            if c.ablation:
                raise ValueError("one ablation per condition")
            c.ablation = k
        elif k in physics_keys:
            lo, hi = (float(x) for x in v.split(","))
            if lo > hi:
                raise ValueError(f"{k}: lo > hi")
            c.physics[k] = (lo, hi)
        else:
            raise ValueError(f"unknown condition part {part!r} (physics keys: {physics_keys})")
    if c.ablation and (c.noise_pos_m > 0 or c.delay_ms > 0):
        raise ValueError("freeze/zero cannot be combined with noise/delay")
    if c.noise_pos_m < 0 or c.delay_ms < 0:
        raise ValueError("negative noise/delay")
    return c
