"""Magnetic door seal as a hinge torque: full closing torque below q0, linear fade to 0 at q1.

Works on floats, numpy arrays and torch tensors. Apply to the hinge dof each physics step
(CPU: data.qfrc_applied[dof]; mjlab: data.qfrc_applied via an event/action term).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TAU_MAX = 18.0          # N*m
Q0 = math.radians(1.0)  # rad, full seal below
Q1 = math.radians(4.0)  # rad, zero seal above


@dataclass(frozen=True)
class SealParams:
    tau_max: float = TAU_MAX
    q0: float = Q0
    q1: float = Q1


def seal_torque(q, tau_max=TAU_MAX, q0=Q0, q1=Q1):
    """Closing (negative) hinge torque [N*m] at hinge angle q [rad]. Args broadcast."""
    frac = (q1 - q) / (q1 - q0)
    if isinstance(frac, (float, int)):
        frac = min(max(frac, 0.0), 1.0)
    else:
        frac = frac.clip(0.0, 1.0)
    return -tau_max * frac


def breakaway_force(r_handle: float, tau_max=TAU_MAX, frictionloss: float = 0.0) -> float:
    """Static pull [N] normal to the door at moment arm r_handle needed to leave q0."""
    return (tau_max + frictionloss) / r_handle
