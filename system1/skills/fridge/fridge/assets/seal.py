"""Magnetic door seal as a hinge torque.

Full closing torque below q0, linear fade to 0 at q1. Works on floats, numpy
arrays and torch tensors. Apply to the hinge dof every physics step (CPU:
data.qfrc_applied[dof]; mjlab: fridge.tasks.seal_action).
"""

from __future__ import annotations

import math

TAU_MAX = 18.0          # N*m
Q0 = math.radians(1.0)  # rad, full seal below
Q1 = math.radians(4.0)  # rad, zero seal above


def seal_torque(q, tau_max=TAU_MAX, q0: float = Q0, q1: float = Q1):
    """Closing (negative) hinge torque [N*m] at hinge angle q [rad].

    Args:
        q: Hinge angle; float, numpy array or torch tensor.
        tau_max: Torque magnitude below q0; scalar or broadcastable to q.
        q0: Angle below which the full torque applies.
        q1: Angle above which the torque is 0.
    """
    frac = (q1 - q) / (q1 - q0)
    if isinstance(frac, (float, int)):
        frac = min(max(frac, 0.0), 1.0)
    else:
        frac = frac.clip(0.0, 1.0)
    return -tau_max * frac


def breakaway_force(r_handle: float, tau_max: float = TAU_MAX,
                    frictionloss: float = 0.0) -> float:
    """Static pull [N] normal to the door at moment arm r_handle to leave q0."""
    return (tau_max + frictionloss) / r_handle
