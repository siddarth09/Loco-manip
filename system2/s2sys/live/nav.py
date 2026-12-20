"""Floor occupancy grid, A* paths and the walk velocity controller (pure numpy)."""

from __future__ import annotations

import dataclasses
import heapq
import math

import numpy as np

from s2sys.live.layout import Pose2, wrap

ROOM_LO = (0.0, -5.2)
ROOM_HI = (5.2, 0.0)
CELL_M = 0.05
ROBOT_RADIUS_M = 0.32


@dataclasses.dataclass(frozen=True)
class Rect:
    """Oriented floor rectangle: centre, yaw, half extents."""

    cx: float
    cy: float
    yaw: float
    hx: float
    hy: float

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Mask of points (..., 2) inside the rectangle grown by margin (m)."""
        d = np.asarray(xy, float) - (self.cx, self.cy)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx = c * d[..., 0] + s * d[..., 1]
        ly = -s * d[..., 0] + c * d[..., 1]
        return (np.abs(lx) <= self.hx + margin) & (np.abs(ly) <= self.hy + margin)


class Grid:
    """Boolean occupancy over the room, obstacles inflated by the robot."""

    def __init__(self, rects: list[Rect], inflate: float = ROBOT_RADIUS_M,
                 lo=ROOM_LO, hi=ROOM_HI, cell: float = CELL_M):
        self.lo = np.asarray(lo, float)
        self.cell = cell
        nx = int(round((hi[0] - lo[0]) / cell))
        ny = int(round((hi[1] - lo[1]) / cell))
        xs = self.lo[0] + (np.arange(nx) + 0.5) * cell
        ys = self.lo[1] + (np.arange(ny) + 0.5) * cell
        self.centres = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
        occ = np.zeros((nx, ny), bool)
        for r in rects:
            occ |= r.contains(self.centres, inflate)
        wall = int(math.ceil(inflate / cell))
        occ[:wall, :] = occ[-wall:, :] = True
        occ[:, :wall] = occ[:, -wall:] = True
        self.occ = occ

    def index(self, xy) -> tuple[int, int]:
        """Grid cell of a point, clipped to the grid."""
        i = np.floor((np.asarray(xy, float) - self.lo) / self.cell).astype(int)
        return (int(np.clip(i[0], 0, self.occ.shape[0] - 1)),
                int(np.clip(i[1], 0, self.occ.shape[1] - 1)))

    def xy(self, ij) -> np.ndarray:
        """Centre of cell ij, metres."""
        return self.centres[ij[0], ij[1]].copy()

    def free(self, xy) -> bool:
        """True if the cell containing xy is unoccupied."""
        return not self.occ[self.index(xy)]

    def nearest_free(self, xy) -> tuple[int, int]:
        """The free cell nearest to xy (its own cell if free)."""
        start = self.index(xy)
        if not self.occ[start]:
            return start
        free = np.argwhere(~self.occ)
        d = np.linalg.norm(self.centres[free[:, 0], free[:, 1]] - xy, axis=-1)
        return tuple(int(v) for v in free[np.argmin(d)])

    def line_free(self, a, b) -> bool:
        """True if the straight segment a-b crosses no occupied cell."""
        n = max(2, int(np.linalg.norm(np.subtract(b, a)) / (self.cell / 2)))
        for t in np.linspace(0.0, 1.0, n):
            if self.occ[self.index((1 - t) * np.asarray(a) + t * np.asarray(b))]:
                return False
        return True

    def astar(self, start_xy, goal_xy) -> list[np.ndarray] | None:
        """Shortest 8-connected path, string-pulled to line-of-sight waypoints.

        Start and goal snap to the nearest free cells. Returns None if the goal
        is unreachable.
        """
        s, g = self.nearest_free(start_xy), self.nearest_free(goal_xy)
        nx, ny = self.occ.shape
        moves = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1)
                 for dy in (-1, 0, 1) if dx or dy]
        best = {s: 0.0}
        parent: dict = {s: None}
        heap = [(0.0, s)]
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == g:
                break
            for dx, dy, w in moves:
                nb = (cur[0] + dx, cur[1] + dy)
                if not (0 <= nb[0] < nx and 0 <= nb[1] < ny) or self.occ[nb]:
                    continue
                cost = best[cur] + w
                if cost < best.get(nb, math.inf):
                    best[nb] = cost
                    parent[nb] = cur
                    h = math.hypot(nb[0] - g[0], nb[1] - g[1])
                    heapq.heappush(heap, (cost + h, nb))
        if g not in parent:
            return None
        cells = [g]
        while parent[cells[-1]] is not None:
            cells.append(parent[cells[-1]])
        pts = [self.xy(c) for c in reversed(cells)]
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.line_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out


@dataclasses.dataclass
class WalkGains:
    """Velocity-command controller limits (m/s, rad/s) and tolerances.

    The walking policies ignore |v| below about 0.15 m/s and track yaw rate at
    roughly half the command (docs/live.md), so moves use a minimum command.
    """

    v_max: float = 0.6
    v_min: float = 0.25
    v_approach: float = 0.3
    w_max: float = 0.8
    w_min: float = 0.5
    k_pos: float = 1.2
    k_yaw: float = 1.5
    turn_in_place_rad: float = 0.6
    waypoint_tol_m: float = 0.15
    stop_lead_m: float = 0.04
    yaw_tol_rad: float = math.radians(5.0)


def follow_twist(pose: Pose2, target_xy, gains: WalkGains) -> np.ndarray:
    """Body twist toward a waypoint: turn in place if it is behind."""
    d = np.asarray(target_xy, float) - (pose.x, pose.y)
    dist = float(np.linalg.norm(d))
    err = wrap(math.atan2(d[1], d[0]) - pose.yaw)
    if abs(err) > gains.turn_in_place_rad:
        return turn_twist(err, gains)
    w = float(np.clip(gains.k_yaw * err, -gains.w_max, gains.w_max))
    v = float(np.clip(gains.k_pos * dist, gains.v_min, gains.v_max))
    return np.array([v, 0.0, w])


def turn_twist(yaw_err: float, gains: WalkGains) -> np.ndarray:
    """In-place turn at no less than w_min."""
    w = float(np.clip(gains.k_yaw * abs(yaw_err), gains.w_min, gains.w_max))
    return np.array([0.0, 0.0, math.copysign(w, yaw_err)])


def approach_twist(pose: Pose2, goal: Pose2, gains: WalkGains
                   ) -> tuple[np.ndarray, float]:
    """Forward walk onto the goal point along the goal heading.

    Returns:
        (twist, remaining distance along the goal heading).
    """
    c, s = math.cos(goal.yaw), math.sin(goal.yaw)
    dx, dy = goal.x - pose.x, goal.y - pose.y
    along = c * dx + s * dy
    cross = -s * dx + c * dy
    aim = wrap(goal.yaw + math.atan2(cross, max(abs(along), 0.15)) - pose.yaw)
    w = float(np.clip(gains.k_yaw * aim, -gains.w_max, gains.w_max))
    v = math.copysign(gains.v_approach, along)
    return np.array([v, 0.0, w]), along
