"""ParaHome loaders, Xsens joint names, fridge frame per sequence, usable segment windows.

Joint order source: snuvclab/ParaHome visualize/utils.py (body_order, ljt_order, rjt_order).
joint_positions.pkl: (T, 73, 3) = 23 body + 25 left hand + 25 right hand, world, m, z up, 30 fps.
"""

from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import trimesh

from fridge.data.fridge_frame import world_from_F

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "parahome" / "raw"
AUDIT_CSV = ROOT / "docs" / "parahome_audit.csv"
FPS = 30

XSENS_BODY = (
    "pHipOrigin", "jL5S1", "jL4L3", "jL1T12", "jT9T8", "jT1C7", "jC1Head",
    "jRightT4Shoulder", "jRightShoulder", "jRightElbow", "jRightWrist",
    "jLeftT4Shoulder", "jLeftShoulder", "jLeftElbow", "jLeftWrist",
    "jRightHip", "jRightKnee", "jRightAnkle", "jRightBallFoot",
    "jLeftHip", "jLeftKnee", "jLeftAnkle", "jLeftBallFoot",
)
_HAND = (
    "Wrist", "FirstCMC", "SecondCMC", "ThirdCMC", "FourthCMC", "FifthCMC",
    "FifthMCP", "FifthPIP", "FifthDIP", "FifthTip",
    "FourthMCP", "FourthPIP", "FourthDIP", "FourthTip",
    "ThirdMCP", "ThirdPIP", "ThirdDIP", "ThirdTip",
    "SecondMCP", "SecondPIP", "SecondDIP", "SecondTip",
    "FirstMCP", "IP", "FirstTip",
)
XSENS_LHAND = tuple(("p" if n.endswith("Tip") else "j") + "Left" + n for n in _HAND)
XSENS_RHAND = tuple(("p" if n.endswith("Tip") else "j") + "Right" + n for n in _HAND)
JOINT_NAMES = XSENS_BODY + XSENS_LHAND + XSENS_RHAND
assert len(JOINT_NAMES) == 73
J = {n: i for i, n in enumerate(JOINT_NAMES)}

FINGERS = {"left": slice(23, 48), "right": slice(48, 73)}
PALM = {
    s: [J[f"j{S}Wrist"], J[f"j{S}SecondMCP"], J[f"j{S}ThirdMCP"], J[f"j{S}FourthMCP"]]
    for s, S in (("left", "Left"), ("right", "Right"))
}

DOOR_PART = "part2"
WINDOW_PRE_S = 1.5
WINDOW_POST_S = 1.0
PRE_CLOSED_S = 3.0
DOOR_START_DEG = 2.0
DROP_OPEN_DEG = 5.0
MAIN_OPEN_DEG = 10.0


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@cache
def fridge_assets() -> dict:
    info = load_pkl(RAW / "joint_info.pkl")["refrigerator"]
    mesh = {
        p: np.asarray(trimesh.load(RAW / "scan" / "refrigerator" / "simplified" / f"{p}.obj",
                                   process=False).vertices)
        for p in ("base", "part1", "part2")
    }
    return dict(info=info, mesh=mesh)


@cache
def participants() -> dict[str, str]:
    """seq -> participant id."""
    meta = json.loads((RAW / "metadata.json").read_text())
    return {s: p for p, seqs in meta.items() for s in seqs}


@dataclass
class Sequence:
    name: str
    joints_w: np.ndarray      # (T, 73, 3)
    head_tip_w: np.ndarray    # (T, 3)
    door_q: np.ndarray        # (T,) part2 angle, rad
    T_door_w: np.ndarray      # (T, 4, 4) part2 pose
    T_wF: np.ndarray          # (4, 4)
    base_drift_m: float       # max fridge base translation change over the sequence

    @property
    def T_Fw(self) -> np.ndarray:
        return np.linalg.inv(self.T_wF)

    def to_F(self, p: np.ndarray) -> np.ndarray:
        T = self.T_Fw
        return p @ T[:3, :3].T + T[:3, 3]


@cache
def load_sequence(name: str) -> Sequence:
    d = RAW / "seq" / name
    jp = np.asarray(load_pkl(d / "joint_positions.pkl"), float)
    ht = np.asarray(load_pkl(d / "head_tips.pkl"), float)
    js = load_pkl(d / "joint_states.pkl")
    ot = load_pkl(d / "object_transformations.pkl")
    n = len(jp)
    assert len(ot) == n and len(js[f"refrigerator_{DOOR_PART}"]) == n, name
    q = np.array([js[f"refrigerator_{DOOR_PART}"][i] for i in range(n)], float)
    Tb = np.stack([np.asarray(ot[i]["refrigerator_base"], float) for i in range(n)])
    Td = np.stack([np.asarray(ot[i][f"refrigerator_{DOOR_PART}"], float) for i in range(n)])
    a = fridge_assets()
    k = int(np.argmin(np.abs(q)))
    T_wF = world_from_F(Tb[k], a["info"][DOOR_PART]["axis"], a["info"][DOOR_PART]["pivot"],
                        a["mesh"][DOOR_PART], a["mesh"]["base"])
    drift = float(np.abs(Tb[:, :3, 3] - Tb[k, :3, 3]).max())
    return Sequence(name, jp, ht, q, Td, T_wF, drift)


@dataclass
class Segment:
    seq: str
    start: int
    end: int
    hand: str
    door_start: int           # true door start (backward search)
    door_start_audit: int
    q_closed: float           # rad, closed value from frames before the segment
    w0: int
    w1: int                   # inclusive
    clipped_pre: bool
    clipped_post: bool

    @property
    def key(self) -> str:
        return f"{self.seq}_{self.start}"


def true_door_start(q: np.ndarray, start: int, end: int) -> tuple[int, float]:
    """Onset of the main opening: last frame <= closed + DOOR_START_DEG before the first crossing of
    closed + MAIN_OPEN_DEG (after the closed minimum), plus one.

    Closed value = min door angle over [start - PRE_CLOSED_S, start] (frames before the segment).
    """
    a0 = max(start - round(PRE_CLOSED_S * FPS), 0)
    q_closed = float(q[a0 : start + 1].min())
    i_min = a0 + int(np.argmin(q[a0 : start + 1]))
    up = np.flatnonzero(q[i_min : end + 1] > q_closed + np.deg2rad(MAIN_OPEN_DEG))
    t10 = i_min + int(up[0]) if len(up) else end
    below = np.flatnonzero(q[i_min : t10 + 1] <= q_closed + np.deg2rad(DOOR_START_DEG))
    ds = i_min + int(below[-1]) + 1 if len(below) else i_min
    return min(ds, t10), q_closed


def usable_segments(csv_path: Path = AUDIT_CSV, with_dropped: bool = False):
    """Audit filter + true door start. Drops clips whose door is > DROP_OPEN_DEG at the true onset."""
    out, dropped = [], []
    for r in csv.DictReader(open(csv_path)):
        if not (float(r["range_deg"]) >= 60 and float(r["hand_dist_m"]) <= 0.05
                and float(r["pelvis_travel_m"]) <= 0.3):
            continue
        assert r["part"] == DOOR_PART, r
        seq = load_sequence(r["seq"])
        n = len(seq.door_q)
        st, e, da = int(r["start"]), int(r["end"]), int(r["door_start_frame"])
        ds, qc = true_door_start(seq.door_q, st, e)
        key = f"{r['seq']}_{st}"
        if np.rad2deg(seq.door_q[ds] - qc) > DROP_OPEN_DEG:
            dropped.append(dict(clip=key, door_deg_at_onset_rel_closed=round(float(np.rad2deg(seq.door_q[ds] - qc)), 1),
                                closed_deg=round(float(np.rad2deg(qc)), 1)))
            continue
        a = ds - round(WINDOW_PRE_S * FPS)
        b = e + round(WINDOW_POST_S * FPS)
        out.append(Segment(r["seq"], st, e, r["hand"], ds, da, qc,
                           max(a, 0), min(b, n - 1), a < 0, b > n - 1))
    return (out, dropped) if with_dropped else out
