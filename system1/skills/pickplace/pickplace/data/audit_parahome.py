"""Audit ParaHome pick-and-place segments for tracked rigid objects.

Per segment: object, which hands touch it while it is carried, lift/place heights,
object travel, pelvis travel, carry duration.

  python -m pickplace.data.audit_parahome --root <parahome/raw> [--out docs/parahome_audit.csv]
"""

import argparse
import csv
import glob
import json
import os
import pickle
import re

import numpy as np
import trimesh

FPS = 30
L_FINGERS, R_FINGERS = slice(23, 48), slice(48, 73)
PELVIS = 0
OBJECTS = ("bowl", "pot", "pan", "kettle", "cup", "cuttingboard", "book", "laptop")
CONTACT_M = 0.03
LIFT_M = 0.02
N_VERTS = 600


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def object_of(text):
    t = text.lower()
    if not re.match(r"^(move|put|take|bring)\b", t):
        return None
    hits = [o for o in OBJECTS if re.search(rf"\b{o}\b", t.replace("cutting board", "cuttingboard"))]
    return hits[0] if len(hits) == 1 else None


def audit(seq_dir, a, b, obj, verts):
    ot = load(f"{seq_dir}/object_transformations.pkl")
    J = load(f"{seq_dir}/joint_positions.pkl")
    b = min(b, len(J) - 1, max(ot))
    key = f"{obj}_base"
    frames = [i for i in range(a, b + 1) if i in ot and key in ot[i]]
    if len(frames) < 10:
        return None
    T = np.stack([np.asarray(ot[i][key]) for i in frames])
    vw = np.einsum("tij,vj->tvi", T[:, :3, :3], verts) + T[:, None, :3, 3]
    low_z = vw[..., 2].min(1)
    z0 = low_z[0]
    lifted = np.flatnonzero(low_z > z0 + LIFT_M)
    if len(lifted) == 0:
        return dict(lifted=False)
    i0, i1 = int(lifted[0]), int(lifted[-1])

    def touching(fingers):
        d = np.linalg.norm(J[np.array(frames)[i0:i1 + 1], fingers][:, :, None] - vw[i0:i1 + 1, None], axis=3)
        return d.min(axis=(1, 2)) < CONTACT_M

    lt, rt = touching(L_FINGERS), touching(R_FINGERS)
    both = float(np.mean(lt & rt))
    pel = J[np.array(frames), PELVIS, :2]
    c = T[:, :3, 3]
    return dict(
        lifted=True,
        carry_s=round((i1 - i0 + 1) / FPS, 2),
        both_hands_frac=round(both, 2),
        left_frac=round(float(lt.mean()), 2),
        right_frac=round(float(rt.mean()), 2),
        pick_z_m=round(float(z0), 3),
        place_z_m=round(float(low_z[min(i1 + 1, len(low_z) - 1)]), 3),
        obj_travel_m=round(float(np.linalg.norm(c[-1, :2] - c[0, :2])), 3),
        pelvis_travel_m=round(float(np.linalg.norm(pel[-1] - pel[0])), 3),
        max_lift_m=round(float(low_z.max() - z0), 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="docs/parahome_audit.csv")
    args = ap.parse_args()

    verts = {}
    for o in OBJECTS:
        v = np.asarray(trimesh.load(f"{args.root}/scan/{o}/simplified/base.obj", process=False).vertices)
        verts[o] = v[np.linspace(0, len(v) - 1, min(N_VERTS, len(v))).astype(int)]

    rows = []
    for ann in sorted(glob.glob(f"{args.root}/seq/*/text_annotation.json")):
        seq_dir = os.path.dirname(ann)
        for span, text in json.load(open(ann)).items():
            obj = object_of(text)
            if obj is None:
                continue
            a, b = map(int, span.split())
            r = audit(seq_dir, a, b, obj, verts[obj])
            if r is None:
                continue
            rows.append(dict(seq=os.path.basename(seq_dir), start=a, end=b, obj=obj, text=text, **r))

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"segments: {len(rows)} -> {args.out}")
    print(f"{'obj':13s} {'segs':>5s} {'lifted':>6s} {'2hand':>5s} {'2h<=1.5m':>8s}  carry_s  pick_z  place_z  travel")
    for o in OBJECTS:
        rs = [r for r in rows if r["obj"] == o]
        lf = [r for r in rs if r["lifted"]]
        th = [r for r in lf if r["both_hands_frac"] >= 0.5]
        near = [r for r in th if r["pelvis_travel_m"] <= 1.5]
        if not lf:
            print(f"{o:13s} {len(rs):5d} {0:6d}")
            continue
        m = lambda k, s=lf: np.median([r[k] for r in s])
        print(f"{o:13s} {len(rs):5d} {len(lf):6d} {len(th):5d} {len(near):8d}  {m('carry_s'):7.2f}  {m('pick_z_m'):6.2f}  {m('place_z_m'):7.2f}  {m('obj_travel_m'):6.2f}")


if __name__ == "__main__":
    main()
