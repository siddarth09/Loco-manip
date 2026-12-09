"""Per-joint arm gain scale from PLUTO's arm chirp recordings.

Reads (never writes) pluto/sysid/data/arm_chirp_{0,1}{.pt,_meta.npz}.
Writes boxcarry/assets/arm_gain_scale.json.

    python -m boxcarry.scripts.derive_arm_gain [--pair-shift {0,1}]

--pair-shift selects which pairing is INSTALLED (default 0); both are always stored.
shift 0: tau[k],q[k] vs des[k] (PLUTO's convention, apply_gain_correction.py).
shift 1: tau[k],q[k] vs des[k-1]; excite_arms.py:288-321 records state k before
publishing command k, so state k was produced under command k-1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import importlib.util

import numpy as np
import torch

DATA = Path(importlib.util.find_spec("pluto").submodule_search_locations[0]) / "sysid" / "data"
OUT = Path(__file__).resolve().parents[1] / "assets" / "arm_gain_scale.json"
RUNS = ("arm_chirp_0", "arm_chirp_1")

# Credibility gate copied from pluto/sysid/scripts/apply_gain_correction.py:21.
MIN_R, MIN_SLOPE, MAX_SLOPE = 0.90, 0.5, 1.2


def regress(stem: str, shift: int) -> dict[str, np.ndarray]:
    d = torch.load(DATA / f"{stem}.pt", weights_only=False)
    meta = np.load(DATA / f"{stem}_meta.npz", allow_pickle=True)
    q, dq, des, des_v = (
        np.asarray(d[k], dtype=np.float64)
        for k in ("dof_pos", "dof_vel", "des_dof_pos", "des_dof_vel")
    )
    kp, kd = np.asarray(d["kp"], np.float64), np.asarray(d["kd"], np.float64)
    tau = np.asarray(meta["tau_est"], np.float64)
    assert np.allclose(kp, meta["kp"]) and np.allclose(kd, meta["kd"])
    assert np.all(des_v == 0.0)  # Kd term is then -kd*dq, as in apply_gain_correction.py
    if shift:
        des, q, dq, tau = des[:-shift], q[shift:], dq[shift:], tau[shift:]
    pd = kp[None] * (des - q) - kd[None] * dq
    n = pd.shape[1]
    origin = np.array([pd[:, i] @ tau[:, i] / (pd[:, i] @ pd[:, i]) for i in range(n)])
    affine = np.array([np.polyfit(pd[:, i], tau[:, i], 1)[0] for i in range(n)])
    corr = np.array([np.corrcoef(pd[:, i], tau[:, i])[0, 1] for i in range(n)])
    names = [f"{s}_joint" for s in meta["joint_names"]]
    return dict(names=names, origin=origin, affine=affine, corr=corr, kp=kp, kd=kd)


def summarise(shift: int) -> dict:
    runs = [regress(s, shift) for s in RUNS]
    names = runs[0]["names"]
    assert all(r["names"] == names for r in runs[1:])
    for r in runs[1:]:
        assert np.array_equal(r["kp"], runs[0]["kp"]) and np.array_equal(r["kd"], runs[0]["kd"])
    origin = np.mean([r["origin"] for r in runs], axis=0)
    affine = np.mean([r["affine"] for r in runs], axis=0)
    corr = np.mean([r["corr"] for r in runs], axis=0)
    credible = (corr >= MIN_R) & (origin >= MIN_SLOPE) & (origin <= MAX_SLOPE)
    return dict(runs=runs, names=names, origin=origin, affine=affine, corr=corr,
                credible=credible, installed=np.where(credible, origin, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-shift", type=int, choices=(0, 1), default=0)
    args = ap.parse_args()
    S = {sh: summarise(sh) for sh in (0, 1)}
    sel = S[args.pair_shift]
    names, runs = sel["names"], sel["runs"]
    assert S[0]["names"] == S[1]["names"]

    r4 = lambda x: round(float(x), 4)  # noqa: E731
    joints = {}
    for i, n in enumerate(names):
        j = dict(installed=r4(sel["installed"][i]), credible=bool(sel["credible"][i]))
        for sh, d in S.items():
            j[f"shift{sh}"] = dict(
                slope_origin_mean=r4(d["origin"][i]),
                slope_affine_mean=r4(d["affine"][i]),
                corr_mean=r4(d["corr"][i]),
                **{f"slope_origin_{s}": r4(r["origin"][i]) for s, r in zip(RUNS, d["runs"])},
                gated_value=r4(d["installed"][i]),
            )
        j.update(hw_kp=float(runs[0]["kp"][i]), hw_kd=float(runs[0]["kd"][i]))
        joints[n] = j
    out = dict(
        source=[str(DATA / f"{s}{ext}") for s in RUNS for ext in (".pt", "_meta.npz")],
        installed_pair_shift=args.pair_shift,
        method=(
            "tau_est regressed on kp*(q_des-q)-kd*dq per joint, least squares through "
            "the origin, mean of the two runs. Gate: corr>=0.90 and 0.5<=slope<=1.2, "
            "else 1.0 (pluto/sysid/scripts/apply_gain_correction.py:21). shiftN pairs "
            "state k with command k-N; installed uses installed_pair_shift."
        ),
        joints=joints,
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")

    print(f"installed pair shift: {args.pair_shift}")
    print(f"{'joint':<28}{'run0':>7}{'run1':>7}{'mean':>7}{'affine':>7}{'r':>7}{'inst':>7}"
          f"{'s1mean':>8}{'s1 r':>7}{'s1-s0':>7}")
    for i, n in enumerate(names):
        d0 = sel
        print(
            f"{n:<28}{runs[0]['origin'][i]:>7.3f}{runs[1]['origin'][i]:>7.3f}"
            f"{d0['origin'][i]:>7.3f}{d0['affine'][i]:>7.3f}{d0['corr'][i]:>7.3f}"
            f"{d0['installed'][i]:>7.3f}{S[1]['origin'][i]:>8.3f}{S[1]['corr'][i]:>7.3f}"
            f"{S[1]['origin'][i] - S[0]['origin'][i]:>+7.3f}"
            + ("" if d0["credible"][i] else "  gated -> 1.0")
        )
    c = sel["credible"]
    run_spread = np.abs(runs[0]["origin"] - runs[1]["origin"])[c]
    est_spread = np.abs(sel["origin"] - sel["affine"])[c]
    c01 = S[0]["credible"] & S[1]["credible"]
    shift_spread = np.abs(S[1]["origin"] - S[0]["origin"])[c01]
    corr_up = int((S[1]["corr"] > S[0]["corr"]).sum())
    print(f"\ncredible joints: {int(c.sum())}/{len(c)}")
    print(f"installed range over credible: {sel['installed'][c].min():.3f} .. {sel['installed'][c].max():.3f}")
    print(f"max |run0-run1| over credible: {run_spread.max():.4f}  median {np.median(run_spread):.4f}")
    print(f"max |origin-affine| over credible: {est_spread.max():.4f}")
    print(f"max |shift1-shift0| over joints credible in both: {shift_spread.max():.4f}")
    print(f"joints with higher corr at shift 1: {corr_up}/{len(names)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
