"""Reference-only box_lost windows: box left at its start pose, frames from reference lift (+0.10 m) to box_lost.

    python -m boxcarry.scripts.checks.box_lost_reference_windows
"""
import numpy as np, yaml
from pathlib import Path
R = Path("/home/sid/projects25/src/boxcarry"); sp = yaml.safe_load((R/"boxcarry/data/split.yaml").read_text()); d = R/sp["motions_dir"]
hz = 0.170
for thr in (0.5, 0.75):
    never_all = never_win = nwin = 0; win = []
    for n in sp["train"]:
        z = np.load(d/f"{n}.npz"); bp = z["object_pos_w"]; cl = z["box_clearance"]
        hit = np.nonzero(cl <= 0.02)[0]; fc = int(hit[0]) if len(hit) else len(cl); fc = min(fc, len(cl)-50)
        v = np.nonzero(bp[:max(fc, 0), 2] < hz+0.02)[0]
        t0 = int(v[0]) if len(v) else 0
        p0 = bp[t0]; dist = np.linalg.norm(bp-p0, axis=1); fires = (dist > thr).any()
        never_all += (not fires)
        if len(v):
            nwin += 1; never_win += (not fires)
            lift = np.nonzero(bp[:, 2] > hz+0.10)[0]
            if fires and len(lift): win.append(int(np.nonzero(dist > thr)[0][0]) - int(lift[0]))
    print(f"box_lost {thr} m, box left at start pose: never fires in {never_all}/112 train dirs (start = frame 0 if no window); "
          f"{never_win}/{nwin} sampled dirs; lift->fire frames min/median/max {min(win)}/{np.median(win)}/{max(win)} (n={len(win)})")
