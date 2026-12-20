# Pick-and-place walkthrough

## M0a — ParaHome audit (2026-12-13)

Goal: find which ParaHome objects are moved with **both hands**, since the rubber hands can only clamp.

Run:
```bash
cd system1/skills/pickplace
pixi run --manifest-path ../fridge/pixi.toml -e retarget python -m pickplace.data.audit_parahome --root ../fridge/data/parahome/raw
```

How it works: for every annotated "move/put/take/bring <object> ..." segment of a tracked object it transforms the
scanned mesh by the recorded object pose, finds when the object's lowest point rises 2 cm (carry window), and
checks which hand's fingers are within 3 cm of the mesh during the carry.

Result (1170 segments scanned): two-handed clips — pot 101, cutting board 84, laptop 28, book 21, bowl 16,
kettle 14, cup 12, pan 6. Same-height subsets and the chosen object order are in `CLAUDE.md` sections 2 and 4.

Next: M0b retargeting (reuse the fridge IK pipeline, object frame instead of the handle).
