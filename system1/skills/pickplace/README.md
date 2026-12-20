# Two-handed pick and place (data audit only)

**Status: data audit only (M0a, 2026-12-13).** No retargeting, environment or policy exists yet.

Planned skill: move an object with both rubber hands (clamp grasp, no fingers), using ParaHome
human-object motion capture as references.

What exists:

- `pickplace/data/audit_parahome.py`: scans ParaHome's annotated "move / put / take / bring"
  segments and finds which objects are carried with both hands.
- `docs/parahome_audit.csv`: the per-segment audit output (1170 segments). It is derived from
  ParaHome (CC BY-NC-SA 4.0); no motion data is included.
- `docs/walkthrough.md`: how the audit works and its result (two-handed clips: pot 101, cutting
  board 84, laptop 28, book 21, bowl 16, kettle 14, cup 12, pan 6).

Next milestone (not started): retarget the selected clips to the G1 with the fridge skill's IK
pipeline, in the object's frame.
