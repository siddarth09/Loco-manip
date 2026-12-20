"""Path to mjlab's G1 MJCF: installed mjlab, else the clone in external/."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REL = Path("asset_zoo/robots/unitree_g1/xmls/g1.xml")
_REPO = Path(__file__).resolve().parents[2]


def g1_xml() -> Path:
    """Returns the g1.xml path.

    Raises:
        FileNotFoundError: If neither mjlab location has it.
    """
    spec = importlib.util.find_spec("mjlab")
    candidates = []
    if spec and spec.origin:
        candidates.append(Path(spec.origin).parent / _REL)
    candidates.append(_REPO / "external/mjlab/src/mjlab" / _REL)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("mjlab G1 xml not found; run `pixi run setup` "
                            "(clones mjlab into external/)")
