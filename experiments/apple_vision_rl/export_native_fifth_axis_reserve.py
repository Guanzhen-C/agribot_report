"""Apply the existing native recovery exporter to signed fifth-axis training trials."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import export_physical_axis_recovery as source


RECEIPT = "original_fifth_axis_reserve"
PHYSICAL = "original-physical-staged-fifth-axis-recovery-v1"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("collection","manifest","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    a.axis = 5
    with patch.dict(source.RECEIPTS,{a.axis:(RECEIPT,PHYSICAL)}):
        source.export(a)
