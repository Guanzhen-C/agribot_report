"""Match causal history slots to the measured native arm decision interval."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import build_causal_native_wrist_history as original
from .paper.approach_capture import fingerprints


LAGS_NS = (1_000_000_000,2_100_000_000,4_200_000_000,8_400_000_000)
TOLERANCE_NS = 320_000_000


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_subparsers(dest="mode",required=True)
    path = lambda s:Path(s).resolve()
    build = mode.add_parser("build")
    for key in ("full","direct","manifest","output"):
        build.add_argument("--"+key,type=path,required=key!="direct")
    audit = mode.add_parser("audit")
    audit.add_argument("--alignment",type=path,action="append",required=True)
    audit.add_argument("--output",type=path,required=True)
    a = p.parse_args()
    save = original.save

    def signed(path,doc):
        doc |= dict(tolerance_ns=TOLERANCE_NS,inputs=doc["inputs"]|fingerprints([Path(__file__)]))
        return save(path,doc)

    with (patch.object(original,"LAGS_NS",LAGS_NS),patch.object(original,"TOLERANCE_NS",TOLERANCE_NS),
          patch.object(original,"save",signed)):
        (original.build if a.mode=="build" else original.compare)(a)
