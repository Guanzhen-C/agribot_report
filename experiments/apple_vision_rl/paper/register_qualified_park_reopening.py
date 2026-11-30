"""Register offline jaw perturbations at already qualified original training parks."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import register_driven_empty_pinch_recovery as source
from .approach_capture import fingerprints
from .joint_stations import read


def run(a):
    a.collection_only = a.include_perturbations = True
    parks = {}
    for spec,_ in a.pair:
        report = read(spec)
        original = Path(report["nominal"])
        proof = read(original)
        key = (report["site"],report["tree"])
        if key in parks or key!=(proof["site"],proof["tree"]) or len(proof["tray_witnesses"])!=5:
            raise ValueError("Use an independently qualified original parking pose for each training object")
        parks[key] = (original,proof["park"],proof["offset"])
    save = source.save

    def labelled(path,doc):
        if path.name!="protocol.json":
            return save(path,doc)
        for row in doc["tasks"]:
            if row["correction_role"]!=source.recovery.PERTURBED:
                raise ValueError("Never relocate an actual model-generated failure")
            original,park,offset = parks[(row["site"],row["tree"])]
            row |= dict(original_driven_park=row["park"],park=park,offset=offset,
                        replay_parking_origin="independently qualified original training fixture",
                        replay_parking_witness=str(original))
        doc |= dict(inputs=doc["inputs"]|fingerprints([Path(__file__)]),
                    scope="Deliberately staged physical rehearsal using recorded arm seeds and qualified original training parking. "
                          "Not a replay of the actual driving observation, and never an autonomous VLA result.")
        return save(path,doc)

    with patch.object(source,"save",labelled):
        source.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","fixed-plugin","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--pair",nargs=2,type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--per-tree",type=int,choices=(1,2),default=2)
    run(p.parse_args())
