"""Apply the already frozen five-way parking rankers to unseen branch layouts."""

import argparse
import json
from pathlib import Path

from . import orchard_cross_stage_parks as parks
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_geometry_benchmark import SCHEMA


def nominate(discovery,holdout,atlas_file,output):
    source=discovery/"design.json"
    locked=holdout/"locked.json"
    data,geometry=map(read,(source,locked))
    require_hashes(data["inputs"]|geometry["inputs"])
    if geometry["schema"]!=SCHEMA or geometry["policy_outcomes_observed"]:
        raise ValueError("Use independent layouts locked before any policy evaluation")
    old_catalogue=Path(data["catalogue"])
    original=read(old_catalogue)
    require_hashes(original["fingerprints"])
    samples=parks.atlas(original,read(atlas_file))
    if samples!=data["atlas"]:
        raise ValueError("A different arm atlas would invalidate the transfer comparison")
    output.mkdir(exist_ok=False)
    prepared=[]
    for path in map(Path,geometry["layouts"]):
        declared=read(path)
        require_hashes(declared["inputs"])
        selection=[]
        for row in declared["tree_rows"]:
            t=row["tree"]
            fruit=min(row["sites"],key=lambda s:digest(declared["seed"],t,"primary",s))
            selection.append(dict(tree=t,split="test",stratum=declared["layout"],
                 previous_wrist_collection=False,fruits=[dict(site=fruit,stations=[],admissible_height=True)]))
        if {r["tree"] for r in selection}&{s["tree"] for s in original["sites"]}:
            raise ValueError("A holdout identity overlaps the native-geometry bank")
        paths=[source,locked,path,atlas_file,old_catalogue,Path(__file__)]
        registered=output/declared["layout"]/"native_census"
        registered.mkdir(parents=True)
        signed=data["inputs"]|declared["inputs"]|fingerprints(paths)
        save(registered/"census.json",dict(inputs=signed,catalogue=declared["catalogue"],rows=selection,
             measured_arrivals={str(v["tree"]):[{"residual":v["value"]}] for v in data["residuals"] if v["tree"] is not None},
             median_body_residual=data["residuals"][0]["value"],padding_m=data["padding_m"],
             footprint=data["footprint"],radius_m=data["radius_m"],checkpoints=data["checkpoints"],terminal_head=data["terminal_head"]))
        save(registered/"nominations.json",dict(inputs=signed,rows=selection))
        prepared.append((declared,registered))
    save(output/"locked_targets.json",dict(inputs=fingerprints([source,locked,Path(__file__),
             *(p/"nominations.json" for _,p in prepared)]),layouts=[d["layout"] for d,_ in prepared],
         targets=sum(len(d["tree_rows"]) for d,_ in prepared),rule="One primary fruit per new tree from a seeded identity hash."))
    original_atlas,scope=parks.atlas,parks.NATIVE_TUNING_SCOPE
    try:
        parks.atlas=lambda _new,old:original_atlas(original,old)
        parks.NATIVE_TUNING_SCOPE="Held-out synthetic branch-topology comparison; no fitted parameters changed"
        for d,registered in prepared:
            parks.nominate(registered.parent,atlas_file,Path(d["map_protocol"]),registered.parent/"evaluation")
    finally:
        parks.atlas,parks.NATIVE_TUNING_SCOPE=original_atlas,scope
    print(json.dumps(dict(layouts=len(prepared),trees=sum(len(d["tree_rows"]) for d,_ in prepared))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("discovery","holdout","atlas","output"):
        p.add_argument("--"+k,type=lambda v:Path(v).resolve(),required=True)
    a=p.parse_args()
    nominate(a.discovery,a.holdout,a.atlas,a.output)
