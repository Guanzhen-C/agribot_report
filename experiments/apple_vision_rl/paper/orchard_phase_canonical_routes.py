"""Check the original parks of every transfer tree for a possible natural mobile retry."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .joint_routes import leg
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid
from .orchard_phase_transfer import SCHEMA


def screen(root,map_protocol,prior_reserve,out):
    manifest=root/"protocol.json"
    report=root/"scored/scores.json"
    p,bank,m,earlier=map(read,(manifest,report,map_protocol,prior_reserve))
    if p["study"] != SCHEMA:
        raise ValueError("Use the full original-world transfer roster with one recorded park per tree")
    cutoff={math.ceil(r["development_residual_example_mm"]) for r in earlier["rows"]}
    reserve,=cutoff
    cat=Path(p["catalogue"])
    c=read(cat)
    rdk=Path(c["source"])/"rdk"
    mesh=Path(c["wood_cache"])
    g=Grid.read(Path(m["full_map"]))
    native=Grid.read(rdk/"map.yaml")
    parent=g.verify_parent(native)
    nav=rdk/"nav2.yaml"
    cfg=yaml.safe_load(nav.read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if cfg["motion_model_for_search"]!="DUBIN":
        raise ValueError("The native route must remain forward-only")
    inputs=p["inputs"]|bank["inputs"]|earlier["inputs"]|c["fingerprints"]|fingerprints(
        [manifest,report,map_protocol,prior_reserve,cat,mesh,nav,g.path,g.image_path,Path(__file__)])
    require_hashes(inputs)
    wood=read(mesh)
    pixels,note=g.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
    checked=replace(g,pixels=pixels)
    rows=[]
    for seed in p["jobs"]:
        if [x["jaw_offset_m"] for x in seed["contexts"]].count(0.)!=1:
            raise ValueError("Canonical assay needs an independently registered original observation")
        options={}
        for label,pad in (("original",m["padding_m"]),("conservative",m["padding_m"]+.001*reserve)):
            hull=footprint_rectangle(m["footprint"],pad)
            if checked.covers_footprint(seed["park"],hull):
                a,z=(leg(checked,hull,seed["park"],cfg["minimum_turning_radius"],d)["selected"] for d in (-1,1))
            else:
                a=z=None
            options[label]=dict(padding_m=pad,ingress=a,egress=z,clears_both=(a is not None and z is not None))
        rows.append(dict(tree=seed["tree"],site=seed["site"],park=seed["park"],routes=options))
    # Join the original phase labels only after the exhaustive, unchanged exact-park check.
    from .orchard_phase_gate import trigger

    initial={r["tree"]:r["first"] for r in bank["rows"] if r["context"]["jaw_offset_m"]==0.}
    for r in rows:
        f=initial.get(r["tree"])
        r["measured_initial"]=dict(action=f["action"],margin=f["margin"]) if f else None
        r["phase_reason"]=trigger(f["action"],f["margin"]) if f else None
    save(out,dict(inputs=inputs,rows=rows,wood_projection=note,map_parent=parent,extra_reserve_mm=reserve,
         scope="Post-diagnostic static route witness; no relocation, VLA tuning or executed navigation. "
               "A previously observed phase error is not an independent unseen mobile trial."))
    print(json.dumps([dict(tree=r["tree"],reason=r["phase_reason"],original=r["routes"]["original"]["clears_both"],
                           conservative=r["routes"]["conservative"]["clears_both"]) for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","map","prior-reserve","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    screen(a.root,a.map,a.prior_reserve,a.output)
