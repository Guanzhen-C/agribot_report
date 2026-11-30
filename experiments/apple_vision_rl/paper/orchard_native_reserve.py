"""Register additional unfitted native trees using exact, map-cropped route preflight."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment


def reserve(root,map_file,fit_file,out):
    registry,plan,screen=(root/n for n in ("registration.json","protocol.json","mechanics.json"))
    cfg,bases,arm,map_cfg,model=[read(p) for p in (registry,plan,screen,map_file,fit_file)]
    require_hashes(cfg["inputs"]|bases["inputs"]|arm["inputs"]|model["weights"])
    enrolled=[r for r in arm["records"] if r["split"]!="test" and r["selected"] and len(r["selected"]["actions"])>=2]
    if {r["tree"] for r in enrolled}&set(model["training_trees"]):
        raise ValueError("A reserve tree was already fitted by the frozen selector")
    cat=read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    raster=Grid.read(Path(map_cfg["full_map"]))
    require_hashes({str(raster.path):map_cfg["map_yaml_sha256"],str(raster.image_path):map_cfg["map_image_sha256"]})
    mesh=Path(cat["wood_cache"])
    wood=read(mesh)
    h=footprint_rectangle(cfg["footprint"],cfg["padding_m"])
    out.mkdir(parents=True,exist_ok=False)
    crops=out/"cropped_checks"
    crops.mkdir()
    inputs=fingerprints([registry,plan,screen,map_file,fit_file,raster.path,raster.image_path,mesh,Path(__file__)])
    rows=[]; summaries=[]
    for r in enrolled:
        key=r["tree"]
        choice=r["selected"]["station_index"]
        indices=sorted(range(len(r["stations"])),key=lambda i:(i!=choice,i))
        checked=[]; masks=[]
        for i in indices:
            s=r["stations"][i]
            legs={k:s[k]["selected"]["path"] for k in ("ingress","egress")}
            scene=crops/f"tree_{key:03d}_{i:02d}"
            raw=raster.crop_route([legs["ingress"][0],s["park"],legs["egress"][-1]],scene)
            actual=Grid.read(Path(raw["research_yaml"]))
            pixels,_=actual.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
            pixels.save(actual.image_path)
            actual=replace(actual,pixels=pixels)
            hits={k:blocked_segment(actual,p,h) for k,p in legs.items()}
            receipt=fingerprints([actual.path,actual.image_path])
            inputs |= receipt
            checked.append(dict(original_index=i,first_blocked=hits,checked_crop=receipt))
            if not any(hits.values()):
                masks.append(s|dict(original_index=i))
                if len(masks)==3:
                    break
        summaries.append(dict(tree=key,site=r["site"],historical_optical_fold=r["split"],stations=checked,clear=len(masks)))
        row={k:r[k] for k in ("tree","site","stratum","previous_wrist_collection")}
        rows.append(row|dict(split="test",historical_optical_fold=r["split"],stations=masks))
    proof=out/"exact_reserve_crops.json"
    save(proof,dict(inputs=inputs,rows=summaries,scope="Additional native comparison with the V32 frozen model, not original test "
             "enrollment. Choose from previously nominated poses using exact swept crops only. These targets were "
             "sensor-only optical holdouts in the separate V33 synthetic study, never in the V32 model fit."))
    frozen=out/"registration.json"
    save(frozen,cfg|dict(targets=[{k:v for k,v in r.items() if k!="stations"} for r in rows],
                         inputs=inputs|fingerprints([proof]),scope=read(proof)["scope"]))
    save(out/"protocol.json",bases|dict(rows=rows,inputs=inputs|fingerprints([proof,frozen]),scope=read(proof)["scope"]))
    print(json.dumps(dict(enrolled=len(rows),clear=Counter({r["tree"]:len(r["stations"]) for r in rows}))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","map","forecast","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    reserve(a.root,a.map,a.forecast,a.output)


if __name__=="__main__":
    main()
