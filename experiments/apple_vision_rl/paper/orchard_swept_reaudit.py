"""Keep the native failure and requalify only preregistered same-fruit paths."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_native_direction_pair import METHODS, WRIST_MODE


def run(root, primary, out):
    registry,plan,prior=(root/"registration.json",root/"protocol.json",primary/"audit.json")
    owner,cohort,ledger=[read(p) for p in (registry,plan,prior)]
    require_hashes(owner["inputs"]|cohort["inputs"]|ledger["inputs"])
    entered=[r for r in ledger["registered"] if r["final_status"]=="scheduled"]
    if not entered:
        raise ValueError("No captured route failure to explain")
    out.mkdir(parents=True,exist_ok=False)
    registered=[]; notes=[]
    inputs=fingerprints([registry,plan,prior,Path(__file__)])
    for marked in entered:
        tree=marked["tree"]
        paths=[primary/f"tree_{tree:03d}"/m/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"/"mission.json" for m in METHODS]
        missions=[read(p) for p in paths]
        if not all(x["status"]=="failed" and len(x["navigation"])==1 and
                   x["navigation"][0]["phase"]=="mobile_to_pickup" for x in missions):
            raise ValueError("The original pair must stop before either policy can pick a direction")
        if not any(x["navigation"][0].get("path_map_clear") and
                   x["navigation"][0]["error"]=="Registered route and native Smac path do not share a clear corridor"
                   for x in missions):
            raise ValueError("Retain this branch for recorded padded-reference intake vetoes")
        maps=[m["manifest"]["mobile_research"]["map"] for m in missions]
        g=Grid.read(Path(maps[0]["research_yaml"]))
        images=[Grid.read(Path(s["research_yaml"])) for s in maps[1:]]
        if any(a.config!=g.config or a.pixels.tobytes()!=g.pixels.tobytes() for a in images):
            raise ValueError("Native pair did not use the same raster geometry")
        compare=read(root/"screen"/f"{tree:03d}.json")
        frozen,=[r for r in cohort["rows"] if r["tree"]==tree and r["site"]==marked["site"]]
        if any(compare[k]!=v for k,v in frozen.items()):
            raise ValueError("Do not change the original same-fruit nominations")
        original=compare["selected"]["station_index"]
        h=footprint_rectangle(maps[0]["footprint"],owner["padding_m"])
        reports=[]; allowed=[]
        for i,s in enumerate(frozen["stations"]):
            if s["site"]!=marked["site"]:
                raise ValueError("No target replacement after mobile outcomes")
            locations={k:blocked_segment(g,s[k]["selected"]["path"],h) for k in ("ingress","egress")}
            reports.append(dict(original_index=i,park=s["park"],first_blocked_pose=locations))
            if not any(locations.values()):
                allowed.append(s|dict(original_index=i))
        if not reports[original]["first_blocked_pose"]["ingress"]:
            raise ValueError("The original route veto was not isolated to the nominal padded sweep")
        registered.append({k:v for k,v in frozen.items() if k!="stations"}|dict(stations=allowed))
        signed=fingerprints([*paths,g.path,g.image_path,root/"screen"/f"{tree:03d}.json"])
        inputs|=signed
        notes.append(dict(tree=tree,site=frozen["site"],original_index=original,checks=reports,
                          originally_nominated=len(frozen["stations"]),exact_clear=len(allowed),inputs=signed,
                          measured_reasons={k:v["navigation"][0]["error"] for k,v in zip(METHODS,missions,strict=True)}))
    proof=out/"raster_reaudit.json"
    save(proof,dict(inputs=inputs,records=notes,scope="Padded continuous sampling on the actual cropped reference map. "
           "Loose swept rectangle missed an occupied edge cell; no map edit or padding change. Existing results are unaffected."))
    p=out/"registration.json"
    save(p,owner|dict(inputs=inputs|fingerprints([proof]),targets=[r for r in owner["targets"] if r["tree"] in {x["tree"] for x in registered}],
         scope="Postdiagnostic same-target recheck after both original variants stopped during route intake."))
    save(out/"protocol.json",cohort|dict(inputs=inputs|fingerprints([p,proof]),rows=registered))
    print(json.dumps(dict(cases=len(notes),candidates=Counter({str(n['tree']):n['exact_clear'] for n in notes}))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","primary","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.primary,a.output)


if __name__=="__main__":
    main()
