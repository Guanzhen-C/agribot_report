"""Check the frozen orchard poses with the original full MoveIt task geometry."""

import argparse
import json
import os
from pathlib import Path

from .anchored_reach import planning_session
from .approach_capture import fingerprints, require_hashes
from .heldout_orchard import SCHEMA
from .joint_stations import read, save
from .park_reach_search import Wood, certify, screen_one


def run(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("98","1"):
        raise ValueError("Use the isolated research MoveIt domain")
    from agribot_hil_apple.arm_preflight import STOW

    registry = root/"geometry.json"
    geometry = read(registry)
    require_hashes(geometry["inputs"])
    if geometry["schema"]!=SCHEMA or (root/"arm_screen.json").exists():
        raise ValueError("Use the unchanged geometry screen and a new arm result")
    catalog = read(Path(geometry["catalogue"]))
    wood = Wood(read(Path(catalog["wood_cache"])))
    sites = {s["site"]:s for s in catalog["sites"]}
    out = root/"moveit"
    out.mkdir(exist_ok=False)
    rows = []
    with planning_session(out,catalog) as oracle:
        for tree in geometry["records"]:
            checked = []
            for i,proposal in enumerate(tree["proposals"]):
                name = proposal["site"]
                case = dict(target=name,fruits=[sites[name]],joints=list(STOW))
                context = proposal["view"]["context_site"]
                if context is not None:
                    case["fruits"].append(sites[context])
                nominal,*perturbed = proposal["bases"]
                plan = screen_one(oracle,nominal,wood,case,geometry["arm_angles"])
                neighbor = [certify(oracle,b,wood,case,plan["passed"]["world_direction"]) for b in perturbed] if "passed" in plan else []
                passed = "passed" in plan and len(neighbor)==2 and all(v["labels"]==[1]*4 for v in neighbor)
                checked.append(dict(index=i,site=name,plan=plan,robust=neighbor,passed=passed))
                print(json.dumps(dict(tree=tree["tree"],index=i,site=name,nominal="passed" in plan,
                      robust=sum(v["labels"]==[1]*4 for v in neighbor),passed=passed)),flush=True)
            row = dict(tree=tree["tree"],checks=checked,selected=next((v["index"] for v in checked if v["passed"]),None))
            rows.append(row)
            save(out/f"tree_{tree['tree']:03d}.json",row)
    save(root/"arm_screen.json",dict(schema=SCHEMA,inputs=fingerprints([registry,Path(__file__),
        Path(__file__).with_name("park_reach_search.py"),Path(__file__).with_name("chain_oracle.py")]),records=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args().output.resolve())


if __name__=="__main__":
    main()
