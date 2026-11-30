"""Repeat admitted real-physics demonstrations with a separately calibrated wide view."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_rehearsed_loaded_batch as teacher
from . import orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .observe_wider_overview import WIDE_FOV


def register(a):
    axes = read(a.vision)
    if axes["views"]["stock"]["status"]!="outside_view" or axes["views"]["wide"]["status"]!="supported":
        raise ValueError("The actual paired optical observation did not support wider recapture")
    require_hashes(axes["evidence"])
    marks = read(a.manifest)["rows"]
    allowed = {r["tree"] for r in marks if r["split"]=="train"} - {r["tree"] for r in marks if r["split"]!="train"}
    plans = []
    pins = fingerprints([a.vision,a.manifest,Path(__file__)]) | axes["evidence"]
    cfg = None
    for wave in a.source:
        protocol = wave/"protocol.json"
        source = read(protocol)
        if source["schema"]!=batch.SCHEMA or not source.get("fixture"):
            raise ValueError("Require independently witnessed stationary original fruit")
        if cfg is None:
            cfg = source
        if any(source[x]!=cfg[x] for x in ("fixture","source","bench")):
            raise ValueError("All recordings must come from the same intact physical plant")
        pins |= source["inputs"] | fingerprints([protocol])
        for candidate in source["tasks"]:
            if candidate["tree"] not in allowed:
                continue
            file = wave/"results"/(candidate["key"]+".json")
            row = read(file)
            if row["case"]!=candidate or not row["verified"] or row["exit"]:
                continue
            proof = Path(row["verified"])
            if proof != wave/"trials"/candidate["key"]/"verified_stow_to_tray.json":
                raise ValueError("Physical witness changed owners")
            accepted = read(proof)
            require_hashes(accepted["signed"])
            plans.append((candidate,proof))
            pins |= fingerprints([proof,file])
    # First cover distinct original trees; then permit a second, actually different parking view.
    selected, counts, occupied = [],{},set()
    for limit in (1,2):
        for case,proof in plans:
            key = (case["site"],tuple(case["park"]))
            if key in occupied or counts.get(case["tree"],0)>=limit:
                continue
            occupied.add(key)
            counts[case["tree"]] = counts.get(case["tree"],0)+1
            selected.append(case | dict(key=f"{len(selected)+1:03d}_{case['site']}",
                                        stock_custody_proof=str(proof)))
            if len(selected)==a.count:
                break
        if len(selected)==a.count:
            break
    if len(counts)<3 or any(case["tree"] in (47,195) for case in selected):
        raise ValueError("Do not reuse a single fruit's repeated clips or a navigation holdout for learning")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",cfg | dict(inputs=pins,tasks=selected,overview_hfov_rad=WIDE_FOV,
        scope="Private Gazebo wide-optics collection; unchanged pose, fruit, manipulator and custody checks."))
    print(json.dumps(dict(registered=len(selected),trees=len(counts),horizontal_degrees=math.degrees(WIDE_FOV))),flush=True)


def worker(root,key):
    import full_local as engine

    create = engine.prepare
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["overview_hfov_rad"]!=WIDE_FOV:
        raise ValueError("Unexpected lens")

    def scene(*args,**kwargs):
        result = create(*args,**kwargs)
        folder = args[1] if len(args)>1 else kwargs["scene"]
        world = folder/"world.sdf"
        document = ET.parse(world)
        fov = document.find(".//link[@name='base_link']/sensor[@name='apple_task_overview']/camera/horizontal_fov")
        if fov is None or math.isclose(float(fov.text),WIDE_FOV):
            raise ValueError("Expected the same original camera installation, changing only the lens")
        fov.text = str(WIDE_FOV)
        document.write(world,encoding="utf-8")
        result.update(research_overview_hfov_rad=WIDE_FOV)
        (folder/"rdk/mission.json").write_text(json.dumps(result)+"\n")
        return result

    with patch.object(engine,"prepare",scene):
        teacher.worker(root,key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    p.add_argument("command",choices=("register","run","worker"))
    p.add_argument("--root",type=path,required=True)
    p.add_argument("--manifest",type=path)
    p.add_argument("--vision",type=path)
    p.add_argument("--source",type=path,action="append",default=[])
    p.add_argument("--count",type=int,choices=range(3,17),default=10)
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="register":
        if not (a.manifest and a.vision and a.source):
            p.error("Register the actual calibration, custody records and training split")
        register(a)
    elif a.command=="worker":
        worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
