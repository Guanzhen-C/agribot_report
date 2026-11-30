"""Resume the frozen arm assay using completed, identity-checked park receipts."""

import argparse
import json
from pathlib import Path

from . import orchard_cross_stage_assay as assay
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


def index(root):
    cfg,_,signed=assay.ledger(root)
    if not cfg["scope"].startswith("Held-out synthetic"):
        raise ValueError("Do not mix discovery and held-out arm receipts")
    full={tag:(row,station) for row in cfg["rows"] for tag,station in row["parks"].items()}
    files=list((root/"arm").glob("t*.json"))
    shards=root/"arm_batches"
    if shards.is_dir():
        files.extend(shards.glob("batch_*/arm/t*.json"))
    found={}
    for p in sorted(files):
        tag=p.stem
        if tag in found or tag not in full:
            raise ValueError("Duplicate or unregistered mechanical receipt")
        raw=read(p)
        row,park=full[tag]
        actual=raw["whole_nominal"]
        dirs=raw["nominal_world_directions"]
        if (actual["site"],actual["tree"],actual["stations"])!=(row["site"],row["tree"],[park]):
            raise ValueError("The raw receipt was checked on a different parking command")
        count=len(actual["selected"]["actions"]) if actual["selected"] else 0
        if len(dirs)!=count:
            raise ValueError("Mechanical action labels and world directions differ")
        nominal=assay.common_actions(dirs)
        shared=set(range(count)) if nominal else set()
        variants=raw["arrival_rechecks"]
        if len(variants)!=(len(park["bases"])-1 if nominal else 0):
            raise ValueError("Missing arrival conditions for the exact arm directions")
        for v in variants:
            shared &= set(v["valid"])
        if sorted(shared)!=raw["common_direction_ids"]:
            raise ValueError("The mechanical receipt omitted a common action")
        found[tag]=dict(tree=row["tree"],site=row["site"],nominal_action_count=count,
                        nominal_pair=nominal,robust_pair=assay.common_actions([dirs[i] for i in sorted(shared)]),proof=str(p))
        signed |= fingerprints([p])
    pending=[tag for tag in full if tag not in found]
    return cfg,signed|fingerprints([Path(__file__)]),found,pending


def checkpoint(root,output):
    _,signed,rows,pending=index(root)
    prior=root/"arm/checked.json"
    if not pending and not prior.exists():
        prior.parent.mkdir(exist_ok=True)
        save(prior,dict(inputs=signed,rows=rows,scope="Exact assay merged from fixed, hash-verified per-park batches"))
    save(output,dict(inputs=signed,completed=len(rows),pending=pending,scope="Incomplete rows are untested, not failures."))
    print(json.dumps(dict(completed=len(rows),pending=len(pending),complete=not pending)),flush=True)


def resume(root,num):
    cfg,signed,_,pending=index(root)
    if num<1 or not pending:
        raise ValueError("Supply a positive budget for pending receipts")
    chosen=set(pending[:num])
    base=root/"arm_batches"
    base.mkdir(exist_ok=True)
    next_id=max((int(p.name.split("_")[1]) for p in base.glob("batch_*")),default=-1)+1
    window=base/f"batch_{next_id:03d}"
    window.mkdir(exist_ok=False)
    rows=[]
    for r in cfg["rows"]:
        use={k:p for k,p in r["parks"].items() if k in chosen}
        if use:
            rows.append(r|dict(parks=use,selected={m:[k for k in tags if k in use] for m,tags in r["selected"].items()}))
    save(window/"nominations.json",cfg|dict(inputs=cfg["inputs"]|signed,rows=rows))
    assay.arm(window)
    checkpoint(root,window/"checkpoint.json")


def interim(root,output):
    cfg,signed,found,pending=index(root)
    raw=root/"front/observed.json"
    views=read(raw)
    require_hashes(views["inputs"])
    considered=[r for r in cfg["rows"] if r["parks"] and r["parks"].keys()<=found.keys()]
    included={tag for r in considered for tag in r["parks"]}
    output.mkdir(exist_ok=False)
    for sub in ("arm","front"):
        (output/sub).mkdir()
    name=output/"nominations.json"
    save(name,cfg|dict(inputs=cfg["inputs"]|signed,rows=considered,
         scope="Interim: only complete scheduled trees. Do not extrapolate to the held-out cohort."))
    save(output/"arm/checked.json",dict(rows={k:v for k,v in found.items() if k in included},inputs=signed))
    save(output/"front/observed.json",dict(rows={k:v for k,v in views["rows"].items() if k in included},
         inputs=views["inputs"]|fingerprints([raw])))
    save(output/"coverage.json",dict(inputs=signed|fingerprints([raw,name]),registered=len(cfg["rows"]),
         complete=[r["tree"] for r in considered],pending_parks=len(pending)))
    assay.report(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("checkpoint","resume","interim"))
    for k in ("root","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--parks",type=int)
    a=p.parse_args()
    if a.mode=="checkpoint" and a.output:
        checkpoint(a.root,a.output)
    elif a.mode=="resume" and a.parks:
        resume(a.root,a.parks)
    elif a.mode=="interim" and a.output:
        interim(a.root,a.output)
    else:
        p.error("Supply the checkpoint path or the maximum number of parks to resume")
