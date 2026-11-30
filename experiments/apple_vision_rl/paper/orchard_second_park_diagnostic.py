"""Try the next previously checked park after a common ingress veto."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from . import orchard_schedule_topology_live as live
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .orchard_ingress_replay import replay


LAYOUT="open_v"


@contextmanager
def open_only():
    old=live.LAYOUTS
    live.LAYOUTS=(LAYOUT,)
    try:
        yield
    finally:
        live.LAYOUTS=old


def freeze(source,study,center,optics,weights,root):
    audit=source/"audited/verified.json"
    protocol=source/LAYOUT/"protocol.json"
    tested,original=read(audit),read(protocol)
    require_hashes(tested["inputs"]|original["inputs"])
    rows=[r for r in tested["rows"] if r["layout"]==LAYOUT]
    if len(rows)!=2 or any(r["status"]!="startup_or_ingress" or "stop envelope" not in (r["error"] or "") for r in rows):
        raise ValueError("Do not replace an evaluated harvest or selection failure")
    root.mkdir(exist_ok=False,parents=True)
    raw=fingerprints([Path(__file__),audit,protocol])
    ingress=[]
    for r in rows:
        n=Path(r["raw"])
        run,=read(n)["runs"]
        report=replay(dict(directory=run["view"]["directory"],variant=r["role"]),raw)
        ingress.append(report)
    save(root/"original_ingress.json",dict(rows=ingress,inputs=raw))
    source_held=study/"heldout_evaluation"
    target_dir=source_held/LAYOUT/"evaluation"
    report=target_dir/"interim/verified.json"
    expected=read(report)
    require_hashes(expected["inputs"])
    tree=original["tree"]
    selected,=[r for r in expected["records"] if r["tree"]==tree]
    tags=[t for t in selected["methods"]["camera"] if
          t!=original["park_id"] and expected["parks"][t]["robust_joint"]]
    if not tags:
        raise ValueError("No remaining previously certified park for the same locked fruit")
    alias=root/"registry"
    held=alias/"heldout_evaluation"
    staging=held/LAYOUT/"evaluation"
    (staging/"interim").mkdir(parents=True)
    (held/"locked_targets.json").symlink_to(source_held/"locked_targets.json")
    (staging/"nominations.json").symlink_to(target_dir/"nominations.json")
    states=expected["inputs"]|raw|fingerprints([report,root/"original_ingress.json"])
    method=selected["methods"]|dict(camera=tags)
    save(staging/"interim/verified.json",expected|dict(inputs=states,records=[selected|dict(methods=method)],
         scope="Route-change diagnostic only, no second cohort count."))
    destination=root/"pair"
    with open_only():
        live.materialize(alias,center,optics,weights,destination)
    chosen=read(destination/LAYOUT/"protocol.json")
    if chosen["tree"]!=tree or chosen["site"]!=original["site"] or chosen["park_id"] not in tags:
        raise ValueError("Diagnostic trial changed the registered fruit")
    save(root/"route_change.json",dict(inputs=states|fingerprints([destination/LAYOUT/"protocol.json"]),
         tree=tree,site=chosen["site"],first=original["park_id"],next=chosen["park_id"],
         scope="Same independent fruit already registered. Alternate pose considered only after common ingress failure."))
    print(json.dumps(dict(tree=tree,site=chosen["site"],park=chosen["park_id"])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","audit"))
    for k in ("root","source","study","center","optics","weights"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze" and all((a.source,a.study,a.center,a.optics,a.weights)):
        freeze(a.source,a.study,a.center,a.optics,a.weights,a.root)
    elif a.action=="batch":
        require_hashes(read(a.root/"route_change.json")["inputs"])
        live.batch(a.root/"pair"/LAYOUT,0)
    elif a.action=="audit":
        with open_only():
            live.audit(a.root/"pair",a.root/"audited")
    else:
        p.error("Supply the verifiable earlier pair or isolated route diagnostic")
