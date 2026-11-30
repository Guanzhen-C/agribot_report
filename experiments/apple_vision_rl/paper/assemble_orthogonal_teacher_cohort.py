"""Register orthogonal recoveries from separately verified original-orchard trials."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from . import collect_large_open_pinch_corrections as recovery
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def cohort(parent, selection, manifest):
    roster = read(manifest)["rows"]
    train = {(r["site"],r["tree"]) for r in roster if r["split"]=="train"}
    reserved = {r["tree"] for r in roster if r["split"]!="train"}
    pins = fingerprints([Path(__file__),manifest])
    stock = None
    tasks,folders,trees,sites = [],[],set(),set()
    for root,key in selection:
        protocol = root/"protocol.json"
        d = read(protocol)
        if stock is None:
            stock = d
        if any(d[k]!=stock[k] for k in ("source","schema","bench","fixture")):
            raise ValueError("Cannot combine different orchards or fixtures")
        reserved.update(d["excluded"])
        item, = (r for r in d["tasks"] if r["key"]==key)
        site,tree = item["site"],item["tree"]
        if (site,tree) not in train or tree in reserved or tree in trees or site in sites:
            raise ValueError("Enroll distinct original training trees only")
        folder = (root/"trials"/key).resolve(strict=True)
        proof = folder/"verified_stow_to_tray.json"
        report = read(proof)
        if (report["schema"]!=recovery.base.visited.stock.SCHEMA or len(report["tray_witnesses"])!=5 or
                any(report[k]!=item[k] for k in ("key","site","tree","park","reference"))):
            raise ValueError("Only previously verified stow-to-tray runs at the original registered park")
        for source_pins in (d["inputs"],report["signed"],fingerprints([proof,protocol])):
            if any(pins[k]!=source_pins[k] for k in pins.keys()&source_pins.keys()):
                raise ValueError("Original cohort artifacts disagree")
            pins |= source_pins
        trees.add(tree)
        sites.add(site)
        tasks.append(item)
        folders.append((key,folder))
    if len(tasks)<3 or len({k for k,_ in folders})!=len(tasks):
        raise ValueError("At least three independently verified keys on distinct training trees")
    if trees & reserved:
        raise ValueError("All source archives must agree that enrolled trees are outside the reserved sets")
    require_hashes(pins)
    trials = parent/"trials"
    trials.mkdir(parents=True)
    for key,folder in folders:
        (trials/key).symlink_to(folder,target_is_directory=True)
    save(parent/"protocol.json",stock|dict(tasks=tasks,inputs=pins,excluded=sorted(reserved),
                                        scope="Verified physical teaching sources; training only"))
    return [r["site"] for r in tasks]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assembly","root","manifest","observer"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--from-trial",action="append",nargs=2,metavar=("ARCHIVE","KEY"),required=True)
    a = parser.parse_args()
    sites = cohort(a.assembly,[(Path(root).resolve(),key) for root,key in a.from_trial],a.manifest)
    recovery.register(SimpleNamespace(teacher=a.assembly,root=a.root,manifest=a.manifest,observer=a.observer,site=sites))
