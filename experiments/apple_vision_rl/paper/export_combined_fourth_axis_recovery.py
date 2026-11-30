"""Index complete raw fourth-axis captures without duplicating image recordings."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from .. import export_physical_axis_recovery as exporter
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


RECEIPT = "verified_perturbed_to_tray.json"


def prepare(roots, index):
    inputs = {}
    flags = None
    trees = set()
    new_trees = set()
    sources = []
    for i, root in enumerate(roots):
        path = root/"protocol.json"
        registry = read(path)
        reference = {k: registry.get(k) for k in ("joint_axis", "reserve_schema", "bench", "source")}
        if flags is None:
            flags = reference
        if reference != flags or flags["joint_axis"] != 4:
            raise ValueError("All original fourth-axis captures must share plant and physics")
        pins = registry["inputs"] | fingerprints([path])
        if any(inputs[k] != pins[k] for k in pins.keys() & inputs.keys()):
            raise ValueError("A common source is signed with differing content")
        inputs |= pins
        registered = {case["key"]: (case["site"], case["tree"]) for case in registry["tasks"]}
        for proof in sorted(root.glob(f"trials/*/{RECEIPT}")):
            doc = read(proof)
            pair = (doc["site"], doc["tree"])
            if registered[proof.parent.name] != pair or doc["tree"] in trees:
                raise ValueError("Count each physically verified training tree only once")
            require_hashes(doc["signed"])
            trees.add(doc["tree"])
            if i:
                new_trees.add(doc["tree"])
            sources.append(proof)
    if not new_trees:
        raise ValueError("The new collection did not add any complete physical recovery")
    inputs |= fingerprints([Path(__file__), *sources])
    require_hashes(inputs)
    trials = index/"trials"
    trials.mkdir(parents=True, exist_ok=False)
    for n, proof in enumerate(sources):
        (trials/f"{n:03d}_{proof.parent.name}").symlink_to(proof.parent, target_is_directory=True)
    save(index/"protocol.json", flags | dict(inputs=inputs, raw_trials=[str(p) for p in sources],
                                             new_trees=sorted(new_trees)))
    return new_trees


def run(args):
    if len(set(args.collection)) != len(args.collection) or len(args.collection) < 2:
        raise ValueError("Require distinct old and new raw collections")
    new = prepare(args.collection, args.index)
    exporter.export(SimpleNamespace(axis=4, collection=args.index, manifest=args.manifest,
                                     urdf=args.urdf, output=args.output))
    data = read(args.output/"dataset.json")
    added = sorted(new & {r["tree"] for r in data["rows"]})
    if not added:
        raise ValueError("No new tree produced an exact synchronized native action prefix")
    save(args.output/"verified_growth.json", dict(dataset=str(args.output/"dataset.json"),
         inputs=fingerprints([args.output/"dataset.json", args.index/"protocol.json"]),
         added_trees=added, total_windows=len(data["rows"]), approved=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "urdf", "index", "output"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--collection", required=True, action="append", type=lambda s: Path(s).resolve())
    run(p.parse_args())
