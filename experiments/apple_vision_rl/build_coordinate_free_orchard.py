"""Export audited RGB, robot feedback and actions; never export scene targets."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .continuous_chunk import HORIZON
from .continuous_dataset import read_windows, sha256
from .continuous_joint_observation import JointLayout, recorded_state
from .fit_continuous_contact_balance import curriculum_label
from .fit_continuous_custody_mix import audited_case
from .fit_continuous_launch_balance import episode
from .retimed_continuous_study import read, verify, write


def split(tree, held, fixed_validation):
    if tree in held:
        return "test"
    bucket = hashlib.sha256(f"orchard-data-scale-v1/{tree}".encode()).digest()[0]
    return "validation" if tree in fixed_validation or bucket < 34 else "train"


def group(w, label):
    if label not in ("approach", "launch"):
        return label
    line = np.concatenate((np.zeros((1, 3)), w.actions[:, :3].cumsum(0)))
    direct = line[-1]
    length = np.linalg.norm(direct)
    if length < .006:
        return label
    orthogonal = line - (line @ direct / length**2)[:, None]*direct
    return "curved_approach" if float(np.linalg.norm(orthogonal, axis=1).max()) >= .010 else label


def mark_launch(windows, enabled):
    starts = [w.stamp_ns for w,label in windows if label == "approach"]
    if enabled and starts:
        end = min(starts) + 1_800_000_000
        return [(w, "launch" if label == "approach" and w.stamp_ns <= end else label) for w,label in windows]
    return windows


def partial_clips(proof, inventory):
    doc = read(proof)
    if doc["schema"] != "actual-orchard-incomplete-pick-stage-supervision-v1" or not doc["inputs"]:
        raise ValueError("Incomplete stages need an independently signed original capture")
    verify(doc["inputs"])
    allowed = {"approach", "close", "hold", "twist", "retreat"}
    for case in doc["cases"]:
        site, tree = case["site"], case["tree"]
        if (inventory[site] != tree or case["successful_pick"] is not False or case["complete_route"] is not False
                or not set(case["windows"]) <= allowed or tree in {47, 114, 195}):
            raise ValueError("No held-out, unsuccessful-carry or release claims may enter staged supervision")
        tape = Path(case["tape"])
        actual = {w.stamp_ns: w for w in read_windows(tape, HORIZON)[0]}
        windows = [(actual[t],stage) for stage, stamps in case["windows"].items() for t in stamps]
        if not windows or len(set(w.stamp_ns for w,_ in windows)) != len(windows):
            raise ValueError("Require distinct verified time windows from each staged observation stream")
        yield site, tree, proof, windows, "certified_pretransfer_only"


def catalog(root, inventory, registered):
    physical, legacy, refusals = [], [], []
    signed = set(map(Path, registered["train_picks"] + registered["held_picks"]))
    signed |= set(root.rglob("verified_stow_to_tray.json"))
    for proof in sorted(signed):
        try:
            case, _ = audited_case(proof, inventory)
            physical.append((case["site"], case["tree"], proof, [(w, group(w, label))
                for label, windows in case["groups"].items() for w in windows], "physical_complete"))
        except (ValueError, OSError, KeyError, StopIteration) as exc:
            refusals.append(dict(source=str(proof), error=str(exc)))
    full = set(Path(src).parent/"continuous"/site for site, _, src, _, _ in physical)
    for path in sorted(root.rglob("recording.json")):
        if path.parent in full:
            continue
        try:
            metadata = read(path)
            run = Path(metadata["source"])
            proof = run.parent/"verified_snapshot.json"
            clip, _ = episode(path.parent, proof, inventory, before_detach=True)
            windows = []
            for w in clip["windows"]:
                label = curriculum_label(w, clip["phases"], clip["launch"])
                if label in ("launch", "approach", "close"):
                    windows.append((w, group(w, label)))
            if not windows:
                raise ValueError("No eligible action before artificial detachment")
            legacy.append((clip["site"], clip["tree"], proof, windows, "pre_detach_only"))
        except (ValueError, OSError, KeyError, StopIteration) as exc:
            refusals.append(dict(source=str(path), error=str(exc)))
    return physical + legacy, refusals


def build(args):
    registry = read(args.protocol)
    inventory = {x["site"]: x["tree"] for x in read(args.inventory)["rows"]}
    clips, refusals = catalog(args.scan, inventory, registry)
    for partial in args.partial_proof:
        clips.extend(partial_clips(partial, inventory))
    held = set(registry["held_trees"]) | {114}
    validation = set(registry["route_validation_trees"])
    layout = JointLayout.from_document(registry["layout"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows, states, actions, offsets, seen = [], [], [], [], set()
    blob = args.output/"camera_jpeg.bin"
    with blob.open("xb") as jpeg:
        for site, tree, proof, windows, scope in clips:
            subset = split(tree, held, validation)
            if scope in ("certified_pretransfer_only", "physical_complete") and args.physical_launch:
                # Complete clips already include geometric grouping; preserve non-straight approaches.
                windows = mark_launch(windows, True)
            if scope == "certified_pretransfer_only":
                windows = [(w, group(w, label)) for w,label in windows]
            for w, stage in windows:
                signature = (w.tracks, w.stamp_ns)
                if signature in seen:
                    continue
                try:
                    state = recorded_state(w)
                    layout.normalize(state[8:])
                except (ValueError, OSError, KeyError) as exc:
                    refusals.append(dict(source=str(w.tracks[0]), error=str(exc)))
                    continue
                seen.add(signature)
                record = []
                for path in w.tracks:
                    data = path.read_bytes()
                    record.append((jpeg.tell(), len(data)))
                    jpeg.write(data)
                states.append(state)
                actions.append(w.actions)
                offsets.append(record)
                rows.append(dict(site=site, tree=tree, split=subset, stage=stage, scope=scope,
                                 tape=str(w.tracks[0].parent), time_ns=w.stamp_ns))
    if not rows or set(r["split"] for r in rows) != {"train", "validation", "test"}:
        raise RuntimeError("The enlarged corpus must retain independent tree-disjoint evaluation")
    arrays = args.output/"actions.npz"
    np.savez_compressed(arrays, state=np.asarray(states), actions=np.asarray(actions, dtype=np.float32),
                        offsets=np.asarray(offsets, dtype=np.int64))
    counts = {k: dict(windows=sum(r["split"]==k for r in rows), trees=len({r["tree"] for r in rows if r["split"]==k}),
                    recordings=len({r["tape"] for r in rows if r["split"]==k}),
                    stages=dict(Counter(r["stage"] for r in rows if r["split"]==k)))
              for k in ("train", "validation", "test")}
    write(args.output/"manifest.json", dict(layout=layout.document(), rows=rows, counts=counts, excluded=len(refusals),
        bundles={p.name:sha256(p) for p in (blob, arrays)},
        scope="Only synchronized camera JPEG, measured arm/encoder state and observed valid teacher commands."))
    write(args.output/"local_provenance.json", dict(sources=[dict(site=s,tree=t,proof=str(p),scope=sc) for s,t,p,_,sc in clips],
                                                exclusions=refusals, source_protocol=sha256(args.protocol)))
    print(json.dumps(dict(counts=counts, recordings=len(clips), exclusions=len(refusals))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scan", "protocol", "inventory", "output"):
        p.add_argument("--"+name, required=True, type=lambda v:Path(v).resolve())
    p.add_argument("--partial-proof", type=lambda v:Path(v).resolve(), action="append", default=[])
    p.add_argument("--physical-launch", action="store_true")
    build(p.parse_args())
