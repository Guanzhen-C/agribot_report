"""Export the actual reopen-to-custody prefix from signed offline recovery demonstrations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_orchard_panorama import joined, packed_rgb
from .continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from .continuous_dataset import read_windows
from .continuous_joint_observation import JointLayout, index_frames, recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SOURCE = "real-original-vla-empty-pinch-to-open-and-custody-v1"
SCHEMA = "measured-native-reopen-action-prefix-v1"
PERTURBED = "physically_provoked_empty_close"


def contains_reopen(state, command):
    if state.shape!=(14,) or command.shape!=(HORIZON,8) or not np.isfinite(np.r_[state,command.ravel()]).all():
        raise ValueError("Use the true native servo data with the original measured observation layout")
    early = command[:EXECUTE_STEPS]
    gap = early[:,6:].sum(axis=1)
    # Preserve a genuine stationary jaw opening, not a retreat whose final state happens to be open.
    return (.001<=state[7]<=.008 and gap[-1]-state[7]>=.003 and gap.min()>=state[7]-.0007
            and np.max(np.abs(early[:,:6]-state[None,8:]))<=.018)


def captured_pin(row,archives,pinned):
    raw = Path(row["from_archive"])
    driven = row.get("capture_root")
    if driven is None:
        return raw.parent.parent in archives
    root = Path(driven)
    record,protocol = (root/k for k in ("driven_training_feedback.json","capture_protocol.json"))
    if (root not in archives or raw.parent!=root/"episodes"/row["site"] or
            any(str(p) not in pinned for p in (record,protocol,raw))):
        return False
    data = read(record)
    if (data["result"]["site"],data["result"]["tree"])!=(row["site"],row["tree"]):
        return False
    for q in data["records"]:
        if q["packet"]!=str(raw) or q["stamp_ns"]!=row["archived_ns"]:
            continue
        if row.get("correction_role")!=PERTURBED:
            return q["low_before_any_observed_contact"]
        ns = data["result"]["first_external_contact_ns"]
        return (not q["low_before_any_observed_contact"] and q["aperture_m"]>=.0164 and
                (ns is None or q["stamp_ns"]<ns-150_000_000))
    return False


def load_trial(path, config, allowed, archives, native, layout, permit_perturbed=False):
    doc = read(path)
    row, = (r for r in config["tasks"] if r["key"]==path.parent.name)
    pinned = config["inputs"]|doc["signed"]
    origin = row["correction_role"]
    deliberate = (permit_perturbed and origin==PERTURBED and config.get("intervention_is_training_only") is True and
                  .001<=row.get("staging_total_gap_m",0.)<=.008)
    if (doc.get("empty_jaw_recovery")!=SOURCE or (doc["site"],doc["tree"]) not in allowed or
            len(doc["tray_witnesses"])!=5 or (origin!="actual_empty_close" and not deliberate) or
            (doc["site"],doc["tree"])!=(row["site"],row["tree"]) or not captured_pin(row,archives,pinned)):
        raise ValueError("Require an eligible, actually visited empty grip and subsequently complete original task")
    if any(str(p) not in pinned for p in (path.parent/"native_gripper_contact.jsonl",Path(doc["opening"]))):
        raise ValueError("Opening and physical contact feedback must already be signed")
    require_hashes(pinned)
    release = read(Path(doc["opening"]))
    dense = Path(doc["episode"])
    if release["schema"]!=SOURCE or not dense.is_relative_to(path.parent) or release["opened_ns"]<=release["initial_ns"]:
        raise ValueError("The actual reopening must precede the recovered trajectory and release")
    if deliberate:
        stage = read(path.parent/"visited_stage.json")
        if (str(path.parent/"visited_stage.json") not in pinned or release.get("origin")!=origin or
                not .001<=sum(stage["joints"][-2:])<=.008 or stage.get("intervened_gap_m")!=row["staging_total_gap_m"] or
                release.get("archived_total_gap_m",0.)<.0164):
            raise ValueError("A perturbed example must preserve separately the real previously open and newly closed feedback")
    source, side = dense/"samples.jsonl",dense/"side_lenses.jsonl"
    motion, lenses = map(index_frames,(source,side))
    windows,_ = read_windows(dense,HORIZON)
    selected = []
    for w in windows:
        t = w.stamp_ns
        if not release["initial_ns"]-410_000_000<=t<release["opened_ns"] or t not in lenses:
            continue
        state = recorded_state(w)
        sequence = np.asarray([motion[t+k*PERIOD_NS]["command_joints"] for k in range(1,HORIZON+1)])
        if not contains_reopen(state,sequence):
            continue
        try:
            layout.normalize(state[8:])
            command = native.encode(state[8:],sequence)
        except ValueError:
            continue
        frames = joined(motion[t],lenses[t],t)
        if frames is None:
            continue
        lr = [dense/frames[k] for k in ("left","right")]
        if any(str(p) not in pinned or p.parent!=dense for p in (*w.tracks,*lr)):
            raise ValueError("The actual four optical rays and measured joint packet must be present before opening")
        wrist, wide = map(packed_rgb,w.tracks)
        panorama = optics.project(dict(center=wide,left=packed_rgb(lr[0]),right=packed_rgb(lr[1])))
        selected.append((dict(site=row["site"],tree=row["tree"],proof=str(path),stamp_ns=t,origin=origin),
                         np.stack((wrist,panorama)),state,command))
    return selected,pinned|fingerprints([path,source,side])


def run(a):
    manifest = read(a.manifest)
    if manifest["overview_panorama"]!=optics.document():
        raise ValueError("The original camera mount cannot change")
    held = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    allowed = {(r["site"],r["tree"]) for r in manifest["rows"] if r["split"]=="train" and r["tree"] not in held}
    layout = JointLayout.from_document(manifest["layout"])
    if layout!=JointLayout.from_urdf(a.urdf):
        raise ValueError("Use the installed native plant, not generic inverse-generated labels")
    native = NativeChunk(a.urdf)
    evidence = fingerprints([a.manifest,a.urdf,Path(__file__)])
    require_hashes(evidence)
    rows,x,s,y = [],[],[],[]
    counts = Counter()
    seen = set()
    for teacher in a.teacher:
        config_path,summary_path = (teacher/s for s in ("protocol.json","summary.json"))
        config,summary = map(read,(config_path,summary_path))
        if config.get("empty_jaw_recovery")!=SOURCE:
            raise ValueError("The physical recovery schema cannot change")
        for refs in (fingerprints([config_path,summary_path]),config["inputs"]):
            if any(evidence[k]!=refs[k] for k in evidence.keys()&refs.keys()):
                raise ValueError("Conflicting recovery source signatures")
            evidence |= refs
        for trial in summary["results"]:
            if trial["returncode"] or not trial["proof"]:
                continue
            proof = Path(trial["proof"])
            if not proof.is_relative_to(teacher/"trials") or proof in seen:
                raise ValueError("Do not reuse a verified original recovery trial")
            seen.add(proof)
            content,pins = load_trial(proof,config,allowed,a.archive,native,layout,a.permit_perturbed)
            if any(evidence[k]!=pins[k] for k in evidence.keys()&pins.keys()):
                raise ValueError("An original observation changed after certifying the true reopening")
            evidence |= pins
            for meta,observations,state,native_action in content:
                rows.append(meta)
                x.append(observations)
                s.append(state)
                y.append(native_action)
                counts[meta["tree"]]+=1
    origins = Counter(row["origin"] for row in rows)
    if len(counts)<2 or min(counts.values())<2 or origins["actual_empty_close"]<2:
        raise ValueError(f"This cohort still lacks independently verified active reopening across different trees: {counts}")
    require_hashes(evidence)
    a.output.mkdir(parents=True,exist_ok=False)
    pack = a.output/"reopen_prefixes.npz"
    np.savez_compressed(pack,images=np.stack(x),state=np.stack(s),actions=np.stack(y))
    result = dict(schema=SCHEMA,rows=rows,counts=dict(counts),origins=dict(origins),arrays=str(pack),inputs=evidence|fingerprints([pack]),
        scope="Physical low-aperture to open transition before moving from a genuinely visited failed native state. "
              "A recovery label is auxiliary, with no fruit coordinates, stage, or scripted command supplied at inference.")
    save(a.output/"dataset.json",result)
    print(json.dumps(dict(frames=len(rows),trees=dict(counts))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    for name in ("archive","teacher"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--permit-perturbed",action="store_true")
    run(p.parse_args())
