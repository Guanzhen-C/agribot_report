"""Reconstruct phase labels from checked acquisitions and native geometry."""

from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read
from .stem_axis import features as terminal_features, jaw_intercept, stem_in_shell, surface_labels
from .stem_match_plan import pose_gap
from .stem_transport import features, frame_transform
from .stem_transport_capture import MID_M, PHASES

FULL_M = .075


def rgbd(path):
    with np.load(path,allow_pickle=False) as f:
        stamp = "depth_ns" if "depth_ns" in f.files else "depth_stamp_ns"
        joints = "joints" if "joints" in f.files else "joint_positions"
        return dict(path=str(path),rgb=f["wrist_rgb"],depth=f["wrist_depth_m"],stamp=int(f[stamp]),
                    tcp=f["tcp_in_base"].tolist(),base=f["base_in_world"].tolist(),jaws=f[joints][-2:].tolist())


def input_only(frame, distance):
    make = terminal_features if distance is None else lambda r,d: features(r,d,distance)
    x,xyz,roi = make(frame["rgb"],frame["depth"])
    return dict(x=x,xyz=xyz,roi=roi,**{k:frame[k] for k in ("tcp","base","stamp","path")})


def label(frame, native, stem, distance):
    result = input_only(frame,distance)
    line = stem_in_shell(native,stem,frame["tcp"],frame["base"])
    mask = surface_labels(result["xyz"],result["roi"],line)
    return result|dict(mask=mask,truth_m=jaw_intercept(line),true_axis=line.tolist())


def progress(first, later):
    zero = np.array([0.,0.,.071])
    position = frame_transform(zero,later["tcp"],later["base"],first["tcp"],first["base"])
    return float(position[2]-zero[2])


def live_paths(root, fold):
    protocol = read(root/"protocol.json")
    require_hashes(protocol["inputs"])
    rows,files,counts = [],fingerprints([root/"protocol.json"]),Counter()
    for job in protocol["jobs"]:
        if job["split"]!=fold:
            continue
        path = root/"attempts"/(job["id"]+".json")
        if not path.is_file():
            raise ValueError(f"Acquisition has not finished for {job['id']}")
        record = read(path)
        require_hashes(record["sources"])
        if job!=record["job"]:
            raise ValueError("Acquisition job changed from registration")
        files.update(fingerprints([path])|record["sources"])
        recorded = {}
        for path_ in map(Path,record["records"]):
            item = read(path_)
            probe = job["probes"][item["index"]]
            if item["index"] in recorded or any(item[k]!=v for k,v in probe.items()):
                raise ValueError("The registered measured intervention was changed")
            recorded[item["index"]] = (item,path_)
        for probe in job["probes"]:
            row = dict(tree=job["tree"],station=job["id"],key=f"{job['id']}:{probe['index']}",**probe,frames={})
            rows.append(row)
            counts["scheduled"] += 1
            if probe["index"] not in recorded:
                continue
            item,path_ = recorded[probe["index"]]
            row["record"] = str(path_)
            available = {}
            latest = -1
            for stage in PHASES:
                if stage not in item["frames"]:
                    continue
                sub = item["frames"][stage]
                obs = sub["observation"]
                source = {obs["path"]:obs["sha256"]}
                require_hashes(source)
                files.update(source)
                frame = rgbd(Path(obs["path"]))
                if frame["stamp"]!=obs["matched_ns"][0] or frame["stamp"]<=latest:
                    raise ValueError("Observation frames are not ordered by acquisition time")
                latest = frame["stamp"]
                available[stage] = frame,sub["fruit_in_world"]
            if len(available)>1:
                first = next(iter(available.values()))
                for frame,native in available.values():
                    delta,angle = pose_gap(first[1],native)
                    if delta>.001 or angle>.015 or pose_gap(first[0]["base"],frame["base"])[0]>.005:
                        raise ValueError("Paired views changed fruit identity, base, or physical stem geometry")
            for stage,(frame,native) in available.items():
                distance = None
                if stage=="early":
                    distance = FULL_M
                if stage=="middle":
                    distance = FULL_M-(progress(available["early"][0],frame) if "early" in available else MID_M)
                try:
                    row["frames"][stage] = label(frame,native,item["stem_m"],distance)
                except ValueError as ex:
                    row.setdefault("unscored",{})[stage] = str(ex)
                    continue
                counts[stage] += 1
            counts["all_three"] += set(row["frames"])==set(PHASES)
    for stage in PHASES:
        counts["missing_"+stage] = counts["scheduled"]-counts[stage]
    return rows,dict(counts),files


def prior_examples(previous, approach, allowed):
    """Get verified training-only early images; labels use geometry, not contacts."""
    audit_file = approach/"corpus_audit.json"
    audit = read(audit_file)
    require_hashes(audit["inputs"])
    files = fingerprints([audit_file,previous/"protocol.json"])
    rows = []
    stations = {r["station"]:r for r in audit["rows"] if r["split"]=="train" and r["tree"] in allowed}
    for key,r in stations.items():
        run = approach/key
        manifest,staging,world = run/"scene/rdk/mission.json",run/"staging.json",run/"scene/world.sdf"
        data,st = read(manifest),read(staging)
        model = st["model"]
        actor, = (m for m in ET.parse(world).findall("world/model") if m.get("name")==model)
        rigid = list(map(float,actor.findtext("pose").split()))
        ori = Rotation.from_euler("xyz",rigid[3:]).as_quat().tolist()
        native = [*st["socket_start"],*ori]
        stem = data["fruit_socket_to_branch_m"][model]
        files.update(fingerprints([manifest,staging,world]))
        witness = {st["path"]:st["sha256"]}
        require_hashes(witness)
        files.update(witness)
        anchor = rgbd(Path(st["path"]))
        rows.append(dict(tree=r["tree"],key=f"v20:{key}:anchor",**label(anchor,native,stem,FULL_M)))
        for obs in audit["rows"]:
            if obs["station"]!=key:
                continue
            event = read(Path(obs["trial_record"]))
            if event["along_mm"] not in (0,25,50) or event.get("socket_drift_m",1.)>.001:
                continue
            item = rgbd(Path(obs["preclose"]))
            dist = FULL_M-progress(anchor,item)
            rows.append(dict(tree=r["tree"],key=f"v20:{obs['id']}",**label(item,native,stem,dist)))
            files.update(fingerprints([Path(obs["trial_record"]),Path(obs["preclose"])]))
    plan = read(previous/"protocol.json")
    for job in plan["jobs"]:
        if job["split"]!="train" or job["tree"] not in allowed:
            continue
        setup = previous/job["id"]/"setup.json"
        s = read(setup)
        obs = s["anchor"]
        source = {obs["path"]:obs["sha256"]}
        require_hashes(source)
        files.update(source|fingerprints([setup]))
        rows.append(dict(tree=job["tree"],key=f"v21:{job['id']}",**label(rgbd(Path(obs["path"])),
                         s["nominal_fruit"],s["stem_m"],FULL_M)))
    return rows,files
