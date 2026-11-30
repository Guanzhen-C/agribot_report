"""Audit original stem observations and build depth-visible training labels."""

from collections import Counter
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read
from .stem_axis import features, jaw_intercept, stem_in_shell, surface_labels
from .stem_center_line import estimate as color_estimate


def observation(key, job, path, rec, stem):
    obs = rec["observation"]
    require_hashes({obs["path"]:obs["sha256"]})
    with np.load(obs["path"],allow_pickle=False) as f:
        rgb,depth = f["wrist_rgb"],f["wrist_depth_m"]
        if f["depth_ns"]!=obs["matched_ns"][0] or f["overview_ns"]!=obs["matched_ns"][1]:
            raise ValueError("Raw image stamps do not agree with the acquisition")
        x,xyz,roi = features(rgb,depth)
        fruit = rec.get("fruit_in_world",rec.get("fruit_before_close"))
        endpoints = stem_in_shell(fruit,stem,f["tcp_in_base"],f["base_in_world"])
        offset = jaw_intercept(endpoints)
        mask = surface_labels(xyz,roi,endpoints)
        color = color_estimate(rgb,depth)
    return dict(key=key,tree=job["tree"],station=job["id"],angle=rec["angle_deg"],
                x=x,xyz=xyz,roi=roi,mask=mask,offset=offset,color=color,raw=obs["path"],record=str(path),
                stem_points=int(mask.sum()),is_live_view="fruit_in_world" in rec)


def live_rows(root, fold):
    plan = read(root/"protocol.json")
    require_hashes(plan["inputs"])
    counts,sources,rows = Counter(),fingerprints((root/"protocol.json",)),[]
    for job in plan["jobs"]:
        if job["split"]!=fold:
            continue
        counts["planned"] += len(job["probes"])
        p = root/"attempts"/(job["id"]+".json")
        if not p.is_file():
            raise ValueError(f"Wait for the registered attempt {job['id']} before reading {fold}")
        entry = read(p)
        require_hashes(entry["sources"])
        sources.update(entry["sources"]|fingerprints((p,)))
        if entry["job"]!=job:
            raise ValueError("Acquisition differs from the registered interventions")
        counts["unmeasured"] += len(job["probes"])-len(entry["records"])
        counts["completed_stations"] += entry["code"]==0
        seen = set()
        for name in entry["records"]:
            record = Path(name)
            rec = read(record)
            probe = job["probes"][rec["index"]]
            if rec["index"] in seen or any(rec[k]!=v for k,v in probe.items()):
                raise ValueError("Unexpected or duplicate acquisition")
            seen.add(rec["index"])
            counts[rec["status"]] += 1
            if rec["status"]!="observed":
                continue
            sources[rec["observation"]["path"]] = rec["observation"]["sha256"]
            key = f"{job['id']}:{rec['index']}"
            try:
                row = observation(key,job,record,rec,rec["stem_m"])
            except ValueError as error:
                if str(error) not in ("The measured jaw plane does not cross this stem",
                                      "Stem is not observable across the registered jaw slabs"):
                    raise
                counts["no_intersection"] += 1
                continue
            rows.append(row)
    counts["labeled"] = len(rows)
    counts["visible"] = sum(row["stem_points"]>=24 for row in rows)
    return rows,dict(counts),sources


def archive_rows(root, fold, eligible):
    protocol = read(root/"protocol.json")
    audit = read(root/"audit.json")
    require_hashes(audit["inputs"])
    if set(protocol["groups"][fold])!=set(eligible):
        raise ValueError("Archived labels must respect the current tree split")
    jobs = {j["id"]:j for j in protocol["jobs"]}
    output = []
    for r in audit["rows"]:
        if r["split"]!=fold or r["tree"] not in eligible:
            continue
        p = Path(r["trial"])
        rec = read(p)
        setup = read(p.parents[1]/"setup.json")
        try:
            output.append(observation(f"{root.name}:{r['id']}",jobs[r["station"]],p,rec,setup["stem_m"]))
        except ValueError as error:
            if str(error) not in ("The measured jaw plane does not cross this stem",
                                  "Stem is not observable across the registered jaw slabs"):
                raise
    return output,fingerprints((root/"audit.json",root/"protocol.json"))|audit["inputs"]
