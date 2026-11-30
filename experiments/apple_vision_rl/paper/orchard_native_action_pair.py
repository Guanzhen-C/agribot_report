"""Acquire both physical outcomes in the same registered native candidate menu."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_anchor_archive_trial as archive
from . import orchard_measured_stop_native as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import comparable
from .stem_transport_data import rgbd


SCHEMA = "paired-native-candidate-outcomes-v102"
PARKS = ("t53010_001", "t63009_003")
ASSIGNMENTS = ((PARKS[0],0),(PARKS[0],1),(PARKS[1],1),(PARKS[1],0))
ROLE = "learned_contact"


def freeze(mobile, timing, out):
    from . import approach_trial

    source, proof, roster = mobile/"verified.json", timing/"verified.json", mobile/"roster.json"
    a,b,p = map(read,(source,proof,roster))
    if (p.get("development") != native.SCHEMA or a["pending"] or b["schema"] != archive.SCHEMA or b["pending"] or
            len(b["rows"]) != 8 or not any(r["full"] and r["mode"] == "stored" for r in b["rows"])):
        raise ValueError("Require both complete original developments and a live validation of the lossless recorder")
    signed = a["inputs"] | b["inputs"] | p["inputs"] | fingerprints([
        source, proof, roster, Path(__file__), Path(archive.__file__), Path(approach_trial.__file__),
    ])
    configs = {}
    for tag in PARKS:
        row, = (r for r in p["cases"] if r["park_id"] == tag and r["policy"] == ROLE)
        path = mobile/row["id"]/"protocol.json"
        cfg = read(path)
        if cfg["case"] != row or cfg["bias_m"] != 0. or tuple(cfg["trim_menu_m"]) != native.reference.MENU_M:
            raise ValueError("No changes to the nominal geometry or action menu")
        configs[tag] = path,cfg
        signed |= cfg["inputs"] | fingerprints([path])
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    cases, files = [], []
    for tag,action in ASSIGNMENTS:
        src,cfg = configs[tag]
        row = cfg["case"] | dict(id=f"{tag}_option_{action}", assigned_action=action, action_protocol=SCHEMA,
                                 assigned_trim_m=cfg["trim_menu_m"][action], source=str(src))
        file = out/row["id"]/"protocol.json"
        file.parent.mkdir()
        save(file,cfg|dict(case=row,inputs=signed))
        cases.append(row)
        files.append(file)
    save(out/"roster.json",dict(schema=native.reference.SCHEMA,development=native.SCHEMA,intervention=SCHEMA,
         cases=cases,inputs=signed|fingerprints(files),parks={tag:p["parks"][tag] for tag in PARKS},
         methods=[ROLE],scope="Counterbalanced native outcome acquisition, not evaluation of the learned policy. "
         "Both trims are assigned prospectively, never substituted for a blocked path or a missing native vote. "
         "Use the exact original timing, full collision checks, perception and contact confirmation."))
    print(json.dumps(dict(cases=[r["id"] for r in cases])),flush=True)


def assigned_rank(original):
    def rank(p,frames,nominal,base,optics,fitted):
        row = p["case"]
        if row.get("action_protocol") != SCHEMA or (row["park_id"],row["assigned_action"]) not in ASSIGNMENTS:
            raise ValueError("Forced data collection is only permitted for registered runs")
        candidates, choice = original(p,frames,nominal,base,optics,fitted)
        i = row["assigned_action"]
        if len(candidates)!=2 or candidates[i]["trim_m"] != row["assigned_trim_m"]:
            raise ValueError("Both candidate geometries must remain exactly those in the registered menu")
        return candidates, i if choice is not None else None
    return rank


def worker(case):
    from . import approach_trial

    cfg = read(case/"protocol.json")
    row = cfg["case"]
    if (row["id"] != case.name or row.get("action_protocol") != SCHEMA or cfg["policy"] != ROLE or
            (row["park_id"],row["assigned_action"]) not in ASSIGNMENTS):
        raise ValueError("Run one private matched-outcome assignment")
    require_hashes(cfg["inputs"])
    live = native.reference.live
    with (patch.object(approach_trial,"snapshot",archive.timed_snapshot(approach_trial.snapshot,case/"trial","stored")),
          patch.object(live,"rank",assigned_rank(live.rank))):
        native.worker(case)


def audit(root, prefix):
    live = native.reference.live
    protocol = root/"roster.json"
    p = read(protocol)
    if p.get("intervention") != SCHEMA or [(r["park_id"],r["assigned_action"]) for r in p["cases"]] != list(ASSIGNMENTS):
        raise ValueError("Use the complete signed candidate-assignment course")
    source = root/f"{prefix}_native.json"
    with patch.object(live,"rank",assigned_rank(live.rank)):
        native.reference.audit(root,source)
    n = read(source)
    signed = n["inputs"] | fingerprints([source,protocol,Path(__file__)])
    groups = defaultdict(list)
    for r in n["rows"]:
        case = root/r["id"]
        trial = Path(r["run"])
        h = trial/"harvest.json"
        events = read(h)["events"] if h.is_file() else []
        anchors = archive.raw_receipts(trial,events,"stored")
        budgets = archive.budget_receipts(events)
        physical = r.get("physical")
        rec = dict(id=r["id"],action=r["assigned_action"],trim_mm=1000*r["assigned_trim_m"],
                   stage=r["decision_stage"],shown_shadow={},optical=r.get("optical"),
                   contact=r["contact"],full=r["full"],model=r.get("model"),error=r["error"],
                   pad_reports=r.get("bilateral"), measured_pad_error_mm=1000*physical["relative_error_m"] if physical else None,
                   before=[],basket_m=r["mobility"]["mobile_with_cargo"]["travel_m"] if r["full"] else None)
        d = r.get("decision")
        if d and d["choice"] is not None:
            if d["choice"] != r["assigned_action"] or len(anchors) < 2 or len(budgets) != 4:
                raise ValueError("Execution altered or did not check its assigned terminal candidate")
            q = read(case/"protocol.json")
            cfg = read(Path(q["stationary"]))
            fitted = live.weights(q)
            optic = live.load_fit(Path(cfg["calibration"]))
            frames = [rgbd(Path(k)) for k in d["frames"]]
            rec["before"] = [{k:f[k] for k in ("path","tcp","base","stamp")} for f in frames]
            for mode in live.POLICIES:
                candidates, i = live.rank(q|dict(policy=mode),frames,d["nominal"],d["base"],optic,fitted)
                rec["shown_shadow"][mode] = dict(option=i,scores=[c.get("score") for c in candidates])
        groups[r["park_id"]].append(rec)
    pairs = []
    for tag, rows in groups.items():
        matched = len(rows)==2 and {r["action"] for r in rows} == {0,1} and rows[0]["model"] == rows[1]["model"]
        matched = matched and all(len(r["before"])==2 for r in rows) and all(
            comparable(a["tcp"],a["base"],b["tcp"],b["base"]) for a,b in zip(rows[0]["before"],rows[1]["before"],strict=True))
        eligible = matched and all(r["optical"] is True and r["contact"] is not None for r in rows)
        contrast = eligible and rows[0]["contact"] != rows[1]["contact"]
        pairs.append(dict(park=tag,rows=rows,matched=matched,both_contacts_observed=eligible,contact_contrast=contrast))
    require_hashes(signed)
    save(root/f"{prefix}.json",dict(schema=SCHEMA,inputs=signed,pairs=pairs,pending=n["pending"],
         scope="Counterbalanced physical supervision from separately executed candidates, not a learned success "
         "rate. Keep pre-close vetoes and distinguish them from actuated non-contact outcomes."))
    print(json.dumps([dict(park=p["park"],matched=p["matched"],contrasted=p["contact_contrast"],
                           rows=[[r["action"],r["contact"],r["full"],r["error"]] for r in p["rows"]]) for p in pairs]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker","audit"))
    for k in ("root","mobile","timing"):
        parser.add_argument("--"+k,type=lambda v:Path(v).resolve(),required=k=="root")
    parser.add_argument("--limit",type=int,default=2)
    parser.add_argument("--audit-name",default="verified")
    args = parser.parse_args()
    if args.command == "freeze":
        if args.mobile is None or args.timing is None:
            parser.error("Both the locked development runs and the native archive experiment are required")
        freeze(args.mobile,args.timing,args.root)
    elif args.command == "record":
        with patch.object(native.reference.tolerance.cross,"__spec__",__spec__):
            native.reference.tolerance.cross.record(args.root,args.limit)
    elif args.command == "audit":
        audit(args.root,args.audit_name)
    else:
        worker(args.root)
