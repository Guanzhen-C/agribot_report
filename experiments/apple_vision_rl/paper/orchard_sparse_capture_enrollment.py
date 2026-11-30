"""Register new native drive starts and qualify the resulting measured stop for acquisition."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

from . import orchard_contact_confirmation as reference
from . import orchard_measured_park_screen as measured
from . import orchard_solver_transfer as transfer
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE, LAYOUTS


ENROLLMENT = "route-blind-new-mobile-pregrasp-inputs-v100"
PER_LAYOUT = 3


def nominations(prior, excluded):
    order = []
    for layout in LAYOUTS:
        pool = sorted((r for r in prior if r["layout"] == layout and r["tree"] not in excluded and
                       not r["route_vetoes"]), key=lambda r: (r["terrain_demand_rad"],r["nomination_order"],r["park_id"]))
        sites = {}
        for row in pool:
            sites.setdefault(row["tree"],row)
        group = list(sites.values())[:PER_LAYOUT]
        if len(group) != PER_LAYOUT:
            raise ValueError("Need preregistered route candidates from three new trees per layout")
        order.append(group)
    return [r for group in zip_longest(*order) for r in group if r is not None]


def freeze(old, reserved, root):
    original = old/"roster.json"
    p = read(original)
    q = read(reserved)
    proposals = old.parent/"proposals/admission_proposals.json"
    registered = read(proposals)
    signature = p["inputs"] | registered["inputs"] | fingerprints([original, reserved, proposals, Path(__file__)])
    require_hashes(signature)
    if p["schema"] != transfer.SCHEMA or q["schema"] != reference.SCHEMA:
        raise ValueError("Use the original scene and route geometry with the locked holdout kept separate")
    excluded = {r["tree"] for r in p["cases"]} | {r["tree"] for r in q["parks"].values()}
    selected = nominations(p["screened"],excluded)
    prior = next(r for r in p["cases"] if r["iterations"] == transfer.LOW)
    prior_file = old/prior["id"]/"protocol.json"
    template = read(prior_file)
    seed = Path(template["stationary"])
    signed = signature | template["inputs"] | fingerprints([prior_file,seed])
    n = read(seed)
    routes = {}
    for file in map(Path,registered["nominations"]):
        layout = read(Path(read(file)["catalogue"]))["layout"]
        cfg, grid, stations, catalogue, hashes = reference.load_layout(dict(checks={layout:str(file.parent)}),layout)
        signed |= hashes | fingerprints([file, catalogue])
        for r in selected:
            if r["layout"] != layout:
                continue
            tree, site, station = stations[r["park_id"]]
            paths, vetoes = reference.route(station,cfg,grid)
            if (tree,site) != (r["tree"],r["site"]) or r["park"] != station["park"] or vetoes:
                raise ValueError("A newly nominated route differs from its original geometry and certificates")
            routes[r["park_id"]] = (cfg|dict(paths=paths,park=r["park"]), str(catalogue), str(file))
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    cases, files = [], []
    for row in selected:
        tag, layout = row["park_id"],row["layout"]
        ident = f"{layout}_{tag}_1_{transfer.LOW}"
        case = root/ident
        case.mkdir()
        params, cat, _ = routes[tag]
        assigned = dict(id=ident, layout=layout, park_id=tag, tree=row["tree"],site=row["site"],
                        iterations=transfer.LOW,repeat=1,mode="legacy")
        local, protocol = case/"native.json", case/"protocol.json"
        job = n["job"]|dict(tree=row["tree"],site=row["site"],id=tag,park=row["park"],split="test")
        save(local,n|dict(inputs=signed,job=job,catalogue=cat,physical_profiles={"natural":{"twig":False}}))
        save(protocol,template|params|dict(inputs=signed|fingerprints([local]),stationary=str(local),assignment=assigned))
        cases.append(assigned)
        files.extend((local,protocol))
    scope = "Precommitted new development trees. Select once by originally computed terrain demand, not any measured " \
            "drive, VLA or contact outcome. One original 50-iteration drive per tree. Keep all failures."
    save(root/"roster.json",dict(schema=transfer.SCHEMA,enrollment=ENROLLMENT,cases=cases,selected=selected,
         inputs=signed|fingerprints(files),scope=scope,original=str(original),nominations=registered["nominations"]))
    print(json.dumps(dict(cases=[r["id"] for r in cases],source=str(original))),flush=True)


def qualify(locks, audit, out):
    roster = locks/"roster.json"
    p, a = read(roster),read(audit)
    if p["enrollment"] != ENROLLMENT or a["schema"] != transfer.SCHEMA or a["pending"]:
        raise ValueError("Complete and audit every locked 50-iteration drive before selection")
    signed = p["inputs"] | a["inputs"] | fingerprints([roster,audit,Path(__file__)])
    require_hashes(signed)
    if [{k:r[k] for k in job} for r,job in zip(a["rows"],p["cases"],strict=True)] != p["cases"]:
        raise ValueError("The mobile driving evidence does not cover every assigned route")
    ready = {}
    for row in a["rows"]:
        if not row["passed"]:
            continue
        pose, hashes = measured.base_at_end(locks/row["id"]/"trial",row)
        ready[row["park_id"]] = (pose,row)
        signed |= hashes
    out.mkdir(parents=True,exist_ok=False)
    active = {}
    for path in map(Path,p["nominations"]):
        old = read(path)
        layout = read(Path(old["catalogue"]))["layout"]
        rows = []
        for row in old["rows"]:
            ok = sorted(set(row["parks"]) & set(ready))
            if not ok:
                continue
            stations = {}
            for tag in ok:
                pose, src = ready[tag]
                if (src["tree"],src["site"],src["layout"]) != (row["tree"],row["site"],layout):
                    raise ValueError("A measured stop does not belong to this catalogue entry")
                stations[tag] = row["parks"][tag] | dict(base=pose,bases=[pose])
                active[tag] = dict(layout=layout,tree=row["tree"],site=row["site"],poses=[pose])
            rows.append(row|dict(parks=stations,selected={q:ok if q == FIXED_RULE else [] for q in old["policies"]}))
        if rows:
            target = out/layout
            target.mkdir()
            file = target/"nominations.json"
            save(file,old|dict(rows=rows,inputs=signed|old["inputs"],
                scope="Admission at one independently measured, proven 50-iteration rest pose per tree. "
                      "Robust pair here means an exact common direction pair at that one pose, not across repetitions."))
            signed |= fingerprints([file])
    if set(active) != set(ready):
        raise ValueError("An independently observed stop was lost from the input roster")
    save(out/"protocol.json",dict(schema=measured.SCHEMA,enrollment=ENROLLMENT,parks=active,inputs=signed,
         drive_audit=str(audit),failed=[r["id"] for r in a["rows"] if not r["passed"]]))
    print(json.dumps(dict(qualified_drive=len(ready),planned=len(a["rows"]))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","qualify"))
    for key in ("root","prior","protected","drive-audit","output"):
        p.add_argument("--"+key,required=key=="root",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze" and a.prior and a.protected:
        freeze(a.prior,a.protected,a.root)
    elif a.command == "qualify" and a.drive_audit and a.output:
        qualify(a.root,a.drive_audit,a.output)
    else:
        p.error("Provide the old route lock and protected roster, or the sealed drive audit and new qualification folder")
