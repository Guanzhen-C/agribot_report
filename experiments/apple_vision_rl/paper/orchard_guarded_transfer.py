"""Lock new-to-model mobile parks without selecting from new harvest outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import orchard_guarded_mobile as study, orchard_guarded_validation_scene as scene
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_clearance_policy_pair import compile_case
from .orchard_oblique_mobile import METHOD
from .orchard_phase_mobile_challenge import nominate


SCHEMA = "locked-guarded-depth-transfer-v1"
SEED = 2026112153
LAYOUTS = ("central_leader","open_v")


def freeze(held,reserve,split,checkpoint,center,optics,weights,out):
    q,m = read(split),read(checkpoint)
    if read(Path(m["protocol"]))["split"]!=str(split) or m["thresholds"]["line"] is None:
        raise ValueError("Require the exact prior trained-and-calibrated model and roster")
    excluded = set(sum(q["partitions"].values(),[]))
    g = read(reserve)
    margin = {r["park"]:r for r in g["rows"]}
    lock = held/"locked_targets.json"
    signed = q["inputs"]|m["inputs"]|g["inputs"]|read(lock)["inputs"]|fingerprints(
         [Path(__file__),Path(study.__file__),Path(scene.__file__),Path(study.__file__).with_name("orchard_guarded_handoff.py"),
          reserve,split,checkpoint,center,optics,weights,lock])
    rows,proofs = [],{}
    for layout in LAYOUTS:
        home = held/layout/"evaluation"
        reg,status = home/"nominations.json",home/"verified.json"
        roster,observed = read(reg),read(status)
        signed |= roster["inputs"]|observed["inputs"]|fingerprints([reg,status])
        pin = nominate(observed,roster,margin,excluded,layout)
        # Distinguish V51 exposure from mobile exposure by earlier independent algorithms.
        for entry in pin:
            if entry["tree"] in excluded:
                entry["status"] = "previous_v51_enrollment"
        rows.extend(pin)
        proofs[layout] = status,observed,roster
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for row in sorted([r for r in rows if r["status"]=="enrolled"],key=lambda r:digest(SEED,r["tree"])):
        t = row["tree"]
        status,summary,design = proofs[row["layout"]]
        base, = compile_case(out,held,row,status,summary,signed,center,optics,weights,(METHOD,))
        prior = Path(base["branch"])
        suffix = Path(f"tree_{t:03d}")/METHOD
        locks = prior/"comparison.json",prior/suffix/"cohort.json",prior/suffix/"trial.json"
        c,h,plan = map(read,locks)
        trial, = plan["trials"]
        g = Path(trial["guard"])
        guard = read(g)
        route,centre = Path(guard["screening"]),Path(guard["centering"])
        native_plan = Path(read(centre)["plan"])
        argv = read(native_plan)["routes"]["left"]["argv"]
        adapter = str(Path(argv[argv.index("--adapter")+1]).resolve())
        routes, = read(route)["rows"]
        if routes["park"]!=trial["park"] or "--parked-only" in argv or "--record-contacts" not in argv:
            raise ValueError("Audited reserve park and loaded mobile route no longer match")
        target = out/f"tree_{t:05d}"/"guarded"
        selected = signed|c["inputs"]|plan["inputs"]|fingerprints([*locks,g,route,centre,native_plan,Path(adapter)])
        scope = ("Prospective new-to-V51 model tree and new parked geometry. Controlled branches; "
                 "unchanged route estate, VLA and contact procedures. No claim about natural occlusion prevalence.")
        runs = []
        order = sorted(study.ROLES,key=lambda k:digest(SEED,t,k))
        for i,profile in enumerate(("minus","plus")):
            for role in order[::(-1 if i else 1)]:
                ident = f"{profile}_{role}"
                branch = target/ident/"fresh_front"
                (branch/suffix).mkdir(parents=True)
                p,co,f = branch/"comparison.json",branch/suffix/"cohort.json",branch/suffix/"trial.json"
                save(p,c|dict(inputs=selected,guarded_profile=profile,guarded_role=role,guarded_schema=study.SCHEMA))
                save(co,h)
                save(f,plan|dict(inputs=plan["inputs"]|selected|fingerprints([p,co])))
                runs.append(dict(id=ident,tree=t,profile=profile,role=role,branch=str(branch),site=trial["site"],
                                 catalogue=design["catalogue"],inputs=fingerprints([p,co,f])))
        path = target/"protocol.json"
        save(path,dict(schema=study.SCHEMA,validation_scene=scene.REVISION,adapter=adapter,park=trial["park"],
             inputs=selected,route=str(route),model=str(checkpoint),jobs=runs,scope=scope))
        jobs.append(dict(tree=t,park_id=row["chosen"]["park"],layout=row["layout"],protocol=str(path),inputs=fingerprints([path])))
    save(out/"registry.json",dict(schema=SCHEMA,inputs=signed,seed=SEED,rows=rows,eligible=jobs,
         scope="Rejected parks are retained. The shortlist is independent of the guarded controller's test outcomes."))
    print(json.dumps(dict(status=Counter(r["status"] for r in rows),jobs=jobs)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("held","reserve","split","checkpoint","center","optics","weights","output"):
        p.add_argument("--"+a,required=True,type=lambda s:Path(s).resolve())
    v = p.parse_args()
    freeze(v.held,v.reserve,v.split,v.checkpoint,v.center,v.optics,v.weights,v.output)
