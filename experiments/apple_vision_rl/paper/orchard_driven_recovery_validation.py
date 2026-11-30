"""Audit a true phase-triggered two-leg task on a previously demonstrated park."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from . import orchard_oblique_mobile_challenge as trial
from . import orchard_phase_mobile_challenge as approach
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_branch_view_evidence import VERIFIED
from .orchard_factorized_schedule import FACTORS, SCHEMA as FACTOR_SCHEMA
from .orchard_oblique_mobile import METHOD, SCHEDULE


DISPLACEMENT_M = .029
ROLES = ("native","retreat")
BLOCKS = (0,1)
STUDY = "driven-controlled-29mm-native-recovery"


def freeze(template, driven_evidence, parked, out):
    target_runs = read(driven_evidence)
    prior = read(template)
    stopped = read(parked)
    tree,site = prior["tree"],prior["site"]
    if (stopped["schema"]!=VERIFIED or not any(r["tree"]==tree and r["site"]==site and r["full_task"]
                                              for r in target_runs["rows"])):
        raise ValueError("Need same-park physical travel, pickup and egress already on file")
    stress = [r for r in stopped["rows"] if r["tree"]==tree and r["site"]==site and
              r["context"]["advance_m"]==DISPLACEMENT_M and r["trigger"] and r["outcomes"].get("retreat")]
    if len(stress)<2 or not any(r["profile"]=="clear" for r in stress):
        raise ValueError("The bounded checked approach must have a repeatably observed native recovery")
    source, = [v for v in prior["runs"] if v["role"]=="top_score"]
    old = Path(source["branch"])
    suffix = Path(f"tree_{tree:03d}")/METHOD
    paths = old/"comparison.json",old/suffix/"cohort.json",old/suffix/"trial.json"
    compare,cohort,plan = map(read,paths)
    case, = plan["trials"]
    if (case["tree"],case["site"],compare["reacquisition_mode"],old.name)!=(tree,site,"fresh_front","fresh_front"):
        raise ValueError("The native mobile template must keep the matched park, site, and sensing")
    guard = Path(case["guard"])
    centering = Path(read(guard)["centering"])
    routes = Path(read(guard)["screening"])
    route, = read(routes)["rows"]
    plan_path = Path(read(centering)["plan"])
    cli = read(plan_path)["routes"]["left"]["argv"]
    adapter = str(Path(cli[cli.index("--adapter")+1]).resolve())
    if route["park"]!=case["park"] or "--parked-only" in cli or "--record-contacts" not in cli:
        raise ValueError("Keep the registered actual-drive route and original contact logging")
    signed = (prior["inputs"]|source["inputs"]|stopped["inputs"]|target_runs["inputs"]|
              compare["inputs"]|plan["inputs"]|fingerprints([Path(__file__),Path(trial.__file__),
              Path(approach.__file__),template,parked,driven_evidence,*paths,guard,centering,routes,plan_path,Path(adapter)]))
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    roles = sorted(ROLES,key=lambda r:digest(2026112150,tree,"whole-depth-stress",r))
    for block in BLOCKS:
        for role in roles[::(-1 if block else 1)]:
            ident = f"b{block}_{role}"
            where = out/ident/old.name
            leaf = where/suffix
            leaf.mkdir(parents=True)
            new = where/"comparison.json"
            save(new,compare|dict(inputs=signed,controlled=trial.SCHEMA,role=role,view_challenge_m=DISPLACEMENT_M,
                 factor_schema=FACTOR_SCHEMA,factor_role=SCHEDULE,factor_flags=list(FACTORS[SCHEDULE])))
            c,t = leaf/"cohort.json",leaf/"trial.json"
            save(c,cohort)
            save(t,plan|dict(inputs=plan["inputs"]|fingerprints([new,c])))
            jobs.append(dict(id=ident,role=role,block=block,tree=tree,site=site,
                         branch=str(where),inputs=fingerprints([new,c,t])))
    save(out/"protocol.json",dict(schema=trial.SCHEMA,extension=STUDY,tree=tree,site=site,park=case["park"],
         adapter=adapter,route_file=str(routes),shared_displacement_m=DISPLACEMENT_M,inputs=signed,jobs=jobs,
         scope="Previously observed same-tree controlled physical displacement. Original scores, optical expiry "
               "and contact/egress limits unchanged. No occluder, no independent tree or learned-policy claim."))
    print(json.dumps(dict(tree=tree,challenge_m=DISPLACEMENT_M,roles=[j["id"] for j in jobs])),flush=True)


@contextmanager
def matched_displacement():
    # Reuse, rather than change, the previously hashed launch and independent evidence.
    saved = trial.CLOSER_M,approach.CLOSER_M,trial.__spec__
    trial.CLOSER_M,approach.CLOSER_M,trial.__spec__ = DISPLACEMENT_M,DISPLACEMENT_M,__spec__
    try:
        yield
    finally:
        trial.CLOSER_M,approach.CLOSER_M,trial.__spec__ = saved


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for k in ("root","template","driven-evidence","parked","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and all((a.template,a.driven_evidence,a.parked)):
        freeze(a.template,a.driven_evidence,a.parked,a.root)
    elif read(a.root/"protocol.json")["extension"]==STUDY:
        with matched_displacement():
            if a.action=="batch":
                trial.batch(a.root)
            elif a.action=="run" and a.job:
                trial.run(a.root,a.job)
            elif a.action=="audit" and a.output:
                trial.audit(a.root,a.output)
            else:
                p.error("Supply the production-independent registered episode")
