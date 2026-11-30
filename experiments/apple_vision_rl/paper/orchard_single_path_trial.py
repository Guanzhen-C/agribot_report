"""Prepare serial matched re-execution of the known plus-twig station."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from . import orchard_guarded_anchor_schedule as anchors, orchard_guarded_mobile as study
from . import orchard_guarded_validation_scene as scene, orchard_single_terminal_path as no_rank
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_oblique_mobile import METHOD, out_path


REVISION = "guarded_no_rank_terminal_path_v54"
ARMS = ("rank_gate","sole_path")
PAIRS = 2
SEED = 2026112154


def freeze(previous, repeat, out):
    source, report = previous/"protocol.json",previous/"audited/verified.json"
    secondary = repeat/"audited/verified.json"
    cfg,r,s = map(read,(source,report,secondary))
    if cfg["validation_scene"]!=scene.REVISION:
        raise ValueError("Require the original private arm-and-finger validation scene")
    witnesses = []
    paths = [source,report,secondary,Path(__file__),Path(anchors.__file__),Path(no_rank.__file__)]
    for d in (r,s):
        matched = [z for z in d["rows"] if z["job"]["profile"]=="plus" and z["job"]["role"]=="learned"]
        w, = matched
        h = out_path(w["job"])/"harvest.json"
        veto = unique(read(h)["events"],"online_terminal_forecast_insufficient_actions")
        if w["error"]!=no_rank.NO_COMPARISON or not w["handoff"]["stroke"] or not veto or no_rank.sole(veto["records"]) is None:
            raise ValueError("A prior actual stroke did not leave one fully certified path")
        witnesses.append(no_rank.sole(veto["records"])["index"])
        paths.append(h)
    if len(set(witnesses))!=1:
        raise ValueError("The nominated station must reproduce its one-path condition before registration")
    signatures = cfg["inputs"]|r["inputs"]|s["inputs"]|fingerprints(paths)
    require_hashes(signatures)
    template, = [j for j in cfg["jobs"] if j["profile"]=="plus" and j["role"]=="learned"]
    left = Path(template["branch"])
    key = Path(f"tree_{template['tree']:03d}")/METHOD
    names = left/"comparison.json",left/key/"cohort.json",left/key/"trial.json"
    c0,h0,t0 = map(read,names)
    signatures |= fingerprints(names)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    order = sorted(ARMS,key=lambda v:digest(SEED,template["tree"],v))
    for i in range(PAIRS):
        for role in order[::(-1 if i%2 else 1)]:
            ident = f"b{i}_{role}"
            right = out/ident/left.name
            (right/key).mkdir(parents=True)
            c,h,t = right/"comparison.json",right/key/"cohort.json",right/key/"trial.json"
            save(c,c0|dict(inputs=signatures,one_path_revision=REVISION,one_path_arm=role))
            save(h,h0)
            save(t,t0|dict(inputs=t0["inputs"]|fingerprints([c,h])))
            jobs.append(template|dict(id=ident,arm=role,block=i,branch=str(right),inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",cfg|dict(inputs=signatures,jobs=jobs,one_path_revision=REVISION,previously_sole_index=witnesses[0],
         scope="Post-diagnostic paired mobile re-execution on one previously exposed physical plus-twig station. "
               "Only the exact one-path state may use a non-ranked branch. Two new checked frames, timing, native CLOSE, "
               "bilateral contact, correct deposit, and cargo-retained exit are still required. No independent generalization."))


def run(root, ident):
    cfg = read(root/"protocol.json")
    if cfg["one_path_revision"]!=REVISION:
        raise ValueError("Use only the nominated diagnostic comparison")
    j, = [v for v in cfg["jobs"] if v["id"]==ident]
    with ExitStack() as context:
        context.enter_context(scene.private_validation())
        context.enter_context(anchors.install())
        if j["arm"]=="sole_path":
            context.enter_context(no_rank.install())
        study.run(root,ident)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","repeat","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.repeat,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        run(a.root,a.job)
    else:
        from .orchard_single_path_evidence import audit

        audit(a.root,a.output)
