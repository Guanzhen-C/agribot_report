"""Fit a time-priced, view-conditioned offline policy on the shared optical anchor."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from parked_scene import WRIST_FOV
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED
from .orchard_anchor_route_value import PRICE, SEEDS, camera_state, fit, infer
from .orchard_branch_view_design import wrist
from .orchard_cylindrical_center import load_fit
from .orchard_depth_parallax_policy import foreground, predicted_block
from .orchard_fixture_feasibility import SIDES
from .orchard_matched_fixture_audit import AUDIT
from .orchard_matched_fixture_capture import PROFILES
from .orchard_shared_scout import SCHEMA as SCOUT, measured_fixture
from .orchard_stem_evidence_transport import read_camera
from .stem_match_plan import TCP_MATCH_M, TCP_MATCH_RAD, pose_gap
from .terminal_view_capture import compose


SCHEMA = "shared-scout-depth-choice-value-v77"
RANGES_M = (.045,.065,.10)
BUDGET_S = 8.
POLICIES = ("fixed_minus","fixed_plus","roi_projection","wide_projection","one_stage","fitted_q","oracle")


def short_depth(depth, tcp):
    """Backproject a regular sample of the original full-width short-range returns."""
    width = depth.shape[1]
    f = width*.5/math.tan(.5*WRIST_FOV)
    row,col = np.nonzero(np.isfinite(depth[::2,::2])&(depth[::2,::2]>.022)&(depth[::2,::2]<max(RANGES_M)))
    row,col = 2*row,2*col
    d = depth[row,col]
    eye,rot = wrist(tcp)
    points = eye+rot.apply(np.c_[d,d*(width*.5-.5-col)/f,d*(depth.shape[0]*.5-.5-row)/f])
    return [points[d<m] for m in RANGES_M]


def state_actions(frame, terminal, base, aims, planned_s, optics):
    """Only the current sensor and checked candidate geometry enter the choice."""
    _,tcp,depth = read_camera(Path(frame))
    center = np.asarray(compose(base,terminal))
    rotation = Rotation.from_quat(center[3:])
    sample = np.array([[x,y,0.] for x in np.linspace(-.022,.009,13) for y in (-.002,0.,.002)])
    tube = center[:3]+rotation.apply(sample)
    narrow = foreground(depth,tcp,center[:3])
    broad = short_depth(depth,tcp)
    source,_,_,_,_,anchor = camera_state(frame,terminal,base,optics)
    scores = {}
    for role,local in aims.items():
        world = np.asarray(compose(base,local))
        offset = rotation.inv().apply(world[:3]-tcp[:3])
        blockage = [predicted_block(p,tube,world,depth.shape) for p in broad]
        old = predicted_block(narrow,tube,world,depth.shape)
        x = [*blockage,old,*np.abs(offset[:2])/.030,offset[2]/.035,planned_s[role]/BUDGET_S,
             min(source[-1]/8.,1.)]
        scores[role] = dict(features=x,roi=old,wide=blockage,first_anchor_ready=bool(anchor),
                            forecast_s=planned_s[role])
    return scores


def source_context(case, registration, profile, optics, signed):
    identity = dict(tree=case["tree"],split=case["split"],profile=profile,site=case["site"])
    block = case["conditions"][profile]
    opts = block["options"]
    if any(opts[r]["status"]!=OBSERVED for r in SIDES):
        return identity|dict(status="unavailable",qualifiers={r:opts[r]["status"] for r in SIDES},transition={})
    setup = case["actual_setup"]
    term,base = setup["terminal"],setup["base"]
    refs = {r:opts[r]["frames"]["first"]["path"] for r in SIDES}
    selected = registration["role_order"][0]
    path = refs[selected]
    reference = read_camera(Path(path))
    next_view = read_camera(Path(refs[registration["role_order"][1]]))
    d,theta = pose_gap(reference[1],next_view[1])
    if d>TCP_MATCH_M or theta>TCP_MATCH_RAD:
        return identity|dict(status="unmatched_shared_observation",gap_m=d,angle_rad=theta,transition={})
    aimed = {r:opts[r]["goals"][1] for r in SIDES}
    times = {r:opts[r]["plan_s"] for r in SIDES}
    if any(r not in signed for r in refs.values()):
        raise ValueError("The common action must use an original verified observation")
    x = state_actions(path,term,base,aimed,times,optics)
    proved, motion = {},{}
    for r,o in opts.items():
        rec = read(Path(o["source"]))
        first,second,_ = [max(o["frames"][v]["matched_ns"]) for v in ("first","second","terminal")]
        begin = rec["begin_ns"]
        f,s,t = (first-begin)*1e-9,(second-begin)*1e-9,o["elapsed_s"]
        if not 0.<f<s<t<=BUDGET_S:
            raise ValueError("The evidence hierarchy is not causal or not within the original deadline")
        raw = o["frames"]["second"]["path"]
        stage,_,_,_,_,second_ok = camera_state(raw,term,base,optics)
        second_world = read_camera(Path(raw))[1]
        independent = pose_gap(reference[1],second_world)[0]>=MIN_PAIR_M
        permitted = bool(x[r]["first_anchor_ready"] and second_ok and independent)
        if o["useful"] and not permitted:
            raise ValueError("The shared frame does not substantiate the independent anchor assumed by replay")
        phase = [*x[r]["features"],*stage, s/BUDGET_S, (BUDGET_S-s)/BUDGET_S]
        motion[r] = x[r]|dict(first_s=f,second_s=s,elapsed_s=t,second_allowed=permitted,
                              phase_features=phase,useful=o["useful"])
        if profile!="natural":
            natural=case["conditions"]["natural"]["options"][r]
            if natural["status"]==OBSERVED:
                no_wedge = read_camera(Path(natural["frames"]["first"]["path"]))
                image = read_camera(Path(refs[r]))
                if pose_gap(no_wedge[1],image[1])[0]<=TCP_MATCH_M:
                    proved[r]=measured_fixture(no_wedge,image,registration["profiles"][profile])
    return identity|dict(status="available",replay_source=path,first_route=selected,
                         first_frame_gap_mm=d*1000,first_s=motion[selected]["first_s"],
                         fixture_depth_audit=proved,transition=motion)


def continuance(o):
    return float(o["useful"])-PRICE*(o["elapsed_s"]-o["second_s"])


def fit_policy(data,seed):
    flat = [o|dict(tree=r["tree"],selected_first=r["first_s"]) for r in data for o in r["transition"].values()]
    prereq = [o for o in flat if o["second_allowed"]]
    support = sorted({o["tree"] for o in prereq})
    if len(support)<2 or {o["useful"] for o in flat}!={True,False}:
        return None
    nexts={}
    for t in support:
        others = [o for o in prereq if o["tree"]!=t]
        state = fit(others,"phase_features",[continuance(o) for o in others],seed)
        for o in (a for a in prereq if a["tree"]==t):
            nexts[id(o)] = min(max(0.,infer(state,o["phase_features"])),1.)
    direct = [((float(o["useful"])-PRICE*(o["elapsed_s"]-o["second_s"])) if o["second_allowed"] else 0.)
              -PRICE*(o["second_s"]-o["first_s"]) for o in flat]
    target = [nexts.get(id(o),0.)-PRICE*(o["second_s"]-o["first_s"]) for o in flat]
    return dict(one_stage=fit(flat,"features",direct,seed),fitted_q=fit(flat,"features",target,seed),
                confirm=fit(prereq,"phase_features",[continuance(o) for o in prereq],seed))


def score(view,model=None):
    if model is None:
        return 1.-max(view["wide"])-PRICE*view["forecast_s"]
    return infer(model,view["features"])


def choose(current, mode, models=None):
    if mode in ("fixed_minus","fixed_plus"):
        return "aimed_"+mode.split("_",1)[1]
    if mode=="roi_projection":
        scores = {r:1.-a["roi"]-PRICE*a["forecast_s"] for r,a in current.items()}
    elif mode=="wide_projection":
        scores = {r:score(a) for r,a in current.items()}
    elif mode=="oracle":
        scores = {r:(max(0.,continuance(o)) if o["second_allowed"] else 0.)
                  -PRICE*(o["second_s"]-o["first_s"]) for r,o in current.items()}
    else:
        scores = {r:score(o,models[mode]) for r,o in current.items()}
    role = max(scores,key=lambda r:(scores[r],-SIDES.index(r)))
    return role if scores[role]>0 else None


def rollout(row,policy,models=None):
    report = {k:row[k] for k in ("tree","profile","status")}
    current = row["transition"]
    if not current:
        return report|dict(chose=None,success=False,spent_s=None,utility=None)
    side = choose(current,policy,models)
    if side is None:
        spent = row["first_s"]
        return report|dict(chose=None,success=False,spent_s=spent,utility=-PRICE*spent)
    step = current[side]
    go = step["second_allowed"]
    if policy=="fitted_q":
        go = go and infer(models["confirm"],step["phase_features"])>0.
    if policy=="oracle":
        go = go and continuance(step)>0.
    spent = step["elapsed_s" if go else "second_s"]
    good = bool(go and step["useful"])
    return report|dict(chose=side,went_terminal=bool(go),success=good,spent_s=spent,
                       utility=float(good)-PRICE*spent)


def evaluate(rows,policy,model=None):
    detail = [rollout(r,policy,model) for r in rows]
    values = [p["utility"] for p in detail if p["utility"] is not None]
    return dict(enrolled=len(detail),eligible=len(values),useful=sum(p["success"] for p in detail),
                mean_utility=float(np.mean(values)) if values else None,rows=detail)


def freeze(source, audit, root):
    cfg, verified = read(source/"protocol.json"), read(audit)
    if cfg.get("scout_schema")!=SCOUT or verified["schema"]!=AUDIT:
        raise ValueError("Work from the measured shared-anchor bank")
    s = cfg["inputs"]|verified["inputs"]|fingerprints([source/"protocol.json",audit,Path(__file__)])
    require_hashes(s)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,source=str(source/"protocol.json"),audit=str(audit),
         optics=cfg["optics"],inputs=s,seeds=SEEDS,optical_ranges_m=RANGES_M,remaining_reward_price=PRICE,
         scope="Only actual shared-view RGB-D, planned candidate geometry, and later causally observed second view. "
               "Comparison of learned stopping and continuation vs fixed choices and geometric depth, no actuation."))


def train(root):
    p = root/"protocol.json"
    cfg = read(p)
    if cfg["schema"]!=SCHEMA:
        raise ValueError("The learning experiment is not registered")
    signed = cfg["inputs"]|fingerprints([p])
    require_hashes(signed)
    torch.set_num_threads(2)
    book = {j["job"]["tree"]:j for j in read(Path(cfg["source"]))["jobs"]}
    optics = load_fit(Path(cfg["optics"]))
    tested = [source_context(c,book[c["tree"]],profile,optics,signed)
              for c in read(Path(cfg["audit"]))["cases"] for profile in PROFILES]
    train = [r for r in tested if r["split"]=="train" and r["status"]=="available"]
    test=[r for r in tested if r["split"]=="test"]
    groups = {"controlled":[r for r in test if r["profile"]!="natural"],
              "natural":[r for r in test if r["profile"]=="natural"]}
    controls = {n:{k:evaluate(v,n) for k,v in groups.items()} for n in POLICIES
                if n not in ("one_stage","fitted_q")}
    choices=[]
    for seed in SEEDS:
        models=fit_policy(train,seed)
        if models is None:
            continue
        weights={}
        for name,(head,mean,sd) in models.items():
            file=root/f"{name}_{seed}.npz"
            np.savez_compressed(file,mean=mean,sd=sd,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
            weights[name]=str(file)
            signed |= fingerprints([file])
        choices.append(dict(seed=seed,weights=weights,metrics={n:{k:evaluate(v,n,models) for k,v in groups.items()}
                            for n in ("one_stage","fitted_q")}))
    trans=root/"causal_training.json"
    save(trans,dict(inputs=signed,training=train,all_measured=tested))
    signed |= fingerprints([trans])
    count=Counter(r["status"] for r in tested)
    save(root/"scores.json",dict(schema=SCHEMA,inputs=signed,counts=count,controls=controls,model=choices,
         training_contexts=len(train),training_trees=sorted({r["tree"] for r in train}),
         scope="True acquired three-exposure paths used in causal replay. No actual episode was controlled by these "
               "checkpoints and neither optical estimation nor useful view selection claims physical contact or harvest."))
    print(json.dumps(dict(contexts=count,training=len(train),
         baselines={k:v["controlled"]["useful"] for k,v in controls.items()},
         fitted=[{k:v["controlled"]["useful"] for k,v in r["metrics"].items()} for r in choices])),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","train"))
    for k in ("root","scout","audit"):
        parser.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    o=parser.parse_args()
    if o.command=="freeze":
        freeze(o.scout,o.audit,o.root)
    else:
        train(o.root)
