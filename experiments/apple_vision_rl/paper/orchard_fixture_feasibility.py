"""Register optically contrasting twig placements that keep both wrist paths legal."""

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import VERIFIED
from .orchard_anchor_route_bank import SCHEMA as ROUTE_SCHEMA
from .orchard_branch_view_design import cylinder_hits, rotation, stem_rays, wrist
from .terminal_view_capture import compose
from .wood_visibility import WoodVisibility


SCHEMA = "swept-state-matched-branch-feasibility-v73"
SIDES = ("aimed_minus","aimed_plus")
STAGES = ("first","second","terminal")
RADIUS_M = (.0017,.0026,.0033)
LENGTH_M = (.018,.028)
MIN_BLOCKED = .25
MAX_OTHER = .10
MIN_CLEAR = .30
JOINT_STEP_RAD = .035
MAX_PER_SHAPE = 7
FIXTURE_ID = "registered_thin_twig"


def segment_distance(points, centers, axes, half):
    delta = np.asarray(points)[None,:,:]-centers[:,None,:]
    projection = (delta*axes[:,None,:]).sum(axis=2)
    nearest = np.clip(projection,-half[:,None],half[:,None])
    return np.linalg.norm(delta-nearest[:,:,None]*axes[:,None,:],axis=2)


def score_fixture(blocked, side):
    other = 1-side
    hide = blocked[:,side,:2].max(axis=1)
    spare = np.maximum(blocked[:,other,:2].max(axis=1),blocked[:,:,2].max(axis=1))
    return hide-spare,(hide>=MIN_BLOCKED)&(spare<=MAX_OTHER)


def shape_key(r, length):
    return f"{round(r*1e6):04d}_{round(length*1000):02d}"


def optically_distinct(poses, stem_pose, stem_m, wood):
    rot = Rotation.from_quat(stem_pose[3:])
    points = stem_rays(stem_pose[:3],rot,stem_m)
    socket = np.asarray(stem_pose[:3])
    fruit = socket+rot.apply([0.,0.,-.032])
    grasp_surface = np.r_[points,socket[None,:],
                         socket+rot.apply(np.c_[np.zeros((9,2)),np.linspace(0.,stem_m,9)])]
    cams = [[wrist(np.asarray(p)) for p in values] for values in poses]
    clear = np.array([[~wood.occluded(eye,points) for eye,_ in row] for row in cams])
    fraction = clear.mean(axis=2)
    result = {name:[] for name in SIDES}
    if fraction[:,:2].min()<MIN_CLEAR:
        return fraction.tolist(),result

    grid = np.array(list(itertools.product((.18,.24,.30,.38,.46,.55,.64,.73,.81),
                    (0.,-.003,.003,-.006,.006),(0.,-.003,.003,-.006,.006),
                    np.linspace(0.,np.pi,6,endpoint=False),RADIUS_M,LENGTH_M)))
    t,du,dv,angle,r,length = grid.T
    half = length*.5
    for side,name in enumerate(SIDES):
        options = []
        for source,(eye,look) in enumerate(cams[side][:2]):
            mid = points.mean(axis=0)
            centers = eye+t[:,None]*(mid-eye)+look.apply(np.c_[np.zeros(t.size),du,dv])
            axes = look.apply(np.c_[np.zeros(angle.size),np.cos(angle),np.sin(angle)])
            gap = segment_distance(grasp_surface,centers,axes,half).min(axis=1)-r
            fruit_gap = segment_distance(fruit[None,:],centers,axes,half)[:,0]-r-.035
            ok = (gap>=.003)&(fruit_gap>=.003)
            center,axis,rad,long,h,g = (a[ok] for a in (centers,axes,r,length,half,gap))
            if not len(center):
                continue
            blockage = np.stack([
                np.stack([(cylinder_hits(eye,points,center,axis,rad,h)&clear[i,j]).mean(axis=1)
                          for j,(eye,_) in enumerate(row)],axis=1) for i,row in enumerate(cams)],axis=1)
            contrast,good = score_fixture(blockage,side)
            for i in np.flatnonzero(good):
                options.append((float(contrast[i]),float(g[i]),source,int(i),center[i],axis[i],rad[i],
                                long[i],blockage[i]))
        groups = {}
        for score,gap,source,_,center,axis,rad,long,blocked in sorted(
                options,key=lambda item:(-item[0],-item[1],item[2],item[3])):
            key = shape_key(rad,long)
            old = groups.setdefault(key,[])
            if len(old)>=MAX_PER_SHAPE or any(
                    np.linalg.norm(center-other[0])<.003 and abs(np.dot(axis,other[1]))>.95 for other in old):
                continue
            old.append((center,axis))
            result[name].append(dict(shape=key,id=f"{name}_{len(result[name]):02d}",source=STAGES[source],
                 pose=[*center,*rotation(axis.copy()).as_quat()],radius_m=float(rad),length_m=float(long),
                 predicted_added=blocked.tolist(),contrast=score,stem_sample_clearance_m=gap))
    return fraction.tolist(),result


def frame_pose(path):
    with np.load(path,allow_pickle=False) as f:
        return ([*f["tcp_in_base"]],[*f["base_in_world"]]),f["joint_names"].tolist(),f["joints"].tolist()


def trajectory_samples(legs, names, initial):
    """Finite validity sampling, including midpoints. It is not continuous collision detection."""
    ends, inside = [list(initial)],[]
    for leg in legs:
        if leg is None:
            continue
        idx = [names.index(n) for n in leg["joints"]]
        q = np.asarray(initial,dtype=float)
        qs = []
        for pt in leg["points"]:
            now = q.copy()
            now[idx] = pt["q"]
            if qs:
                old = qs[-1]
                n = max(2,math.ceil(float(np.max(np.abs(now-old)))/JOINT_STEP_RAD))
                inside.extend((old+i/n*(now-old)).tolist() for i in range(1,n))
            qs.append(now)
        ends.extend((qs[0].tolist(),qs[-1].tolist()))
        inside.extend(x.tolist() for x in qs[1:-1])
    return ends+inside


def register(bank, verified, root):
    prior,obs = read(bank/"protocol.json"),read(verified)
    if prior["schema"]!=ROUTE_SCHEMA or obs["schema"]!=VERIFIED:
        raise ValueError("Use the original observational development trials")
    if any(j["tree"] in prior["excluded"] for j in prior["jobs"]):
        raise ValueError("Reserved trees cannot enter the fixture search")
    cat_path = Path(prior["catalogue"])
    cat = read(cat_path)
    wood_path = Path(cat["wood_cache"])
    data = read(wood_path)
    mesh = WoodVisibility(np.asarray(data["vertices_in_world"])[np.asarray(data["triangles"])])
    signed = prior["inputs"]|obs["inputs"]|cat["fingerprints"]|fingerprints(
        [bank/"protocol.json",verified,cat_path,wood_path,Path(__file__),
         Path(__file__).with_name("chain_oracle.py")])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    jobs=[]
    for job in prior["jobs"]:
        station = bank/job["id"]
        natural = station/"natural"
        files = [natural/name/"option.json" for name in SIDES]
        row = dict(job=job,source=str(natural),state="missing_complete_open_paths",candidates={})
        jobs.append(row)
        if not all(p.is_file() for p in files) or not (natural/"initial.npz").is_file():
            continue
        options = [read(p) for p in files]
        if any(not q.get("returned") or any(k not in q["frames"] for k in STAGES) for q in options):
            continue
        setup = read(station/"setup.json")
        frames = [Path(q["frames"][k]["path"]) for q in options for k in STAGES]
        paths = [station/"setup.json",natural/"initial.npz",*files,*frames]
        signed |= fingerprints(paths)
        poses = [[compose(base,tcp) for tcp,base in
                  [frame_pose(Path(q["frames"][k]["path"]))[0] for k in STAGES]] for q in options]
        baseline,candidates = optically_distinct(poses,setup["stem_pose"],setup["stem_length_m"],mesh)
        counts = {k:len(v) for k,v in candidates.items()}
        row.update(state="geometry_screened",candidates=candidates,native_clear_rays=baseline,
                   setup=str(station/"setup.json"))
        print(json.dumps(dict(tree=job["tree"],native_clear=baseline,candidates=counts)),flush=True)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=signed,catalogue=str(cat_path),jobs=jobs,
         excluded=prior["excluded"],optical_limits=[MIN_BLOCKED,MAX_OTHER,MIN_CLEAR],
         path_scope="Natural development motion receipts only. Same finite-cylinder shape and original wrist poses. "
                    "Use observed poses for experimental design; neither visibility nor custody labels enter selection."))


def collision_fixture(placement, base):
    from agribot_hil_apple.harvest import pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import SolidPrimitive

    inverse = Rotation.from_quat(base[3:]).inv()
    p = placement["pose"]
    item = CollisionObject(id=FIXTURE_ID,operation=CollisionObject.ADD,
        primitives=[SolidPrimitive(type=SolidPrimitive.CYLINDER,
                                   dimensions=[placement["length_m"],placement["radius_m"]])],
        primitive_poses=[pose(inverse.apply(np.asarray(p[:3])-base[:3]),
                              (inverse*Rotation.from_quat(p[3:])).as_quat())])
    item.header.frame_id = "base_link"
    return item


def first_invalid(oracle, states):
    for i,s in enumerate(states):
        result = oracle.valid(s)
        if not result.valid:
            return dict(index=i,contacts=[[c.contact_body_1,c.contact_body_2] for c in result.contacts])
    return None


def continued(oracle, start, finals):
    from .chain_oracle import NoPlan, state

    try:
        oracle.trajectory(state(),start)
    except NoPlan as exc:
        return dict(ok=False,reason=str(exc),at="settled-start ingress")
    traces = []
    for final in finals:
        for _ in range(3):
            row = oracle.check_current_grasp(final)
            traces.append(row)
            if row["labels"]==[1,1,1,1]:
                break
            if row["labels"]!=[1,1,1,0] or row["details"].get("stow_after_release") not in (
                    "motion planning code -2","motion planning code -6"):
                break
        if row["labels"]!=[1,1,1,1]:
            return dict(ok=False,at="loaded continuation from archived terminal",traces=traces)
    return dict(ok=True,traces=traces)


def check_station(oracle,forest,cat,row):
    from .chain_oracle import state, mark_remove

    if row["state"]!="geometry_screened" or not any(row["candidates"].values()):
        return dict(state="no_optical_candidates",profiles={})
    setup = read(Path(row["setup"]))
    base,site = setup["base"],row["job"]["site"]
    nearby = [s for s in cat["sites"] if max(abs(np.subtract(s["socket_pose"][:2],base[:2])))<=1.46
              and s["socket_pose"][2]<=1.70]
    xyz,tri = forest.near(base)
    oracle.configure(base,xyz,tri,nearby,site)
    src = Path(row["source"])
    _,names,q0 = frame_pose(src/"initial.npz")
    initial = state(q0)
    if list(initial.joint_state.name)!=names:
        raise ValueError("Archived and current planning joint order disagree")
    measured,finals = [state(),initial],[]
    for name in SIDES:
        option = read(src/name/"option.json")
        _,n,q = frame_pose(Path(option["frames"]["terminal"]["path"]))
        if n!=names:
            raise ValueError("Mismatched terminal joint identity")
        f = state(q)
        measured.append(f)
        finals.append(f)
        measured.extend(state(q) for q in trajectory_samples(option["legs"],names,q0))
    hit = first_invalid(oracle,measured)
    if hit is not None:
        return dict(state="natural_reference_invalid",profiles={},states=len(measured),witness=hit)
    baseline = continued(oracle,initial,finals)
    if not baseline["ok"]:
        return dict(state="natural_continuation_unavailable",profiles={},states=len(measured),baseline=baseline)
    checked,accepted = {name:[] for name in SIDES},{name:{} for name in SIDES}
    for name in SIDES:
        for option in row["candidates"][name]:
            if option["shape"] in accepted[name]:
                continue
            oracle.apply(world=[collision_fixture(option,base)])
            try:
                hit = first_invalid(oracle,measured)
                proof = dict(ok=False,at="recorded open states",witness=hit) if hit else continued(
                    oracle,initial,finals)
            finally:
                oracle.apply(world=[mark_remove(FIXTURE_ID)])
            checked[name].append(dict(candidate=option["id"],proof=proof))
            if proof["ok"]:
                accepted[name][option["shape"]] = option
    same = sorted(accepted[SIDES[0]].keys() & accepted[SIDES[1]].keys())
    best = max(same,key=lambda s:(sum(accepted[name][s]["contrast"] for name in SIDES),s)) if same else None
    return dict(state="qualified" if best else "no_matched_feasible_fixture",states=len(measured),
                baseline=baseline,attempted=checked,accepted=accepted,
                profiles={name:accepted[name][best] for name in SIDES} if best else {})


def screen(root):
    from .anchored_reach import planning_session
    from .park_reach_search import Wood

    protocol = root/"protocol.json"
    locked = read(protocol)
    if locked["schema"]!=SCHEMA:
        raise ValueError("A prospective geometry registration is required")
    require_hashes(locked["inputs"])
    cat = read(Path(locked["catalogue"]))
    forest = Wood(read(Path(cat["wood_cache"])))
    out = root/"moveit"
    out.mkdir(exist_ok=False)
    files,results = [],[]
    with planning_session(out,cat) as oracle:
        for row in locked["jobs"]:
            receipt = check_station(oracle,forest,cat,row)
            j = row["job"]
            target = out/(j["id"]+".json")
            save(target,dict(tree=j["tree"],site=j["site"],**receipt))
            files.append(target)
            summary = dict(job=j,receipt=str(target),**receipt)
            results.append(summary)
            print(json.dumps(dict(tree=j["tree"],state=summary["state"],
                  samples=summary.get("states"),tested=sum(map(len,summary.get("attempted",{}).values())))),flush=True)
    save(root/"feasibility.json",dict(schema=SCHEMA,inputs=locked["inputs"]|fingerprints([protocol,*files]),
         counts=Counter(r["state"] for r in results),rows=results,
         scope="Private MoveIt sampled state validity and exact loaded-chain planning. "
               "No Gazebo images, actuation or contact outcomes are collected here. "
               "Require live collision checking on every later physically executed leg."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("register","screen"))
    for name in ("root","bank","verified"):
        parser.add_argument("--"+name,required=name=="root",type=lambda p:Path(p).resolve())
    args = parser.parse_args()
    if args.command=="register":
        register(args.bank,args.verified,args.root)
    else:
        screen(args.root)
