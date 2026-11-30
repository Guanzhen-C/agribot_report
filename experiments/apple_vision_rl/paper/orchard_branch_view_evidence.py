"""Audit physical fixture identity, projected depth and native recovery opportunities."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import WRIST_FOV
from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_branch_view_capture import BRANCH, PROFILES, SCHEMA, branch_mesh
from .orchard_branch_view_design import wrist
from .orchard_oblique_views import MENU
from .orchard_pose_conditioned_evidence import context
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


VERIFIED = "physical-branch-view-evidence-v1"
Z_TOL_M = .0035
MIN_FOREGROUND_GAP_M = .004
MAX_MATCH_M = .004
MAX_MATCH_RAD = .040


def optical_hit(eye, directions, fixture):
    """Nearest visible side or end cap of the finite cylinder in optical depth."""
    p = np.asarray(fixture["pose"])
    axis = Rotation.from_quat(p[3:]).apply([0.,0.,1.])
    radius, half = fixture["radius_m"],fixture["length_m"]/2.
    v = eye-p[:3]
    dv,ov = directions@axis,float(v@axis)
    u,w = directions-dv[:,None]*axis,v-ov*axis
    a,b,c = (u*u).sum(1),u@w,float(w@w)-radius*radius
    d = b*b-a*c
    radical = np.sqrt(np.maximum(0.,d))
    best = np.full(len(directions),np.inf)
    for sign in (-1.,1.):
        usable = (a>1e-14)&(d>=0.)
        t = np.divide(-b+sign*radical,a,where=usable,out=np.zeros_like(a))
        near = usable&(t>.02)&(np.abs(ov+t*dv)<=half)
        best = np.minimum(best,np.where(near,t,np.inf))
        cap = np.divide(sign*half-ov,dv,where=np.abs(dv)>1e-12,out=np.zeros_like(a))
        point = w+cap[:,None]*u
        cap_hit = (cap>.02)&((point*point).sum(1)<=radius*radius)
        best = np.minimum(best,np.where(cap_hit,cap,np.inf))
    return best


def depth_evidence(image,points,fixture):
    with np.load(image,allow_pickle=False) as f:
        pose = compose(f["base_in_world"],f["tcp_in_base"])
        depth = f["wrist_depth_m"]
    eye,rot = wrist(np.asarray(pose))
    q = rot.inv().apply(np.asarray(points)-eye)
    h,w = depth.shape
    f = .5*w/math.tan(.5*WRIST_FOV)
    u = np.rint(.5*w-.5-f*q[:,1]/np.maximum(q[:,0],.02)).astype(int)
    v = np.rint(.5*h-.5-f*q[:,2]/np.maximum(q[:,0],.02)).astype(int)
    valid = ((q[:,0]>.02)&(u>=CROP[1].start)&(u<CROP[1].stop)&(v>=CROP[0].start)&(v<CROP[0].stop))
    ray = np.flatnonzero(valid)
    sensed = depth[v[ray],u[ray]]
    z = q[ray,0]
    finite = np.isfinite(sensed)&(sensed>.02)
    foreground = finite&(sensed<z-MIN_FOREGROUND_GAP_M)
    branch = np.zeros(len(ray),dtype=bool)
    planned = branch.copy()
    if fixture is not None and len(ray):
        eye_rays = rot.apply(np.c_[np.ones(len(ray)),(.5*w-.5-u[ray])/f,(.5*h-.5-v[ray])/f])
        fore = optical_hit(eye,eye_rays,fixture)
        planned = fore < z-MIN_FOREGROUND_GAP_M
        branch = planned&foreground&(np.abs(sensed-fore)<=Z_TOL_M)
    count = int(valid.sum())
    return dict(view_tcp=pose,crop_rays=count,finite_depth=int(finite.sum()),
                foreground=int(foreground.sum()),expected_fixture=int(planned.sum()),observed_fixture=int(branch.sum()),
                observed_fraction=float(branch.sum()/count) if count else None)


def verify_private_scene(scene,job,signed):
    p = scene/"branch_fixture.json"
    record = read(p)
    require_hashes(record["inputs"])
    signed.update(record["inputs"]|fingerprints([p]))
    if record["job"]!=job["id"] or record["fixture"]!=job["fixture"] or record["profile"]!=job["profile"]:
        raise ValueError("Physical scene does not correspond to its registered branch")
    world_sdf = scene/"world.sdf"
    model = ET.parse(world_sdf).find(f"world/model[@name='{BRANCH}']")
    if model is None:
        if job["fixture"] is not None or record["inputs"]!=record["before_hashes"]:
            raise ValueError("Baseline was changed or the registered collider is missing")
        return
    r = job["fixture"]
    if r is None or model.findtext("static")!="true":
        raise ValueError("The controlled branch cannot move during the arm/camera test")
    six = np.fromstring(model.findtext("pose"),sep=" ")
    actual = [*six[:3],*Rotation.from_euler("xyz",six[3:]).as_quat()]
    if max(pose_gap(actual,r["pose"]))>1e-7:
        raise ValueError("The Gazebo branch pose is not the frozen geometry")
    for kind in ("visual","collision"):
        geom, = model.findall(f"link/{kind}/geometry/cylinder")
        if (float(geom.findtext("radius")),float(geom.findtext("length")))!=(r["radius_m"],r["length_m"]):
            raise ValueError("Physical and rendered branches do not have the same dimensions")
    shapes = read(scene/"rdk/arm_environment.json")
    v,t = branch_mesh(r)
    n = len(shapes["vertices_in_world"])-len(v)
    if (not np.array_equal(shapes["vertices_in_world"][n:],v) or
            not np.array_equal(shapes["triangles"][-len(t):],n+t)):
        raise ValueError("The collision checker did not get the actual conservative branch fixture")


def contrasts(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["tree"],r["context"]["advance_m"])][r["profile"]]=r
    result = []
    for (tree,advance),group in sorted(groups.items()):
        gathered = {k:r["initial_depth"] for k,r in group.items() if "initial_depth" in r}
        match = None
        if set(gathered)==set(PROFILES):
            b = gathered["clear"]["view_tcp"]
            match = {k:pose_gap(gathered[k]["view_tcp"],b) for k in PROFILES if k!="clear"}
        matched = bool(match and all(d<=MAX_MATCH_M and q<=MAX_MATCH_RAD for d,q in match.values()))
        yields = {k:any(r["outcomes"].get(a,False) for a in MENU[2:]) and
                         all(r["outcomes"].get(a) is False for a in ("stay","retreat"))
                  for k,r in group.items()}
        by_side = {k:{a:r["outcomes"].get(a) for a in ("aimed_minus","aimed_plus")}
                   for k,r in group.items() if k!="clear"}
        switched = (all(k in by_side for k in ("minus","plus")) and
                    by_side["minus"]==dict(aimed_minus=True,aimed_plus=False) and
                    by_side["plus"]==dict(aimed_minus=False,aimed_plus=True))
        result.append(dict(tree=tree,advance_m=advance,present=sorted(group),pose_errors=match,
                           matched_actual_view=matched,extra_over_fixed=yields,
                           aimed_results=by_side,matched_side_switch=matched and switched))
    return result


def audit(root, out):
    lock = root/"protocol.json"
    cfg = read(lock)
    if cfg["schema"]!=SCHEMA or tuple(cfg["menu"])!=MENU:
        raise ValueError("Use the locked physics-bearing fixture cohort")
    signed = cfg["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(signed)
    source = {r["job"]["tree"]:r for r in read(Path(cfg["geometry"]))["rows"]}
    jobs, rows = [], []
    for j in cfg["jobs"]:
        who = j["id"]
        rec = root/"attempts"/(who+".json")
        receipt = read(rec)
        if receipt["job"]!=j:
            raise ValueError("Observed world not on the original roster")
        require_hashes(receipt["inputs"])
        signed |= receipt["inputs"]|fingerprints([rec])
        stage = root/who
        traces = stage/"harvest.json"
        failure = None
        here = []
        if traces.is_file():
            verify_private_scene(stage/"scene",j,signed)
            mission = read(stage/"scene/rdk/mission.json")
            logged = read(traces)
            events = logged["events"]
            if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
                    mission["paper_target_site"]!=j["site"] or logged["harvested"] or
                    any(e["event"] in {"stem_contacts_confirmed","stem_detached_from_tree","task_action_executed"}
                        for e in events)):
                raise ValueError("The registered observation-only task was changed")
            failure = next((v["error"] for v in reversed(events) if v["event"]=="oblique_view_failed"),None)
            if (stage/"summary.json").is_file():
                s = read(stage/"summary.json")
                if (s["native"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or
                        s["native"]["min_margin"]!=cfg["vote_margin"] or s["harvest_executed"] or s["physical_can"]):
                    raise ValueError("Source VLA adapter or capture-only limit changed")
            for path in map(Path,receipt["records"]):
                if path.parents[1]!=stage:
                    raise ValueError("Raw pose ledger belongs to another registered profile")
                try:
                    r = context(path,j,events,signed)
                except (ValueError,KeyError) as ex:
                    raise ValueError(f"{path}: {ex}") from ex
                r.update(profile=j["profile"],id=who)
                if "initial" in r:
                    def occupancy(raw):
                        return depth_evidence(raw["path"],source[j["tree"]]["stem_points"],j["fixture"])
                    r["initial_depth"] = occupancy(r["initial"])
                    r["view_depth"] = {a:[occupancy(q) for q in opt["views"]] for a,opt in r["options"].items()}
                here.append(r)
            if (Counter(r["status"] for r in here)!=receipt["counts"] or
                    len(here)!=len({r["context"]["index"] for r in here})):
                raise ValueError("Censored/missing contexts cannot be counted as observations")
        rows.extend(here)
        jobs.append(dict(id=who,tree=j["tree"],profile=j["profile"],layout=j["layout"],
                         failure=failure,exit_code=receipt["exit_code"],registered=len(j["contexts"])))
    result = contrasts(rows)
    stats = {}
    for label in PROFILES:
        part = [r for r in rows if r["profile"]==label]
        counts = dict(registered=sum(j["registered"] for j in jobs if j["profile"]==label),
                      reached=sum("first" in r for r in part),triggers=sum(bool(r["trigger"]) for r in part),
                      complete=sum(len(r["outcomes"])==len(MENU) for r in part),
                      qualified={k:sum(k in r["outcomes"] for r in part) for k in MENU},
                      approvals={k:sum(r["outcomes"].get(k,False) for r in part) for k in MENU})
        stats[label] = counts
    save(out,dict(schema=VERIFIED,inputs=signed,jobs=jobs,rows=rows,stats=stats,matched=result,
         source=str(lock),depth_tolerance_m=Z_TOL_M,
         scope="Controlled branch geometry and original VLA observations in Gazebo. Ray samples "
               "are not independent trials. Reobservation permissions are not harvest outcomes."))
    print(json.dumps(dict(stats=stats,matches=sum(r["matched_actual_view"] for r in result),
                          side_switches=sum(r["matched_side_switch"] for r in result))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    audit(a.root,a.output)
