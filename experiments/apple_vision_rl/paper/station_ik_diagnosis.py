"""Diagnose false negative versus collision-limited terminal poses without commanding the arm."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


MAX_SEEDS = 4
MIN_SEED_L1 = .85
JOINT_TOLERANCE_RAD = .025
POSITION_TOLERANCE_M = .001


def diverse_seeds(row):
    begin = row[0]
    entries = [begin]
    rest = sorted(row[1:],key=lambda r:sum(abs(a-b) for a,b in zip(r[1][:6],begin[1][:6],strict=True)),reverse=True)
    for item in rest:
        if all(sum(abs(a-b) for a,b in zip(item[1][:6],v[1][:6],strict=True))>=MIN_SEED_L1 for v in entries):
            entries.append(item)
        if len(entries)==MAX_SEEDS:
            break
    return entries


def geometry_only(oracle, xyz, quat, seed):
    """Check whether a nominal pose has a geometric solution, then independently audit collisions."""
    from agribot_hil_apple.harvest import pose
    from moveit_msgs.srv import GetPositionIK
    from scipy.spatial.transform import Rotation
    from .chain_oracle import JOINTS,state

    request = GetPositionIK.Request()
    ik = request.ik_request
    ik.group_name, ik.ik_link_name, ik.robot_state = "arm","manipulator_tcp",seed
    ik.pose_stamped.header.frame_id = "base_link"
    ik.pose_stamped.pose = pose(xyz,quat)
    ik.timeout.nanosec, ik.avoid_collisions = 200_000_000,False
    reply = oracle.call("/compute_ik",GetPositionIK,request)
    if reply.error_code.val!=1:
        return dict(status="no_geometric_answer",code=reply.error_code.val)
    values = dict(zip(reply.solution.joint_state.name,reply.solution.joint_state.position,strict=True))
    solution = state([values[n] for n in JOINTS]+list(seed.joint_state.position[-2:]))
    p,r = oracle.fk(solution)
    errors = [np.linalg.norm(np.subtract(p,xyz)), (r.inv()*Rotation.from_quat(quat)).magnitude()]
    if errors[0]>POSITION_TOLERANCE_M or errors[1]>JOINT_TOLERANCE_RAD:
        return dict(status="geometry_off_target",errors=errors)
    contact = oracle.valid(solution)
    # This diagnostic geometry-only solve is never reused as a trajectory start, goal or arm command.
    return dict(status="valid_geometric_answer" if contact.valid else "colliding_geometric_answer",
                errors=errors,contacts=[[c.contact_body_1,c.contact_body_2] for c in contact.contacts])


def run(root, graphs, output):
    from .anchored_reach import anchor_vector,planning_session
    from .chain_oracle import NoPlan,STOW,frame_at_grasp,state
    from .park_reach_search import Wood,certify,warm_attempt

    geometry,screen = (root/n for n in ("geometry.json","screen.json"))
    geom,full = read(geometry),read(screen)
    require_hashes(geom["inputs"]|full["inputs"])
    if full["inputs"].get(str(geometry))!=file_hash(geometry):
        raise ValueError("The diagnostic must preserve the original proposed parks")
    catp = Path(geom["catalogue"])
    cat = read(catp)
    wood = Path(cat["wood_cache"])
    forest = Wood(read(wood))
    guard = read(graphs/"summary.json")
    if guard["protocol_sha256"]!=file_hash(graphs/"protocol.json"):
        raise ValueError("Changed historical wrist seed archive")
    histories = {r["tree"]:r for r in guard["records"]}
    out,used= [],fingerprints([geometry,screen,catp,wood,graphs/"summary.json",Path(__file__)])
    output.mkdir(parents=True,exist_ok=False)
    with planning_session(output,cat) as oracle:
        for gs,ss in zip(geom["records"],full["records"],strict=True):
            h = histories[gs["tree"]]
            require_hashes({h["file"]:h["sha256"]})
            used[h["file"]] = h["sha256"]
            index = read(Path(h["file"]))
            seeds = diverse_seeds([("stow",list(STOW))]+[(f"prior_wrist_{v['node']}",v["joints"]) for v in index["camera_pose_nodes"]
                                                          if v["status"]=="valid_view"])
            failures = [r for r in ss["checks"] if r["grasp"] and not r["passed"] and
                        all(k["stage"]=="terminal_ik" for k in r["grasp"]["checks"])]
            for row in failures[:2]:
                p=gs["proposals"][row["index"]]
                nominal,*variants=p["bases"]
                fruit=[item for item in cat["sites"] if max(abs(np.subtract(nominal[:2],item["socket_pose"][:2])))<=1.50
                       and item["socket_pose"][2]<=1.7]
                case=dict(joints=list(STOW),fruits=fruit,target=ss["site"])
                xyz,tri=forest.near(nominal)
                oracle.start=state(STOW)
                oracle.configure(nominal,xyz,tri,fruit,ss["site"])
                poses=[]
                for attempt in row["grasp"]["checks"]:
                    angle=attempt["angle"]
                    _,axis=frame_at_grasp(oracle.grasp,oracle.shoulder,oracle.stem,*angle)
                    target=oracle.grasp
                    result=[]
                    for name,s in seeds:
                        seed=state(s)
                        try:
                            oracle.ik(target,axis,seed)
                        except NoPlan:
                            result.append(dict(seed=name,checked=False,geometry=geometry_only(oracle,target,axis,seed)))
                            continue
                        chain=warm_attempt(oracle,angle,seed)
                        proof=[]
                        if chain["labels"]==[1]*4:
                            d=anchor_vector(nominal,oracle.grasp,oracle.shoulder,oracle.stem,*angle)
                            proof=[certify(oracle,b,forest,case,d) for b in variants]
                            oracle.configure(nominal,xyz,tri,fruit,ss["site"])
                        result.append(dict(seed=name,checked=True,chain=chain,recertified=proof))
                        if proof and all(r["labels"]==[1]*4 for r in proof):
                            break
                    poses.append(dict(angle=angle,attempts=result))
                record=dict(tree=ss["tree"],site=ss["site"],station=row["index"],probes=poses)
                out.append(record)
                detail=Counter(a.get("geometry",{}).get("status","collision_checked_answer") for x in poses for a in x["attempts"])
                print(json.dumps(dict(tree=ss["tree"],station=row["index"],outcomes=detail)),flush=True)
    save(output/"diagnosis.json",dict(records=out,inputs=used,
         scope="First two original all-terminal-IK failures per tree. Geometry-only requests diagnose, never move. Rescue needs independently checked complete chain."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","graphs","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.graphs,a.output)


if __name__=="__main__":
    main()
