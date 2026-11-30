"""Attach private, no-contact MoveIt paths to native wrist observation actions."""

import argparse
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np

from parked_scene import CAMERA, TCP, wrist_orientation_in_shell
from scipy.spatial.transform import Rotation
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER
from .joint_stations import read, save
from .wrist_view_geometry import HYPOTHESES, gaze


SCHEMA = "native-parked-wrist-contact-free-action-graph-v1"
HOME = -1
ACTIONS = tuple(range(len(HYPOTHESES)))
NODES = (HOME,*ACTIONS)
POSE_M = .003
POSE_RAD = math.radians(2.)
JOINT_ERROR = .006


def view_tcp(cue, action):
    return gaze(cue,np.asarray(LITE6_SHOULDER),HYPOTHESES[action],0.)


def calibrated_camera(tcp, q):
    shell = Rotation.from_quat(q)
    return [*(np.asarray(tcp)+shell.apply(CAMERA-TCP)),*(shell*wrist_orientation_in_shell()).as_quat()]


def pose_errors(sample, expected):
    distance = math.dist(sample[:3],expected[:3])
    a,b = (Rotation.from_quat(x[3:]) for x in (sample,expected))
    return distance,(a.inv()*b).magnitude()


def accepted_poses(oracle, cue, captured):
    from .chain_oracle import NoPlan

    if not oracle.start_valid:
        return {},[dict(node=HOME,status="invalid_stow",contacts=oracle.start_contacts)]
    joints = {HOME:oracle.start}
    info = [dict(node=HOME,status="valid_stow",joints=oracle.start.joint_state.position.tolist())]
    for action in ACTIONS:
        if "camera" not in captured[action]:
            info.append(dict(node=action,status="no_sensor_reference"))
            continue
        tcp,q = view_tcp(cue,action)
        if any(x>1e-5 for x in pose_errors(calibrated_camera(tcp,q),captured[action]["camera"])):
            raise ValueError("Nominal view differs from the native calibrated archive")
        details = []
        for start in (oracle.start,next(reversed(joints.values()))):
            try:
                state = oracle.ik(tcp,q,start)
            except NoPlan as e:
                details.append(str(e))
                continue
            location, attitude = oracle.fk(state)
            missing = pose_errors(calibrated_camera(location,attitude.as_quat()),captured[action]["camera"])
            if missing[0]>POSE_M or missing[1]>POSE_RAD or not oracle.valid(state).valid:
                details.append("Endpoint not within reference tolerance or in collision")
                continue
            joints[action] = state
            info.append(dict(node=action,status="valid_view",joints=state.joint_state.position.tolist(),
                             camera_error_m=missing[0],camera_error_rad=missing[1],prior_errors=details))
            break
        else:
            info.append(dict(node=action,status="no_checked_ik",errors=details))
    return joints,info


def trajectory_record(samples, times, depart, arrive):
    q = np.asarray(samples,dtype=float)
    t = np.asarray(times,dtype=float)
    if (q.ndim!=2 or q.shape!=(len(t),len(depart)) or q.shape[0]<2 or not np.isfinite(q).all()
            or not np.isfinite(t).all() or t[0]<0. or np.any(np.diff(t)<=0.)):
        raise ValueError("Invalid planned trajectory or time ordering")
    start = float(np.max(np.abs(q[0]-depart)))
    end = float(np.max(np.abs(q[-1]-arrive)))
    if max(start,end)>JOINT_ERROR:
        raise ValueError("Planned endpoints do not match the registered joint states")
    return dict(samples=q.tolist(),time_s=t.tolist(),duration_s=float(t[-1]),
                path_l1_rad=float(abs(np.diff(q,axis=0)).sum()),endpoint_error_rad=[start,end])


def all_edges(oracle, states):
    from .chain_oracle import JOINTS, NoPlan

    results = []
    for i,j in permutations(NODES,2):
        row = dict(source=i,target=j)
        if i not in states or j not in states:
            results.append(row|dict(status="endpoint_unavailable"))
            continue
        start,goal = (states[k] for k in (i,j))
        try:
            trajectory = oracle.trajectory(start,goal)
        except NoPlan as err:
            results.append(row|dict(status="no_path_within_budget",reason=str(err)))
            continue
        if set(trajectory.joint_names)!=set(JOINTS) or len(set(trajectory.joint_names))!=len(trajectory.joint_names):
            raise ValueError("Arm trajectory has changed joint names")
        index = [trajectory.joint_names.index(n) for n in JOINTS]
        try:
            data = trajectory_record([[p.positions[k] for k in index] for p in trajectory.points],
                [p.time_from_start.sec+1e-9*p.time_from_start.nanosec for p in trajectory.points],
                list(start.joint_state.position[:len(JOINTS)]),list(goal.joint_state.position[:len(JOINTS)]))
        except ValueError as err:
            results.append(row|dict(status="invalid_trajectory",reason=str(err)))
        else:
            results.append(row|dict(status="planned",**data))
    return results


def outgoing(edges, current, history):
    return [node for node in ACTIONS if node not in history and
            (current,node) in edges and (node,HOME) in edges]


def planned_edges(entry):
    table = {(r["source"],r["target"]):r for r in entry["edges"] if r["status"]=="planned"}
    expected = set(permutations(NODES,2))
    if {(r["source"],r["target"]) for r in entry["edges"]}!=expected or len(entry["edges"])!=len(expected):
        raise ValueError("Every ordered candidate transition must be retained, even when not planned")
    return table


def capture(data, output):
    from .anchored_reach import planning_session
    from .chain_oracle import state
    from .park_reach_search import Wood

    protocol_path,summary_path = (data/name for name in ("protocol.json","summary.json"))
    protocol,archive = read(protocol_path),read(summary_path)
    require_hashes(protocol["inputs"])
    if (archive["protocol_sha256"]!=file_hash(protocol_path) or
            protocol["actions"]!=[list(a) for a in HYPOTHESES]):
        raise ValueError("Use the frozen native camera corpus without changing its action library")
    catalog_path = Path(protocol["catalogue"])
    cat = read(catalog_path)
    wood_file = Path(cat["wood_cache"])
    forest = Wood(read(wood_file))
    fruits = np.array([s["socket_pose"][:3] for s in cat["sites"]])
    images = {(r["tree"],r["action"]):r for r in archive["records"]}
    if set(images)!={(c["tree"],a) for c in protocol["cases"] for a in ACTIONS} or len(images)!=len(archive["records"]):
        raise ValueError("Unexpected native case/action inventory")
    output.mkdir(parents=True,exist_ok=False)
    (output/"trees").mkdir()
    sources = fingerprints([Path(__file__),Path(__file__).with_name("run_mechanical_view_graph.sh"),
        Path(__file__).with_name("chain_oracle.py"),Path(__file__).with_name("anchored_reach.py"),
        catalog_path,wood_file,protocol_path,summary_path])
    pilot = {}
    for c in protocol["cases"]:
        if c["audit_group"]=="strict":
            pilot.setdefault("front_observed" if c["observed_front"] else "front_miss",c["tree"])
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=sources,camera_archive=str(data),
         registered=[dict(tree=c["tree"],split=c["split"],audit_group=c["audit_group"],site=c.get("site"))
                     for c in protocol["cases"]+protocol["skipped"]],
         not_admitted=protocol["skipped"],actions=NODES,collision="Arm, native local wood and all nearby fruit; no target contact exception.",
         pilot=pilot, scope="Frozen V28 poses; no Gazebo arm movement or changing the holdout after observation."))
    with planning_session(output,cat) as oracle, (output/"index.jsonl").open("x",buffering=1) as index:
        rows = []
        for c in protocol["cases"]:
            base,tree = c["base"],c["tree"]
            points,faces = forest.near(base)
            nearby = [cat["sites"][i] for i in np.flatnonzero((abs(fruits[:,0]-base[0])<=1.45)&
                      (abs(fruits[:,1]-base[1])<=1.45)&(fruits[:,2]<=1.7))]
            if not any(r["site"]==c["site"] for r in nearby):
                raise ValueError("The prompted apple must be a normal collision object in this scene")
            oracle.start = state()
            oracle.configure(base,points,faces,nearby,None)
            joints,poses = accepted_poses(oracle,c["cue"],{a:images[tree,a] for a in ACTIONS})
            results = all_edges(oracle,joints)
            name = output/"trees"/f"{tree:03d}.json"
            entry = dict(tree=tree,site=c["site"],split=c["split"],audit_group=c["audit_group"],
                base=base,camera_pose_nodes=poses,edges=results,nearby_fruit=len(nearby),wood_triangles=len(faces))
            edges = planned_edges(entry)
            first = outgoing(edges,HOME,())
            save(name,entry)
            record = dict(tree=tree,split=c["split"],audit_group=c["audit_group"],valid_views=len(joints)-int(HOME in joints),
                first_actions=first,edge_counts=Counter(e["status"] for e in results),file=str(name),sha256=file_hash(name))
            index.write(json.dumps(record,allow_nan=False)+"\n")
            rows.append(record)
            print(json.dumps(dict(tree=tree,first=first,planned=len(edges),completed=len(rows))),flush=True)
    save(output/"summary.json",dict(schema=SCHEMA,protocol_sha256=file_hash(output/"protocol.json"),records=rows,
         scene_not_commanded=True, all_failed_edges_retained=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    capture(a.data,a.output)


if __name__=="__main__":
    main()
