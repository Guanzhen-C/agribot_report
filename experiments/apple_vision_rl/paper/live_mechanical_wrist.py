"""Local paired Gazebo trial of freshly planned wrist observations and VLA handoff."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from task_vla_wire import OVERVIEW_FOV
from . import mechanical_view_graph as graph
from . import mechanical_view_value as value
from . import reprojected_wrist_value as projected
from . import wrist_view_q as wrist
from .active_views import observation_features
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .contact_protocol import OPEN_M
from .joint_stations import digest, read, save
from .stem_match_plan import pose_gap
from .wrist_view_geometry import corroborates, depth_cue, qualified


SCHEMA = "native-checked-wrist-vla-parked-pairs-v1"
MODES = ("fixed","projected_q")
SEED = 2026112109


def freeze(graph_protocol, source, center, prior, output):
    configured,old,base = [read(p) for p in (graph_protocol,prior,center)]
    require_hashes(configured["inputs"]|base["inputs"])
    data = Path(configured["camera_archive"])
    p = data/"protocol.json"
    proto, roster = read(p),read(source)
    if old["sources"].get(str(p))!=file_hash(p) or proto["inputs"].get(str(source))!=file_hash(source):
        raise ValueError("These runs require the previously registered perception and parking inputs")
    index = {r["tree"]:r for r in roster["trials"]}
    stage = Path(base["plan"])
    stem_fit = Path(base["fit"])
    policy, = [r for r in old["settings"] if r["name"]==f"joint_projected_{wrist.SEEDS[0]}"]
    weight = Path(policy["checkpoint"])
    require_hashes({str(weight):policy["sha256"]})
    template = read(stage)["routes"]
    a, = template.values()
    args = list(a["argv"])
    for opt,n in (("start",3),("exit",3),("observed-egress",0),("predictive-egress-stop",0),("verify-map-path",0)):
        i = args.index("--"+opt)
        del args[i:i+1+n]
    args.append("--parked-only")
    if set(configured["pilot"])!={"front_observed","front_miss"}:
        raise ValueError("Use the first prelisted strict tree in each fixed-camera stratum")
    runs = []
    for stratum in ("front_miss","front_observed"):
        t = configured["pilot"][stratum]
        datum, = [c for c in proto["cases"] if c["tree"]==t and c["audit_group"]=="strict"]
        parked = index[t]["proposals"][datum["position_index"]]
        if parked["site"]!=datum["site"]:
            raise ValueError("The registered parked candidate has changed")
        launch = list(args)
        i = launch.index("--park")+1
        launch[i:i+3] = list(map(str,parked["park"]))
        launch[launch.index("--site")+1] = datum["site"]
        order = list(MODES)[::(-1 if int(digest(SEED,t),16)%2 else 1)]
        runs.append(dict(tree=t,stratum=stratum,archive=datum,launch=launch,order=order,delta_m=.004))
    sources = fingerprints([Path(__file__),graph_protocol,source,center,stage,stem_fit,prior,weight,p,
                            *[Path(r["archive"]["front_path"]) for r in runs]])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"trial.json",dict(schema=SCHEMA,inputs=sources,catalogue=proto["catalogue"],fit=str(stem_fit),
         weights=str(weight),trials=runs,scope="Forced paired viewpoint acquisition for both arms; no chassis driving or hardware."))


def sensor_reprojected_click(front, base, old):
    old_rotation = Rotation.from_quat(old["base"][3:])
    world = old_rotation.apply(old["cue"])+old["base"][:3]
    rotation = Rotation.from_quat(base[3:]).inv()
    point = rotation.apply(world-base[:3])
    optical = Rotation.from_quat(front[3:]).inv().apply(point-front[:3])
    if optical[0] <= .07:
        raise ValueError("Archived operator cue left the new mounted image")
    f = 320./math.tan(OVERVIEW_FOV/2.)
    uv = [round(320.-f*optical[1]/optical[0]),round(240.-f*optical[2]/optical[0])]
    return uv,point


@contextmanager
def pad_monitor(arm, destination):
    from gazebo_msgs.msg import ContactsState
    from rclpy.qos import qos_profile_sensor_data

    count, messages = [0,0],[0,0]
    with destination.open("x",buffering=1) as log:
        def receive(message,i):
            pairs = [[s.collision1_name,s.collision2_name] for s in message.states]
            count[i] += len(pairs)
            messages[i] += 1
            stamp = message.header.stamp
            log.write(json.dumps(dict(pad=i+1,stamp_ns=stamp.sec*10**9+stamp.nanosec,pairs=pairs))+"\n")
        subs = [arm.create_subscription(ContactsState,f"/hil/gripper/finger{i+1}/contacts",
                     lambda m,i=i:receive(m,i),qos_profile_sensor_data) for i in range(2)]
        try:
            yield count,messages
        finally:
            for sub in subs:
                arm.destroy_subscription(sub)


def live_candidates(checks, initial, home, cue, h, arm):
    from .chain_oracle import NoPlan, finish_state, JOINTS

    found = {}
    for a in wrist.ACTIONS:
        if a in h:
            continue
        try:
            p,q = graph.view_tcp(cue,a)
            target = checks.ik(p,q,initial)
            planned = checks.trajectory(initial,target)
            ordered = [planned.joint_names.index(name) for name in JOINTS]
            terminal = finish_state(planned,initial)
            xyz, rot = checks.fk(terminal)
            camera_error = graph.pose_errors(graph.calibrated_camera(xyz,rot.as_quat()),graph.calibrated_camera(p,q))
            if camera_error[0] > graph.POSE_M or camera_error[1] > graph.POSE_RAD:
                raise ValueError("Planned trajectory does not reach the view")
            # A view which cannot issue a checked return from its planned endpoint is not legal.
            back = checks.trajectory(terminal,home)
        except (NoPlan,ValueError) as error:
            arm.event("native_wrist_candidate_veto",action=a,error=str(error))
            continue
        found[a] = planned,back,ordered,camera_error
    return found


def acquire(target, cat, forest, trial, mode, models):
    from parked_scene import WRIST_FOV, STOW
    from .chain_oracle import ChainChecks, FINGERS, JOINTS, mark_remove
    from .wrist_handoff import rank_recovered
    from .wrist_recovery_trial import inspect_wrist

    arm = target.arm
    if (not arm.parking_engaged or arm.report.get("held_fruit") or
            any(abs(j*OPEN_M-OPEN_M)>.0004 for j in arm.opening())):
        raise RuntimeError("Live acquisition requires an engaged fixture and open, unladen pads")
    frame,front_candidates,front,shoulder,prob = target.detect_visual_targets("visual_target_frame.npz")
    pose = arm.wait_observation()["base_in_world"]
    uv,prior = sensor_reprojected_click(front,pose,trial["archive"])
    cue = depth_cue(frame[1],front,OVERVIEW_FOV,uv)
    if math.dist(cue,prior)>.045:
        raise ValueError("Fresh mounted-camera depth does not support the registered user cue")
    arm.event("native_checked_wrist_cue",pixel=uv,seed="projected previous measured RGB-D cue, no object pose",
              camera_stamp_ns=frame[2],mode=mode,point=cue.tolist(),base=pose)
    base_rotation = Rotation.from_quat(pose[3:]).inv()
    up = base_rotation.apply([0.,0.,1.])
    captured = {}
    eyes = [graph.calibrated_camera(*graph.view_tcp(cue,a))[:3] for a in wrist.ACTIONS]
    eyes = [np.asarray(c) for c in eyes]
    x = observation_features(frame[1][::2,::2],prob,front_candidates)
    x = projected.replace_visual(x,frame[1][::2,::2],front,OVERVIEW_FOV,cue,up,eyes)
    episode = wrist.Episode(trial["tree"],cue.tolist(),qualified(front_candidates,cue) is not None,x,eyes,captured,[])
    points,faces = forest.near(pose)
    nearby = [item for item in cat["sites"] if max(abs(np.subtract(item["socket_pose"][:2],pose[:2])))<=1.45
              and item["socket_pose"][2]<=1.7]
    checks = ChainChecks(arm.call,.32,.75)
    checks.start = arm.state()
    checks.configure(pose,points,faces,nearby,None)
    if not checks.start_valid:
        raise RuntimeError(f"Current no-contact stow invalid: {checks.start_contacts}")
    home = arm.state([*STOW,OPEN_M,OPEN_M])
    h, match = (),None
    try:
        with pad_monitor(arm,target.directory/"passive_pad_contacts.jsonl") as (pairs,messages):
            for _ in range(wrist.HORIZON):
                options = live_candidates(checks,arm.state(),home,cue,h,arm)
                if not options:
                    break
                actions = sorted(options)
                a = actions[0] if mode=="fixed" else wrist.act(models,episode,h,actions,True)
                tr,back,index,err = options[a]
                actual = [arm.joints[n] for n in JOINTS]
                if max(abs(np.subtract(actual,[tr.points[0].positions[i] for i in index])))>graph.JOINT_ERROR:
                    raise RuntimeError("Current measured arm changed after planning")
                arm.event("native_checked_wrist_action",action=a,legal=actions,history=h,plan_camera_error=err,
                    outbound_time_s=tr.points[-1].time_from_start.sec+tr.points[-1].time_from_start.nanosec*1e-9,
                    return_time_s=back.points[-1].time_from_start.sec+back.points[-1].time_from_start.nanosec*1e-9)
                arm.execute(tr)
                path = target.directory/f"native_view_{a:02d}.npz"
                camera, measured, choices = inspect_wrist(arm,path,target.visual_target,shoulder)
                if pose_gap(pose,arm.wait_observation()["base_in_world"])[0]>.004 or any(pairs):
                    raise RuntimeError("Passive wrist movement had contact or invalid parked drift")
                candidate = qualified(choices,cue)
                with np.load(path,allow_pickle=False) as f:
                    feat = observation_features(f["depth_m"][::2,::2],f["probability"],choices)
                    feat = projected.replace_visual(feat,f["depth_m"][::2,::2],camera,WRIST_FOV,cue,up,eyes)
                row = dict(action=a,camera=camera,stamp_ns=measured[2],target=candidate,
                           path=str(path),sha256=file_hash(path))
                arm.event("native_checked_wrist_observation",**row)
                match = next((captured[j] for j in h if captured[j]["target"] is not None and candidate is not None
                              and corroborates(captured[j],row)),None)
                captured[a] = row | dict(features=feat)
                h += (a,)
                if match is not None:
                    break
            if h:
                try:
                    trajectory = checks.trajectory(arm.state(),home)
                except RuntimeError as e:
                    raise RuntimeError("Prechecked return could not be replanned from actual endpoint") from e
                arm.execute(trajectory)
                delta,angle = pose_gap(pose,arm.wait_observation()["base_in_world"])
                error = max(abs(arm.joints[n]-q) for n,q in zip(JOINTS+FINGERS,home.joint_state.position,strict=True))
                if delta>.004 or angle>.018 or error>.02 or any(pairs) or not arm.parking_engaged:
                    raise RuntimeError("Native acquisition did not hand off in a checked stow")
                arm.event("native_checked_wrist_stowed",history=h,maximum_joint_error_rad=error,base_drift_m=delta,
                          pad_contacts=list(pairs),feedback_messages=list(messages))
    finally:
        checks.apply(world=[mark_remove(name) for name in checks.known],acm=checks.acm)
    if match is None:
        raise RuntimeError("No same-fruit parallax corroboration in the checked three-view budget")
    target.bind_visual_target(candidate,measured)
    arm.event("native_checked_wrist_identity",witness=match["path"],confirmed=str(path),
              baseline_m=math.dist(match["camera"][:3],camera[:3]),site=target.paper_site)
    with np.load(path,allow_pickle=False) as f:
        recovered = {k:f[k] for k in f.files}
    target.paper_chain.scout_and_rank = lambda model: rank_recovered(target.paper_chain,model,recovered,candidate)


def checked(root):
    data = read(root/"trial.json")
    require_hashes(data["inputs"])
    if data["schema"]!=SCHEMA:
        raise ValueError("Use the frozen paired study")
    return data


def run(root, tree, mode, output):
    from . import mobile_trial, stem_transport_centered
    from .park_reach_search import Wood
    from .stem_axis_benchmark import load_models
    from .stem_transport_fit import get_terminal

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Pilot must use only the private loopback simulator")
    cfg = checked(root)
    row, = [r for r in cfg["trials"] if r["tree"]==tree and mode in r["order"]]
    cat = read(Path(cfg["catalogue"]))
    forest = Wood(read(Path(cat["wood_cache"])))
    models = value.load_models(Path(cfg["weights"]),legacy=True) if mode=="projected_q" else None
    torch.set_num_threads(2)
    fit = read(Path(cfg["fit"]))
    require_hashes(fit["plan"])
    selected = fit["heads"][fit["selected"]]
    optics = dict(late=get_terminal(Path(fit["late"])),early=load_models(selected,"cpu"),early_cutoff=selected["cutoff"])
    original,argv = mobile_trial.MobilePick,sys.argv

    class LivePick(stem_transport_centered.CenteredRollout):
        def run(self):
            return super().run(acquire=lambda t:acquire(t,cat,forest,row,mode,models))

    class Case(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.harvester.pick = self.timing_pick
            self.report["wrist_trial"] = dict(tree=tree,mode=mode,case_sha256=file_hash(root/"trial.json"))

        def make_pick(self,candidate):
            return LivePick(self.harvester,candidate,self.harvester.side,self.output/"whole_task",
                            plan=dict(delta_m=row["delta_m"]),mode="temporal",head=optics)

    try:
        mobile_trial.MobilePick = Case
        sys.argv = [argv[0],*row["launch"],"--output",str(output)]
        mobile_trial.main()
    finally:
        mobile_trial.MobilePick,sys.argv = original,argv


def batch(root):
    cfg = checked(root)
    (root/"runs").mkdir(exist_ok=False)
    for row in cfg["trials"]:
        for mode in row["order"]:
            name = f"tree_{row['tree']:03d}_{mode}"
            dest = root/"runs"/name
            log = dest.with_suffix(".log")
            command = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(row["tree"]),
                       "--mode",mode,"--output",str(dest)]
            print(json.dumps(dict(run=name,state="started")),flush=True)
            with log.open("x",buffering=1) as f:
                result = subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False,timeout=360)
            save(dest.with_suffix(".exit.json"),dict(argv=command,code=result.returncode,tree=row["tree"],mode=mode))
            print(json.dumps(dict(run=name,code=result.returncode)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for name in ("graph","roster","center","prior","root","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=MODES)
    a = p.parse_args()
    if a.action=="freeze" and all((a.graph,a.roster,a.center,a.prior,a.output)):
        freeze(a.graph,a.roster,a.center,a.prior,a.output)
    elif a.action=="run" and all((a.root,a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch" and a.root:
        batch(a.root)
    else:
        p.error("Missing registered inputs")


if __name__=="__main__":
    main()
