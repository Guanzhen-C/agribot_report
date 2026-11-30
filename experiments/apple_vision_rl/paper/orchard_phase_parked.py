"""Live positive-control attempt on the measured pregrasp phase-error cases."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_phase_gate import timing_reserve, trigger, wrap
from .orchard_phase_native_evidence import validate_retry


SCHEMA = "parked-native-phase-error-positive-control-v1"
ROLES = ("native", "stay", "retreat")


def freeze(bank, root):
    cfg = read(bank)
    signed = cfg["inputs"] | fingerprints([bank,Path(__file__),Path(__file__).with_name("orchard_phase_gate.py")])
    found = []
    for r in cfg["rows"]:
        first = r["first"]
        if (r["fold"] == "test" or r["context"]["jaw_offset_m"] != 0. or
                trigger(first["action"],first["margin"]) != "premature_close" or
                r["options"]["stay"]["accepted_pair"] or not r["options"]["retreat"]["accepted_pair"]):
            continue
        scene = Path(r["initial"]["path"]).parents[1]/"scene"
        signed |= fingerprints([scene/"world.sdf",scene/"vehicle.urdf",scene/"rdk/mission.json",
                                scene/"rdk/arm_moveit.yaml"])
        found.append(dict(tree=r["tree"],site=r["site"],scene=str(scene),origin=str(r["initial"]["path"])))
    if not found:
        raise ValueError("The positive-control registration needs independently measured phase disagreement")
    require_hashes(signed)
    jobs = [j | dict(role=a) for j in found for a in sorted(ROLES,key=lambda a:digest(2026112144,j["tree"],a))]
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=signed,adapter=cfg["native_model"]["adapter"],
         jobs=jobs,phase_overhead=timing_reserve(cfg),scope="Previously exposed parked phase-error mechanism. "
         "No mobile route and no claim of independent transfer. No archived image is used for inference."))
    print(json.dumps([(j["tree"],j["role"]) for j in jobs]),flush=True)


def make_pick():
    from task_vla_rollout import WholePick, quaternion, xyz
    from .mobile_optical_synchrony import synchronized
    from .orchard_deadline_harvest import bridge
    from .stem_transport_data import rgbd

    class ParkedPick(WholePick):
        def current(self):
            tcp = self.arm.fk()
            return np.r_[xyz(tcp.position),quaternion(tcp.orientation)]

        def observe(self, step, suffix="", after=None):
            out = super().observe(step,suffix,after)
            if self.phase == "pregrasp":
                self.approach_frame = (step,suffix,*out[2:4])
            return out

        def frame(self, key):
            step, _, wrist, overview = key
            proof = unique(self.arm.report["events"],"native_optical_joint_sync",step=step,
                           depth_stamp_ns=wrist,accepted=True)
            if proof is None:
                raise ValueError("No matching native optical/actuator frame")
            path = Path(proof["frame"])
            with np.load(path,allow_pickle=False) as f:
                if int(f["overview_stamp_ns"]) != overview:
                    raise ValueError("The recorded overview is not the paired exposure")
            return rgbd(path)

    # Use the same checked motion primitive without using this study's mobile approach scheduler.
    ParkedPick._move_checked = bridge(ParkedPick,{})._move_checked
    return synchronized(ParkedPick)


def run(root, tree, role, out):
    import rclpy
    from full_local import TaskHarvester, start_stack
    from vla_wire import connect_vla
    from .contact_protocol import OPEN_M

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if (cfg["schema"] != SCHEMA or
            (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY")) != ("96","1")):
        raise ValueError("Run only in private parked software simulation")
    j, = [j for j in cfg["jobs"] if (j["tree"],j["role"]) == (tree,role)]
    scene = Path(j["scene"])
    mission = read(scene/"rdk/mission.json")
    if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
            mission["paper_target_site"] != j["site"]):
        raise ValueError("Wrong or non-simulation scene")
    out.mkdir(exist_ok=False,parents=True)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,out,True)
            policy = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"smolvla.log",whole_task=True))
            arm = TaskHarvester(scene/"rdk",out,policy,0.,"left")
            arm.task_manifest["paper_pregrasp_retry"] = True
            try:
                arm.parking_fixture(True)
                arm.transit_hold(False)
                arm.fingers(OPEN_M)
                pick = make_pick()
                if role != "native":
                    pick = wrap(pick,role,cfg["phase_overhead"],None)
                requested, = arm.candidates()
                pick(arm,requested,"left",out/"whole_task").run()
            except Exception as error:
                arm.event("parked_phase_trial_stopped",error=str(error))
                raise
            finally:
                if arm.parking_engaged and not arm.report.get("held_fruit"):
                    arm.parking_fixture(False)
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root):
    from .collect import simulation_slot

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for j in cfg["jobs"]:
            out = root/f"{j['tree']}_{j['role']}"
            done = out.with_suffix(".exit.json")
            if done.exists():
                continue
            args = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out),
                    "--tree",str(j["tree"]),"--role",j["role"]]
            print(json.dumps(dict(stage="start",tree=j["tree"],role=j["role"])),flush=True)
            with out.with_suffix(".log").open("x",buffering=1) as log:
                code = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            save(done,dict(code=code,argv=args))
            print(json.dumps(dict(tree=j["tree"],role=j["role"],code=code)),flush=True)


def audit(root):
    source = root/"protocol.json"
    p = read(source)
    signed = p["inputs"] | fingerprints([source,Path(__file__),Path(__file__).with_name("orchard_phase_native_evidence.py")])
    require_hashes(signed)
    rows = []
    for j in p["jobs"]:
        run = root/f"{j['tree']}_{j['role']}"
        trace = run/"harvest.json"
        end = run.with_suffix(".exit.json")
        signed |= fingerprints([end,run.with_suffix(".log")])
        status = read(end)["code"]
        row = j | dict(exit_code=status,scope="parked only")
        if trace.is_file():
            doc = read(trace)
            signed |= fingerprints([trace])
            retry = validate_retry(doc,dict(phase_role=j["role"],phase_overhead=p["phase_overhead"]),signed,None)
            es = doc["events"]
            complete = unique(es,"vla_task_completed")
            deposit = unique(es,"fruit_deposited")
            contact = unique(es,"stem_detached_from_tree")
            first = next((q for q in es if q["event"]=="task_policy_step" and q["guard_state"]=="pregrasp"),None)
            item = complete["model"] if complete else None
            if complete and (status or not deposit or not contact or deposit["model"] != item or contact["model"] != item):
                raise ValueError("A reported parked success lacks its actual target contact/transfer")
            row |= dict(first=first,retry=retry,completed=bool(complete),deposited=bool(deposit),
                        error=next((q["error"] for q in reversed(es) if q["event"]=="parked_phase_trial_stopped"),None))
        rows.append(row)
    save(root/"verified.json",dict(inputs=signed,rows=rows,scope=p["scope"]))
    print(json.dumps([{k:r.get(k) for k in ("tree","role","completed","deposited","error")} |
                      dict(triggered=bool(r.get("retry"))) for r in rows]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for k in ("bank","root","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    p.add_argument("--role",choices=ROLES)
    a = p.parse_args()
    if a.action == "freeze" and a.bank:
        freeze(a.bank,a.root)
    elif a.action == "run" and a.output and a.tree is not None and a.role:
        run(a.root,a.tree,a.role,a.output)
    elif a.action == "batch":
        batch(a.root)
    elif a.action == "audit":
        audit(a.root)
    else:
        p.error("Specify the frozen phase-error cases or a registered output")
