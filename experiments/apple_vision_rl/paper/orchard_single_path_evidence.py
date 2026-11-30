"""Audit one-candidate feasibility without representing it as a neural ranking."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_depth_parallax_policy import TIME_PRICE
from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
from .orchard_factorized_schedule import choice
from .orchard_guarded_handoff import ACTION_SOURCE
from .orchard_guarded_mobile import evidence as open_evidence
from .orchard_oblique_mobile import METHOD, SCHEDULE, WRIST_MODE, out_path
from .orchard_pre_exposure_schedule import MAX_AGE_NS, PREVIEW_MARGIN_S, remaining
from .orchard_same_pose_branch_evidence import shapes
from .orchard_schedule_evidence import forecast_evidence, scheduled_evidence
from .orchard_single_terminal_path import AUTHORITY, best, predicted_cost, sole
from .stem_match_plan import pose_gap
from .stem_transport_data import FULL_M, rgbd


def synced(events,path,files):
    r = unique(events,"native_optical_joint_sync",frame=path,accepted=True)
    if not r:
        raise ValueError("Camera data lacks its original accepted joint synchronization")
    require_hashes({path:r["sha256"]})
    files[path] = r["sha256"]
    f = rgbd(Path(path))
    if f["stamp"]!=r["depth_stamp_ns"]:
        raise ValueError("The original synchronized stamp differs from the raw depth stream")
    return f


def verify_single(events,job,handoff,files):
    declared = unique(events,"guarded_sole_terminal_direction")
    if declared is None:
        return None
    reject = unique(events,"online_terminal_forecast_insufficient_actions")
    advanced = handoff["approved_advance"]
    permit,stroke = handoff["permit"],handoff["stroke"]
    q = sole(reject["records"]) if reject else None
    if (job["arm"]!="sole_path" or not q or not permit or not stroke or not advanced or
            advanced.get("action_source")!=ACTION_SOURCE or declared["rank_source"]!=AUTHORITY or
            declared["step"]!=advanced["step"] or declared["model"]!=advanced["model"] or
            q["index"]!=declared["index"] or q["world_direction"]!=declared["world_direction"] or
            len(reject["records"])!=declared["bank_size"] or
            unique(events,"online_terminal_forecast_choice") is not None or
            stroke["sim_time"]>reject["sim_time"] or reject["sim_time"]>declared["sim_time"]):
        raise ValueError("The one-direction path is not an original measured, separate fallback decision")
    if len(declared["early_frames"])!=2 or permit["raw"] not in declared["early_frames"]:
        raise ValueError("Retain the original canonical reference and one genuinely fresh midpoint")
    require_hashes(declared["early_frames"])
    f = [synced(events,p,files) for p in declared["early_frames"]]
    f.sort(key=lambda r:r["stamp"])
    if ([w["stamp"] for w in f]!=declared["RGBD_stamps_ns"] or not f[0]["stamp"]<f[1]["stamp"] or
            Path(f[1]["path"]).stem.split("_forecast_canonical_mid")[-1] or
            f[0]["path"]!=permit["raw"] or pose_gap(f[1]["base"],f[0]["base"])[0]>.004):
        raise ValueError("The later frame is not the genuinely moved midpoint of this permit")
    plan = unique(events,"guarded_fresh_anchor_plan")
    schedule = unique(events,"orchard_pre_exposure_schedule")
    applied = [e for e in events if e["event"]=="guarded_fresh_anchor_observed"]
    if not plan or plan["terminal_authority"]!=AUTHORITY:
        if schedule or applied:
            raise ValueError("A new anchor or terminal move ran without a verified route")
        return declared,plan,schedule,[],None
    selected = best(plan["options"])
    if selected!=plan["chosen"]:
        raise ValueError("The chosen trajectory does not reproduce on the admitted set")
    from scipy.spatial.transform import Rotation

    canon = np.asarray(plan["nominal"],dtype=float)
    grasp = canon[:3]+FULL_M*Rotation.from_quat(canon[3:]).apply([0.,0.,1.])
    for row in plan["options"].values():
        raw = synced(events,row["source"],files)
        if raw["stamp"]>=round(plan["sim_time"]*1e9):
            raise ValueError("A post-plan exposure cannot influence the earlier choice")
        if row["result"]=="planning_veto":
            continue
        forecast = predicted_cost(raw,row["goals"],grasp,plan["body"])
        exact = choice(row["choices"],role=SCHEDULE)
        if abs(forecast-row["blocked"])>1e-9 or ((exact is not None)!=(row["result"]=="admitted")):
            raise ValueError("View visibility or whole-sequence timing failed to reproduce")
        for c in row["choices"]:
            if c["index"]!=q["index"] or c["direction"]!=q["world_direction"] or c["score"]!=0.:
                raise ValueError("An unobserved direction or learned rank slipped into the sole path planner")
            if c["certified"]:
                secs = remaining(row["second_s"],c["switch_s"],c["advance_s"])
                if c["labels"]!=[1]*4 or abs(c["remaining_s"]-secs)>1e-9 or (c["kind"]=="continue" and
                        (c["switch_s"] or c["continue_labels"]!=[1]*4)):
                    raise ValueError("The full rechecked temporal/physical chain changed")
        if exact is not None and (row["selected_chain"]!=exact or not math.isclose(row["value"],
                1.-forecast-TIME_PRICE*(row["first_s"]+exact["remaining_s"]),abs_tol=1e-9)):
            raise ValueError("Whole-chain selection does not follow the original deadline and observation score")
    if schedule:
        if (selected is None or schedule["rank_source"]!=AUTHORITY or
                schedule["chosen"]!=plan["options"][selected]["selected_chain"] or
                schedule["forecasts"]!=plan["options"][selected]["choices"] or
                schedule["provisional_second_s"]!=plan["options"][selected]["second_s"] or
                schedule["max_age_ns"]!=MAX_AGE_NS or schedule["preview_margin_s"]!=PREVIEW_MARGIN_S):
            raise ValueError("The execution again must match the chosen independently rechecked chain")
    for index,e in enumerate(applied):
        if index>=2 or schedule is None or selected is None:
            raise ValueError("Unexpected fresh landmark outside the checked schedule")
        pose = plan["options"][selected]["goals"][index]
        sample = synced(events,e["frame"],files)
        d,rad = pose_gap(pose,sample["tcp"])
        if (e["index"]!=index or e["stamp"]!=sample["stamp"] or e["goal"]!=pose or
                e["actual"]!=sample["tcp"] or d>.0015 or rad>.012 or e["stamp"]<=schedule["time_ns"]):
            raise ValueError("A marker or old view was substituted for a physically new independent landmark")
    with verify_role(SCHEDULE):
        _,executed = scheduled_evidence(events,dict(choice=q["index"]),[q|dict(learned_score=0.)])
    return declared,plan,schedule,applied,executed


def audit(root,out):
    from .chain_oracle import FINGERS
    from .contact_trial import VALIDATION_GROUP
    from .live_mechanical_audit import audit_one
    from .mobile_harvest_trials import checked
    from .orchard_terminal_live_trial import audit as terminal
    from .orchard_transfer_evidence import first_failure, material_check
    from .stem_transport_fit import get_terminal
    from .stem_view_result import audit as witness
    import torch
    import xml.etree.ElementTree as ET
    import yaml

    torch.set_num_threads(2)
    cfg = read(root/"protocol.json")
    files = cfg["inputs"]|fingerprints([root/"protocol.json",Path(__file__)])
    require_hashes(files)
    out.mkdir(parents=True,exist_ok=False)
    model = read(Path(cfg["model"]))
    route, = read(Path(cfg["route"]))["rows"]
    result = []
    for j in cfg["jobs"]:
        run = out_path(j)
        signed = j["inputs"]|fingerprints([run.with_suffix(s) for s in (".exit.json",".log")])
        require_hashes(signed)
        branch = Path(j["branch"])
        compare = read(branch/"comparison.json")
        reg, = compare["rows"]
        runtime = run.parent.parent
        actual, = checked(runtime)["trials"]
        hpath = run/"harvest.json"
        if not hpath.is_file():
            for f in (run/"bootstrap.log",run/"gazebo.log"):
                if f.is_file():
                    signed |= fingerprints([f])
            if read(run.with_suffix(".exit.json"))["code"]==0:
                raise ValueError("A run without a harvest trace cannot be considered successful")
            result.append(dict(job=j,phase="startup_or_ingress",full_task=False,run=str(run)))
            files |= signed
            continue
        hp = run/"scene/rdk/arm_moveit.yaml"
        srdf = yaml.safe_load(hp.read_text())["/**"]["ros__parameters"]["robot_description_semantic"]
        group, = ET.fromstring(srdf).findall(f"group[@name='{VALIDATION_GROUP}']")
        if (hp.is_symlink() or group.find("group[@name='arm']") is None or
                [v.attrib["name"] for v in group.findall("joint")]!=list(FINGERS)):
            raise ValueError("The physical validation scene is not the expected isolated arm-and-finger model")
        signed |= fingerprints([hp,run/"scene/world.sdf"])
        shapes(run/"scene/world.sdf")
        wrist = audit_one(runtime,j["tree"],WRIST_MODE,actual["archive"],signed)
        material_check(run,reg,wrist["process_exit"],signed)
        g = Path(actual["guard"])
        c = Path(read(g)["centering"])
        fit = Path(read(c)["fit"])
        late = Path(read(fit)["late"])
        signed |= fingerprints([g,c,fit,late])
        m = witness(run,wrist["process_exit"],j["site"],get_terminal(late),signed)
        h = read(hpath)
        events = h["events"]
        if h["vla"]["adapter_sha256"]!=files[cfg["adapter"]]:
            raise ValueError("A different VLA ran")
        mission = read(run/"mission.json")
        if mission["physical_can"] or mission["manifest"]["hpm6750_enabled"] or (
                mission["manifest"]["pickup_stops"][0]["park"]!=cfg["park"]):
            raise ValueError("This pilot must use the same parked private simulation target")
        for row,leg in zip(mission["navigation"],("ingress","egress")):
            if row["reference"]!=route[leg]["selected"]["path"]:
                raise ValueError("Different measured route in the comparison")
        cert = unique(events,"mobile_station_certificate_recheck")
        n = out/f"{j['id']}_native.json"
        phase = first_failure(m,wrist,cert)
        native = dict(view=wrist,mobile=m,status="tested",outcome=phase)
        save(n,dict(runs=[native],inputs=signed,scope=cfg["scope"]))
        t = out/f"{j['id']}_terminal.json"
        terminal(branch,n,t)
        signed |= read(t)["inputs"]|fingerprints([n,t])
        handoff = open_evidence(j,events,run,signed,model)
        evidence = verify_single(events,j,handoff,signed)
        single=landmarks=None
        applied=[]
        if evidence:
            single,landmarks,schedule,applied,act = evidence
        else:
            f,b = forecast_evidence(events,compare,signed)
            with verify_role(SCHEDULE):
                schedule,act = scheduled_evidence(events,f,b)
            planning(events,schedule,SCHEDULE)
        clocks = joined(events,signed)
        timing(events,schedule,clocks)
        phase_bits = stages(native,schedule,clocks)
        if m["full_task"] and (not act or not phase_bits["two_exposures"] or not handoff["fixture"] or
                not handoff["close"] or single and (len(applied)!=2 or not all(e["detected"] for e in applied))):
            raise ValueError("Physical completion is missing the original certified observations, trigger or closure")
        files |= signed
        result.append(dict(job=j,run=str(run),stage=phase,stages=phase_bits,error=m.get("error"),full_task=m["full_task"],
                           handoff=handoff,single=single,landmarks=landmarks,applied=applied,mobile=m))
    require_hashes(files)
    counts = {r:Counter(v.get("stage",v.get("phase")) for v in result if v["job"]["arm"]==r)
              for r in ("rank_gate","sole_path")}
    save(out/"verified.json",dict(rows=result,inputs=files,scope=cfg["scope"],counts=counts))
    print(json.dumps([dict(id=r["job"]["id"],full=r["full_task"],error=r.get("error"),
                          path=(r.get("single") or {}).get("index"),anchors=len(r.get("applied",[]))) for r in result]),flush=True)
