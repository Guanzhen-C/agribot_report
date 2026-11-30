"""Execute the frozen learned view policy only at a repeatedly measured new parking station."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_four_wheel_brake as brake
from . import orchard_matched_fixture_capture as capture
from . import orchard_mobile_scout as mobile
from . import orchard_mobile_reserved_parking as parked
from . import orchard_station_qualification as trial
from . import orchard_station_reissue as reissue
from .anchored_reach import transport_angle
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_fixture_feasibility import FIXTURE_ID, collision_fixture
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


REVISION = "fixed-world-branch-live-approach-v85"


def freeze(old, root):
    files = [old/name for name in ("geometry.json", "verified_stops.json", "arm_actual.json")]
    g, stops, checked = map(read, files)
    for data in (g, stops, checked):
        require_hashes(data["inputs"])
        if data["schema"] != trial.SCHEMA:
            raise ValueError("Expected the registered station study")
    available = {}
    for row in checked["rows"]:
        if row["planned"] and row["station"] in stops["stable_repeats"]:
            available.setdefault(row["station"], []).append(row)
    chosen = next((r for r in g["candidates"]
                   if {a["repeat"] for a in available.get(r["id"], [])} == set(trial.REPEATS)), None)
    if chosen is None:
        raise ValueError("No station stopped twice and certified both static twig conditions at both measured poses")
    selected = old/"probes"/chosen["id"]/"protocol.json"
    parent = read(selected)
    require_hashes(parent["inputs"])
    signed = (g["inputs"] | stops["inputs"] | checked["inputs"] |
              parent["inputs"] | fingerprints([*files, selected, Path(__file__)]))
    root.mkdir(parents=True, exist_ok=False)
    info = parent["wheel_brake_study"] | dict(mode="native_full",
                trial_order=[(p,p,True) for p in parent["profiles"]])
    save(root/"protocol.json", parent | dict(wheel_brake_study=info, inputs=signed,
         fixed_world_revision=REVISION, world_approach=g["world_approach"],
         qualified_station=chosen["id"], qualification=str(old),
         measured_arm_cases=available[chosen["id"]],
         scope="Same fixed-world twig and fruit; replan the approach in actual chassis coordinates; keep the entire frozen VLA"))
    print(json.dumps(dict(station=chosen["id"], park=chosen["park"], world_approach=g["world_approach"])),flush=True)


def fixed_body(file, placement):
    """Instantiate the test branch at its archived world pose from the first physics tick."""
    old_twig(file, placement)
    doc = ET.parse(file)
    node = doc.find(f"world/model[@name='{FIXTURE_ID}']/pose")
    pose = placement["pose"]
    rpy = Rotation.from_quat(pose[3:]).as_euler("xyz")
    node.text = " ".join(map(str,[*pose[:3],*rpy]))
    doc.write(file,encoding="utf-8")


old_twig = capture.twig_world


def certify_fixture(actor, role, placement, base):
    from gazebo_msgs.srv import GetEntityState
    from moveit_msgs.msg import PlanningScene, PlanningSceneComponents, PlanningSceneWorld
    from moveit_msgs.srv import GetPlanningScene
    from .chain_oracle import pose_parts

    arm = actor.arm
    arm.apply_scene(PlanningScene(world=PlanningSceneWorld(collision_objects=[collision_fixture(placement,base)])))
    req = GetPlanningScene.Request(components=PlanningSceneComponents(
        components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))
    obj, = [p for p in arm.call("/get_planning_scene",GetPlanningScene,req).scene.world.collision_objects if p.id==FIXTURE_ID]
    if (obj.header.frame_id!="base_link" or len(obj.primitives)!=1 or len(obj.primitive_poses)!=1 or
            not np.allclose(obj.primitives[0].dimensions,[placement["length_m"],placement["radius_m"]],rtol=0,atol=1e-9)):
        raise RuntimeError("Static world fixture was not represented in collision planning")

    def parts(p):
        xyz, q = pose_parts(p)
        return [*xyz.tolist(),*q.as_quat().tolist()]

    included = compose(base,compose(parts(obj.pose),parts(obj.primitive_poses[0])))
    got = arm.call("/gazebo/get_entity_state", GetEntityState,
                   GetEntityState.Request(name=FIXTURE_ID,reference_frame="world"))
    if not got.success:
        raise RuntimeError("Could not verify the fixed-world twig in Gazebo")
    actual = parts(got.state.pose)
    if any(max(pose_gap(p,placement["pose"]))>1e-6 for p in (included,actual)):
        raise RuntimeError("Original branch position differs from the physical or collision scene")
    actor.checked()
    arm.event("fixed_world_collision_witness",profile=role,actual=actual,collision=included,
              declared=placement["pose"],world_motion_commanded=False)
    return actual


def actor_factory(old, cfg, world):
    def build(original, native, role, out, optics):
        parent = old(original,native,role,out,optics)

        class WorldAnchored(parent):
            def add_fixture(self):
                from .chain_oracle import frame_at_grasp
                from .chain_sweep import PREGRASP_DISTANCE
                from .orchard_anchor_route_bank import STAGE_M

                arm,chain = self.arm,self.paper_chain
                obs = arm.wait_observation()
                arm.environment(obs)
                oracle = chain.checks
                oracle.inspect_start(arm.state())
                oracle.target,oracle.grasp,oracle.stem,_ = chain.read_target(self.model)
                base = obs["base_in_world"]
                native["approach_angle"] = transport_angle(world,base,oracle.grasp,oracle.shoulder,oracle.stem)
                direction,quat = frame_at_grasp(oracle.grasp,oracle.shoulder,oracle.stem,*native["approach_angle"])
                origin = [*(oracle.grasp-(PREGRASP_DISTANCE-STAGE_M)*direction).tolist(),*quat]
                terminal = [*oracle.grasp.tolist(),*quat]
                delta,turn = pose_gap(compose(base,origin),native["reference_world_origin"])
                if delta>.006 or turn>.03:
                    raise RuntimeError("Live fruit-relative staging exceeds the original world envelope")
                shape = native["physical_profiles"][role]
                actual = certify_fixture(self,role,shape,base)
                native["expected"].update(base=base,origin=origin,terminal=terminal)
                self.fixture_installed = True
                arm.event("native_scout_fixture",profile=role,measured_pose=actual,source_shape=shape,
                          translation_m=delta,rotation_rad=turn,local_angle=native["approach_angle"],
                          measured_base=base,station=cfg["qualified_station"],fixed_world=True)

        return WorldAnchored

    return build


def arrival(original):
    def require_rest(self,name,target,previous,**options):
        pose = original(self,name,target,previous,**options)
        if name != trial.PHASE:
            return pose
        first, _ = self.bridge.sample()
        self.wait_sim(trial.WINDOW_S+.15)
        final, _ = self.bridge.sample()
        if not first or not final or final.stamp_ns-first.stamp_ns<trial.WINDOW_S*1e9:
            raise RuntimeError("Insufficient unrestrained arrival receipts")
        with (self.output/"nav_truth.jsonl").open() as rows:
            trace = [json.loads(line) for line in rows if line.endswith("\n")]
        ends = dict(first_s=first.stamp_ns/1e9,last_s=final.stamp_ns/1e9,start_pose=first.pose,end_pose=final.pose)
        evidence = trial.settled(trace,ends)
        self.event("fixed_world_station_rechecked",phase=name,evidence=evidence)
        if not evidence or not evidence["passed"]:
            raise RuntimeError("Physical rest was not sustained for a full arrival window")
        return list(final.pose)

    return require_rest


def worker(root, run):
    from . import mobile_trial

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("fixed_world_revision")!=REVISION or run not in cfg["profiles"]:
        raise ValueError("Use a signed fixed-world transfer")
    build = actor_factory(mobile.native.actor,cfg,cfg["world_approach"])
    # Existing V81 wrapper still checks the native VLA DETACH vote and actual bilateral support.
    with (patch.object(brake.descent.spawn,"worker",parked.worker),
          patch.object(mobile,"modelled_spawn",trial.initial_height),
          patch.object(trial,"save",reissue.replacement(root,run)),
          patch.object(capture,"twig_world",fixed_body),
          patch.object(mobile.native,"actor",build),
          patch.object(mobile_trial.MobilePick,"arrived",arrival(mobile_trial.MobilePick.arrived))):
        brake.worker(root,run,root/run)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for key in ("old","root"):
        parser.add_argument("--"+key,type=lambda value:Path(value).resolve(),required=key=="root")
    parser.add_argument("--run")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        if read(a.root/"protocol.json").get("fixed_world_revision")!=REVISION:
            raise ValueError("Unverified mobile station")
        with patch.object(brake,"__spec__",__spec__):
            brake.record(a.root)
    else:
        worker(a.root,a.run)
