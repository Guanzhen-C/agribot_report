"""Measure branch alternatives from one physically settled arm and one target."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import words
from task_vla_rollout import quaternion, xyz
from . import orchard_oblique_views as runner
from . import orchard_pose_conditioned_capture as capture
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_branch_view_capture import PROFILES, SCHEMA as STATIC, branch_mesh
from .orchard_branch_view_design import DESIGN_ADVANCE_M, SEED, design, stem_rays
from .orchard_phase_gate import trigger
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose
from .wood_visibility import WoodVisibility


SCHEMA = "same-measured-pose-physical-branch-probe-v1"
PROBE = "registered_optical_probe"
FIX_R = .0045
FIX_LENGTHS = (.028,.044)
FIXTURE = "paper_same_pose_branch"
STASH = (0.,0.,8.,0.,0.,0.,1.)


def freeze(static_lock, out):
    source = read(static_lock)
    if source["schema"]!=STATIC:
        raise ValueError("Require the preexisting matched tree enrollment")
    files = source["inputs"]|fingerprints([static_lock,Path(__file__)])
    require_hashes(files)
    selected = [j for j in source["jobs"] if j["profile"]=="clear"]
    jobs = []
    for j in selected:
        tree = j["tree"]
        profiles = sorted(PROFILES,key=lambda s:digest(SEED,"same-pose-profile",tree,s))
        order = sorted(runner.MENU,key=lambda s:digest(SEED,"same-pose-view",tree,s))
        # Same order for all profiles of the same tree; between trees it is counterbalanced.
        contexts = [dict(index=i,profile=s,advance_m=DESIGN_ADVANCE_M,order=order) for i,s in enumerate(profiles)]
        jobs.append({k:v for k,v in j.items() if k not in ("fixture","anchor","profile")} |
                    dict(id=j["id"].removesuffix("_clear"),contexts=contexts))
    jobs.sort(key=lambda j:digest(SEED,"acquire pose",j["tree"]))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",source|dict(schema=SCHEMA,inputs=files,jobs=jobs,offsets_m=[DESIGN_ADVANCE_M],
         scope="Controlled fixture moves only before approach, never during a measured observation/action. "
               "Investigative menu is always sampled; no native approval causes grasp or base motion. "
               "Optical assignments use current geometry only, independent of model scores."))
    print(json.dumps(dict(trees=[j["tree"] for j in jobs],contexts=sum(len(j["contexts"]) for j in jobs))),flush=True)


def fixture_name(length):
    return f"{FIXTURE}_{round(1000*length)}"


def stash_fixtures(world_path):
    if world_path.is_symlink():
        raise RuntimeError("Use only a private generated scene")
    doc = ET.parse(world_path)
    world = doc.find("world")
    for i,length in enumerate(FIX_LENGTHS):
        name=fixture_name(length)
        model = ET.fromstring(f"""<model name="{name}"><static>true</static><pose>0 {i} 8 0 0 0</pose>
          <link name="twig"><collision name="wood"><geometry><cylinder><radius>{FIX_R}</radius>
          <length>{length}</length></cylinder></geometry></collision><visual name="wood"><geometry>
          <cylinder><radius>{FIX_R}</radius><length>{length}</length></cylinder></geometry><material>
          <ambient>.24 .16 .08 1</ambient><diffuse>.31 .22 .12 1</diffuse></material></visual></link></model>""")
        world.append(model)
    doc.write(world_path,encoding="utf-8")


def position_fixture(arm,name,state):
    from agribot_hil_apple.harvest import pose
    from gazebo_msgs.msg import EntityState
    from gazebo_msgs.srv import GetEntityState, SetEntityState

    new = EntityState(name=name,reference_frame="world",pose=pose(state[:3],state[3:]))
    changed = arm.call("/gazebo/set_entity_state",SetEntityState,SetEntityState.Request(state=new))
    if not changed.success:
        raise RuntimeError("Gazebo did not move the requested experimental twig")
    got = arm.call("/gazebo/get_entity_state",GetEntityState,GetEntityState.Request(name=name,reference_frame="world"))
    if not got.success:
        raise RuntimeError("No authoritative twig pose returned by Gazebo")
    p = [*xyz(got.state.pose.position),*quaternion(got.state.pose.orientation)]
    if max(pose_gap(p,state))>1e-6:
        raise RuntimeError("Gazebo collision fixture did not reach the assigned pose")
    return p


def planning_fixture(arm, name, placement, base):
    from geometry_msgs.msg import Point
    from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from shape_msgs.msg import Mesh, MeshTriangle
    from agribot_hil_apple.harvest import pose, world_to_base
    from .contact_trial import VALIDATION_GROUP

    obj = CollisionObject(id=name,operation=CollisionObject.REMOVE)
    obj.header.frame_id = "base_link"
    if placement is not None:
        v,t = branch_mesh(placement)
        points = world_to_base(v,base)
        obj.operation = CollisionObject.ADD
        obj.meshes = [Mesh(vertices=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in points],
                           triangles=[MeshTriangle(vertex_indices=tri) for tri in t.tolist()])]
        obj.mesh_poses = [pose([0.,0.,0.])]
    result = PlanningScene()
    result.world.collision_objects.append(obj)
    arm.apply_scene(result)
    request = GetPlanningScene.Request(components=PlanningSceneComponents(
                  components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))
    world = arm.call("/get_planning_scene",GetPlanningScene,request).scene.world.collision_objects
    actual = [o for o in world if o.id==name]
    if placement is None:
        if actual:
            raise RuntimeError("The old collision fixture is still present")
        return None
    if len(actual)!=1 or len(actual[0].meshes)!=1:
        raise RuntimeError("Did not observe the corresponding planning-scene branch")
    observed = np.array([[v.x,v.y,v.z] for v in actual[0].meshes[0].vertices])
    actual_base = np.asarray(xyz(actual[0].mesh_poses[0].position))
    actual_q = Rotation.from_quat(quaternion(actual[0].mesh_poses[0].orientation))
    if observed.shape!=points.shape or not np.allclose(actual_q.apply(observed)+actual_base,points,atol=1e-7,rtol=0):
        raise RuntimeError("The MoveIt collider differs from the physical world twig")
    checked = arm.call("/check_state_validity",GetStateValidity,GetStateValidity.Request(
                       robot_state=arm.state(),group_name=VALIDATION_GROUP))
    if not checked.valid:
        raise RuntimeError("Experimental twig would collide with the current open arm")
    return dict(vertices=len(points),triangles=len(t),open_arm_valid=True)


def probe(arm,pick,policy,job,out):
    from .contact_trial import socket

    live = arm.wait_observation()
    base = live["base_in_world"]
    fruit, = [v for v in live["fruits"] if v["model"]==pick.model]
    body = np.r_[pick.target,pick.q]
    canonical_world = np.asarray(compose(base,body))
    cat = read(Path(job["catalogue"]))
    native = read(Path(cat["wood_cache"]))
    wood = WoodVisibility(np.asarray(native["vertices_in_world"])[np.asarray(native["triangles"])])
    stem0 = socket(live,pick.model)
    length = fruit.get("socket_to_branch_m",.04)
    stem = stem_rays(stem0,Rotation.from_quat(fruit["orientation_in_world"]),length)
    proposal = design(canonical_world,stem,wood)
    names = set(proposal["proposals"])
    shapes = {(m["radius_m"],m["length_m"]) for m in proposal["proposals"].values()}
    usable = names=={"minus","plus"} and len(shapes)==1 and all(r==FIX_R and l in FIX_LENGTHS for r,l in shapes)
    save(out/"measured_geometry.json",dict(tree=job["tree"],base=base,canonical=body.tolist(),stem_points=stem.tolist(),
                   fixture_geometry=proposal,eligible_pair=usable,socket=stem0))
    active = None
    plan,event = arm.cartesian,arm.event
    i = 0
    done = False
    destination = capture.origin_at(body,DESIGN_ADVANCE_M)

    def clear():
        nonlocal active
        if active is not None:
            name, length = active
            stow = list(STASH)
            stow[1] = FIX_LENGTHS.index(length)
            position_fixture(arm,name,stow)
            planning_fixture(arm,name,None,base)
            active = None

    def before_approach(start, goal):
        nonlocal active,done
        here = [*xyz(goal.position),*quaternion(goal.orientation)]
        if not done and i<len(job["contexts"]) and max(pose_gap(here,destination))<1e-6:
            done = True
            clear()
            c = job["contexts"][i]
            side = c["profile"]
            placed = None
            receipt = None
            if side!="clear":
                if not usable:
                    raise RuntimeError("No equal-size, opposite-side geometry at the measured park")
                if not arm.parking_engaged:
                    raise RuntimeError("Never move an experimental fixture until the actual vehicle is parked")
                placed = proposal["proposals"][side]
                length = placed["length_m"]
                name = fixture_name(length)
                active = name,length
                receipt = planning_fixture(arm,name,placed,base)
                seen = position_fixture(arm,name,placed["pose"])
                if (math.dist(socket(arm.wait_observation(),pick.model),stem0)>.001 or
                        not arm.parking_engaged):
                    raise RuntimeError("Twig placement disturbed the registered fruit or parked body")
                receipt.update(model=name,observed=seen)
            event("matched_branch_ready",index=i,profile=side,planned=placed,receipt=receipt)
        return plan(start,goal)

    def next_profile(kind,**values):
        nonlocal i,done
        event(kind,**values)
        if kind=="pose_conditioned_context":
            i += 1
            done = False

    old_trigger = capture.trigger
    arm.cartesian,arm.event,capture.trigger = before_approach,next_profile,probe_reason
    try:
        return capture.measure(arm,pick,policy,job,out)
    finally:
        arm.cartesian,arm.event,capture.trigger = plan,event,old_trigger
        clear()


def probe_reason(action,margin):
    return trigger(action,margin) or PROBE


@contextmanager
def install():
    import full_local

    original = runner.SCHEMA,runner.measure,runner.__spec__,full_local.prepare
    prepare = full_local.prepare

    def world(source,scene,*args,**kwargs):
        manifest = prepare(source,scene,*args,**kwargs)
        stash_fixtures(scene/"world.sdf")
        return manifest

    runner.SCHEMA,runner.measure,runner.__spec__,full_local.prepare = SCHEMA,probe,__spec__,world
    try:
        yield
    finally:
        runner.SCHEMA,runner.measure,runner.__spec__,full_local.prepare = original


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for name in ("root","previous"):
        p.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    else:
        with install():
            if a.action=="batch":
                runner.batch(a.root)
            elif a.action=="run" and a.job:
                runner.run(a.root,a.job)
            else:
                p.error("Supply the original registry or a selected job")
