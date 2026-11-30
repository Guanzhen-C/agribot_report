"""Freeze independent branch topologies on the unchanged native orchard terrain."""

import argparse
import copy
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .terrain_replay import registered_mesh


SCHEMA = "unseen-orchard-branch-topology-benchmark-v1"
LAYOUTS = (("central_leader",253109,10000,.11),("open_v",473288,20000,-.17))
LIMITS = (5.,36.,3.,31.)
STEM_M = .04
SCENE_FILES = ("vehicle.urdf","vehicle.sdf","rdk/arm_moveit.yaml","rdk/nav2.yaml")


class Mesh:
    def __init__(self):
        self.vertices,self.faces=[],[]

    def surface(self,verts,faces):
        n=len(self.vertices)
        self.vertices.extend(np.asarray(verts,dtype=float).tolist())
        self.faces.extend([[n+i for i in face] for face in faces])

    def tube(self,start,end,r0,r1,count=10):
        a,b=np.asarray(start),np.asarray(end)
        direction=b-a
        if np.linalg.norm(direction)<1e-5 or min(r0,r1)<=0.:
            raise ValueError("Cannot form a degenerate branch")
        direction/=np.linalg.norm(direction)
        reference=np.eye(3)[int(np.argmin(abs(direction)))]
        u=np.cross(direction,reference)
        u/=np.linalg.norm(u)
        v=np.cross(direction,u)
        ring=[math.cos(i*math.tau/count)*u+math.sin(i*math.tau/count)*v for i in range(count)]
        vertices = [*(a+r0*np.asarray(ring)),*(b+r1*np.asarray(ring)),a,b]
        faces=[]
        for i in range(count):
            j=(i+1)%count
            faces.extend(((i,j,i+count),(j,j+count,i+count),(count*2,j,i),(count*2+1,i+count,j+count)))
        self.surface(vertices,faces)

    def leaf(self,center,rotation,length,width):
        local=np.array([[-length,0.,0.],[0.,-width,-.14*width],[length,0.,0.],
                        [0.,width,-.14*width],[0.,0.,.22*width]])
        faces=[(0,1,4),(1,2,4),(2,3,4),(3,0,4)]
        self.surface(rotation.apply(local)+center,[*faces,*(f[::-1] for f in faces)])

    def write(self,path):
        if not self.vertices or not self.faces:
            raise ValueError("Expected both branch mesh vertices and triangles")
        with path.open("x") as out:
            for v in self.vertices:
                out.write("v %.8f %.8f %.8f\n"%tuple(v))
            for a,b,c in self.faces:
                out.write(f"f {a+1} {b+1} {c+1}\n")


def polar(length,angle,height):
    return np.array([length*math.cos(angle),length*math.sin(angle),height])


def make_tree(kind,rng,base,bearing,wood,foliage):
    sway=polar(rng.uniform(.018,.085),bearing+rng.uniform(-.8,.8),0.)
    top=rng.uniform(1.32,1.64)
    trunk=np.array([base+[0.,0.,-.035],base+sway*.28+[0.,0.,.38],
                    base+sway*.59+[0.,0.,.78],base+sway+[0.,0.,top]])
    for a,b,r0,r1 in zip(trunk[:-1],trunk[1:],(.060,.052,.039),(.052,.039,.019),strict=True):
        wood.tube(a,b,r0,r1)
    if kind=="central_leader":
        # Alternating laterals originate low on a continuous central axis.
        limbs=[(.48,.55,-1.),(.62,.68,1.),(.76,.54,-1.),(.89,.43,1.),(1.07,.35,-1.)]
    elif kind=="open_v":
        # Two scaffold arms and outward spurs, rather than rotated leader branches.
        limbs=[(.33,.48,-1.),(.40,.53,1.),(.72,.64,-1.),(.81,.61,1.),(.91,.56,-1.)]
    else:
        raise ValueError("Unknown frozen training form")
    anchors,scaffold=[],{}
    for i,(h,length,side) in enumerate(limbs):
        theta=bearing+side*math.pi/2+rng.uniform(-.39,.39)
        q=base+sway*(h/top)+[0.,0.,h+rng.uniform(-.042,.042)]
        if kind=="open_v" and side in scaffold:
            q=scaffold[side].copy()
        delta_m=rng.uniform(.88,1.16)*length
        rise=(rng.uniform(.28,.43) if kind=="open_v" and i<2 else rng.uniform(.03,.22))
        tip=base+polar(delta_m,theta,h+rise)
        bend=q+.47*(tip-q)+polar(rng.uniform(.015,.055),theta+.7,rng.uniform(-.012,.052))
        wood.tube(q,bend,.036 if i<2 else .023,.018)
        wood.tube(bend,tip,.018,.008)
        if kind=="open_v" and i<2:
            scaffold[side]=q+.46*(tip-q)
        if i in (0,1,2):
            anchor=tip+polar(rng.uniform(.045,.082),theta+rng.uniform(-.28,.28),-rng.uniform(.028,.069))
            wood.tube(tip,anchor,.009,.0048)
            anchors.append(anchor)
        for _ in range(23 if i<3 else 28):
            d=tip-bend
            c=bend+rng.uniform(.40,1.48)*d+rng.uniform([-.11,-.12,.03],[.11,.12,.24])
            att=Rotation.from_euler("xyz",rng.uniform([-.7,-.64,-math.pi],[.7,.64,math.pi]))
            foliage.leaf(c,att,rng.uniform(.025,.061),rng.uniform(.012,.028))
    return anchors
def visual_mesh(node,name,path,color):
    mesh=node.find(f"visual[@name='{name}']/geometry/mesh")
    mesh.find("uri").text="file://"+str(path)
    visual=node.find(f"visual[@name='{name}']")
    material=visual.find("material")
    if material is None:
        material=ET.SubElement(visual,"material")
    for key,value in (("ambient",color),("diffuse",color),("specular",".10 .10 .10 1")):
        child=material.find(key)
        if child is None:
            child=ET.SubElement(material,key)
        child.text=value


def original_template(world):
    link=world.find("model[@name='orchard_background_apples']/link")
    apple=copy.deepcopy(link.find("visual[@name='background_0_apple']"))
    stem=copy.deepcopy(link.find("visual[@name='background_0_stem']"))
    moving=world.find("model[@name='harvest_apple_1']")
    for node in link.findall("visual"):
        link.remove(node)
    for model in world.findall("model"):
        if model is not moving and (model.get("name","").startswith(("harvest_apple_","oak_tree","pine_tree")) or
                                    model.get("name")=="polaris_ranger_ev"):
            world.remove(model)
    return link,apple,stem,moving


def put_fruit(link,apple,stem,site,anchor,yaw):
    transform=[*anchor[:2],anchor[2]-STEM_M,0.,0.,yaw]
    for label,ref,dz in (("apple",apple,0.),("stem",stem,STEM_M/2.)):
        visual=copy.deepcopy(ref)
        visual.set("name",f"{site}_{label}")
        pose=list(transform)
        pose[2]+=dz
        visual.find("pose").text=" ".join(map(str,pose))
        link.append(visual)
    return transform


def layout(root,original,map_config,old_inputs,spec):
    kind,seed,offset,bearing=spec
    native=Path(original["source"])
    ground_file,ground,_=registered_mesh(native/"world.sdf",native/"vehicle.sdf")
    rng=np.random.default_rng(seed)
    wood,leaves=Mesh(),Mesh()
    tree=ET.parse(native/"world.sdf")
    world=tree.find("world")
    link,apple,stem,moving=original_template(world)
    rows,sites=[],[]
    for i,(x,y) in enumerate(itertools.product((9.4,15.6,22.1,28.5),(7.8,16.2,24.8))):
        xy=Rotation.from_euler("z",bearing).apply([x-18.8,y-16.4,0.])[:2]+[18.8,16.4]+rng.uniform(-.32,.32,2)
        base=np.array([*xy,ground.height(xy)])
        anchors=make_tree(kind,rng,base,bearing+rng.uniform(-.11,.11),wood,leaves)
        targets=[]
        for a in anchors:
            site=f"background_{len(sites)}"
            socket=put_fruit(link,apple,stem,site,a,rng.uniform(-math.pi,math.pi))
            sites.append(dict(site=site,tree=offset+i,split="test",socket_pose=socket,branch_anchor=a.tolist(),stem_m=STEM_M))
            targets.append(site)
        rows.append(dict(tree=offset+i,sites=targets,center=base.tolist()))
    xy=np.array([32.1,26.4])
    template_anchor=make_tree(kind,rng,np.array([*xy,ground.height(xy)]),bearing,wood,leaves)[1]
    socket=[*template_anchor[:2],template_anchor[2]-STEM_M,0.,0.,0.]
    moving.find("pose").text=" ".join(map(str,socket))
    sites.append(dict(site="harvest_apple_1",tree=offset+99,split="context",socket_pose=socket,
                      branch_anchor=template_anchor.tolist(),stem_m=STEM_M))
    root.mkdir(exist_ok=False,parents=True)
    scene=root/"scene"
    rdk=scene/"rdk"
    rdk.mkdir(parents=True)
    wood_asset,leaf_asset=root/"branches.obj",root/"foliage.obj"
    wood.write(wood_asset)
    leaves.write(leaf_asset)
    body=world.find("model[@name='orchard_geometry']/link")
    visual_mesh(body,"trunks",wood_asset,".30 .19 .115 1")
    visual_mesh(body,"leaves",leaf_asset,".22 .407 .132 1")
    body.find("collision[@name='trunks_collision']/geometry/mesh/uri").text="file://"+str(wood_asset)
    world_path=scene/"world.sdf"
    tree.write(world_path,encoding="utf-8")
    for relat in SCENE_FILES:
        (scene/relat).symlink_to(native/relat)
    mission=read(native/"rdk/mission.json")
    mission.update(apples=[socket[:3]],branch_anchors=[template_anchor.tolist()],grasp_targets=[
                  [*socket[:2],socket[2]+.02]],fruit_socket_to_branch_m={"harvest_apple_1":STEM_M},
                  can_required_for_motion=False,hpm6750_enabled=False,scope="held-out local software orchard only")
    save(rdk/"mission.json",mission)
    cache=root/"wood.json"
    save(cache,dict(source_sha256=file_hash(wood_asset),vertices_in_world=wood.vertices,triangles=wood.faces))
    seed_map=Grid.read(Path(map_config["full_map"]))
    r=seed_map.config["resolution"]
    x0,x1,y0,y1=LIMITS
    config=seed_map.config|dict(image="map.pgm",origin=[x0,y0,0.],mode="trinary")
    path=rdk/"map.yaml"
    with path.open("x") as handle:
        yaml.safe_dump(config,handle,sort_keys=False)
    pixels=Image.new("L",(round((x1-x0)/r),round((y1-y0)/r)),254 if not config["negate"] else 0)
    image=rdk/"map.pgm"
    pixels.save(image)
    base=Grid.read(path)
    overlay,note=base.collision_projection(wood.vertices,wood.faces,WOOD_BAND)
    overlay.save(image)
    mp=root/"map_protocol.json"
    save(mp,dict(full_map=str(path),map_yaml_sha256=file_hash(path),map_image_sha256=file_hash(image),
                 limits=LIMITS,wood_overlay=note))
    watched=[cache,wood_asset,leaf_asset,ground_file,world_path,path,image,mp,rdk/"mission.json",
             *(scene/s for s in SCENE_FILES)]
    states=fingerprints(watched)
    signed=states|old_inputs|fingerprints([Path(__file__)])
    cat=root/"catalog.json"
    save(cat,dict(schema=SCHEMA,source=str(scene),wood_cache=str(cache),sites=sites,fingerprints=states,
                  layout=kind,seed=seed,groups=rows,scope="Independent synthetic structure, not a real orchard benchmark."))
    print(json.dumps(dict(layout=kind,trees=len(rows),fruits=len(sites)-1,context=1,
          wood_faces=len(wood.faces),foliage_faces=len(leaves.faces),occupied_pixels=note["newly_blocked_free_pixels"])),flush=True)
    save(root/"layout.json",dict(schema=SCHEMA,inputs=signed|fingerprints([cat]),layout=kind,seed=seed,tree_rows=rows,
         catalogue=str(cat),map_protocol=str(mp),policy_outcomes_observed=False,
         scope="Independent test-only branch structure and row layout; retains native ground, arm, optics and apple assets."))
    return root/"layout.json"


def freeze(discovery,map_config,output):
    orig=read(discovery/"design.json")
    require_hashes(orig["inputs"])
    native=Path(orig["catalogue"])
    original=read(native)
    require_hashes(original["fingerprints"])
    signed=fingerprints([Path(__file__),native,discovery/"design.json",map_config])
    output.mkdir(exist_ok=False)
    paths=[layout(output/spec[0],original,read(map_config),signed,spec) for spec in LAYOUTS]
    save(output/"locked.json",dict(schema=SCHEMA,inputs=signed|fingerprints(paths),
         layouts=[str(p) for p in paths],target_trees=24,nominal_fruits=72,policy_outcomes_observed=False,
         scope="Disjoint layout families, fixed seeds, native mounted rig. No training or policy outcome access."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("discovery","map","output"):
        p.add_argument("--"+arg,type=lambda x:Path(x).resolve(),required=True)
    a=p.parse_args()
    freeze(a.discovery,a.map,a.output)
