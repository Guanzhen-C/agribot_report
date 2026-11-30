"""Controlled view-dependent occlusions on the same native stem and checked arm library."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, words
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import CROP, STEM_RADIUS_M
from .terminal_view_capture import camera_session, compose, crop_world, take
from .terminal_view_labels import labels
from .terminal_view_forecast import uvz


SCHEMA="same-fruit-rendered-ray-occlusion-v1"
CARD="paper_canopy_mask"
SIZE_FIT=(.0014,.0078,.027)
SIZE_TEST=(.00165,.009,.024)
PROFILES=("higher_pitch","lower_pitch")
T=(.54,.61,.69,.75)
D=(-.004,-.002,0.,.002,.004)


def frame_for_card(camera, center):
    x=center-camera
    x/=np.linalg.norm(x)
    z=np.array([0.,0.,1.])-x*x[2]
    if np.linalg.norm(z)<.1:
        raise ValueError("Degenerate optical mask coordinate frame")
    z/=np.linalg.norm(z)
    y=np.cross(z,x)
    return Rotation.from_matrix(np.stack([x,y,z],axis=1))


def fraction_blocked(camera, targets, physical, rotation, dimensions):
    start=rotation.inv().apply(camera-physical)
    line=rotation.inv().apply(targets-camera)
    # Finite ray intersection, not a plane extending behind the fruit.
    u=np.divide(-start[0],line[:,0],out=np.full(len(targets),np.nan),where=np.abs(line[:,0])>1e-9)
    p=start+u[:,None]*line
    cross=(u>.02)&(u<.98)&(np.abs(p[:,1])<dimensions[1]/2)&(np.abs(p[:,2])<dimensions[2]/2)
    return float(np.mean(cross))


def exposed_rays(actions,base,site):
    fruit=np.asarray(site["socket_pose"][:3])
    rot=Rotation.from_euler("xyz",site["socket_pose"][3:])
    v=np.linspace(.004,site["stem_m"]-.001,48)
    phi=np.linspace(0.,2.*math.pi,9,endpoint=False)
    z,a=np.meshgrid(v,phi,indexing="ij")
    stem=fruit+rot.apply(np.stack((STEM_RADIUS_M*np.cos(a),STEM_RADIUS_M*np.sin(a),z),axis=-1).reshape(-1,3))
    results=[]
    for action in actions:
        sh=compose(base,action["poses"]["terminal"]["shell"])
        R=Rotation.from_quat(sh[3:])
        local=R.inv().apply(stem-sh[:3])
        eye=np.asarray(sh[:3])+R.apply(CAMERA)
        face=np.sum((eye-stem)*(stem-fruit-rot.apply(np.stack((0.*z,0.*z,z),axis=-1).reshape(-1,3))),axis=-1)>0.
        u,v,_,valid=uvz(local)
        roi=valid&face&(u>=CROP[1].start)&(u<CROP[1].stop)&(v>=CROP[0].start)&(v<CROP[0].stop)&(
            local[:,0]>=-.026)&(local[:,0]<=-.008)&(np.abs(local[:,1])<.014)&(np.abs(local[:,2]-TCP[2])<.022)
        results.append((eye,stem[roi]))
    return results


def interventions(station,site,group):
    actions=station["actions"]
    shapes=SIZE_TEST if group=="test" else SIZE_FIT
    rays=exposed_rays(actions,station["station"]["base"],site)
    if any(len(p)<8 for _,p in rays):
        return []
    low=min(range(len(actions)),key=lambda i:actions[i]["angle"][1])
    high=max(range(len(actions)),key=lambda i:actions[i]["angle"][1])
    if low==high:
        return []
    results=[]
    for label,target in zip(PROFILES,(high,low),strict=True):
        camera,samples=rays[target]
        center=samples.mean(axis=0)
        rot=frame_for_card(camera,center)
        candidates=[]
        for t in (T[::-1] if group=="test" else T):
            for d in D:
                pose=(1.-t)*camera+t*center+rot.apply([0.,d,0.])
                fractions=[fraction_blocked(v,p,pose,rot,shapes) for v,p in rays]
                alternatives=[v for i,v in enumerate(fractions) if i!=target]
                rank=(fractions[target]-min(alternatives),fractions[target],-abs(d))
                candidates.append((rank,pose,fractions))
        score,center,cover=max(candidates,key=lambda x:x[0])
        if cover[target]<.64 or score[0]<.30:
            return []
        results.append(dict(profile=label,group=group,shape=shapes,target_index=target,
                            pose=[*center,*rot.as_quat()],analytic_covered=cover))
    return results


def freeze(native,prior,output):
    newer,older=read(native),read(prior)
    require_hashes(newer["inputs"]|older["inputs"])
    cat_file=Path(read(native.parent/"protocol.json")["catalogue"])
    cat=read(cat_file)
    require_hashes(cat["fingerprints"])
    index={s["site"]:s for s in cat["sites"]}
    old=[r for r in older["records"] if r["split"] in ("diagnostic","train") and r["tree"]!=207]
    test=newer["records"]
    if {r["tree"] for r in old}&{r["tree"] for r in test}:
        raise ValueError("New optical challenge trees overlap fitting data")
    rows=[]
    for fold,group in (("train",old),("test",test)):
        for r in group:
            choice=r["selected"]
            options=interventions(choice,index[r["site"]],fold) if choice and len(choice["actions"])>=2 else []
            rows.append(dict(tree=r["tree"],site=r["site"],group=fold,selected=choice,options=options))
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=fingerprints([native,prior,cat_file,Path(__file__)]),
         catalogue=str(cat_file),rows=rows,scope="Software-only rendered optical intervention. Thin masks are visual only "
         "and not physical obstacles; orchard and vehicle in the native benchmark are unchanged. "
         "Geometry, not later depth outcomes, registers two oppositely targeted profiles before render."))
    print(json.dumps(dict(registered=Counter(r["group"] for r in rows),contrasts=Counter(r["group"] for r in rows if r["options"]))),flush=True)


def add_masks(path):
    tree=ET.parse(path)
    world=tree.find("world")
    for k,size in (("train",SIZE_FIT),("test",SIZE_TEST)):
        world.append(ET.fromstring(f'''<model name="{CARD}_{k}"><static>true</static><pose>0 0 7 0 0 0</pose>
          <link name="optical"><visual name="matte_leaf_mask"><cast_shadows>false</cast_shadows>
          <geometry><box><size>{words(size)}</size></box></geometry><material>
          <ambient>0.20 0.29 0.12 1</ambient><diffuse>0.22 0.33 0.12 1</diffuse>
          </material></visual></link></model>'''))
    tree.write(path,encoding="utf-8")


def move_mask(probe,name,values):
    from gazebo_msgs.msg import EntityState
    from gazebo_msgs.srv import GetEntityState,SetEntityState
    from geometry_msgs.msg import Point,Pose,Quaternion

    p=Pose(position=Point(x=values[0],y=values[1],z=values[2]),orientation=Quaternion(
           x=values[3],y=values[4],z=values[5],w=values[6]))
    probe.call(probe.set_state,SetEntityState.Request(state=EntityState(name=name,reference_frame="world",pose=p)))
    seen=probe.call(probe.get_state,GetEntityState.Request(name=name,reference_frame="world")).state.pose
    if (math.dist(values[:3],[seen.position.x,seen.position.y,seen.position.z])>1.e-6 or abs(np.dot(values[3:],
         [seen.orientation.x,seen.orientation.y,seen.orientation.z,seen.orientation.w]))<1.-1.e-6):
        raise RuntimeError("Could not verify the requested optical-mask transform")


def frame_index(records):
    return {str(a["index"]):{} for a in records}


def capture(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("The masked ray pair requires isolated local rendered RGB-D")
    protocol=root/"protocol.json"
    cfg=read(protocol)
    require_hashes(cfg["inputs"])
    cat=read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    site={s["site"]:s for s in cat["sites"]}
    rows=[r for r in cfg["rows"] if r["options"]]
    if not rows:
        raise ValueError("No registered differential optical condition")
    ledger={}
    for row in rows:
        for opt in row["options"]:
            ledger[row["tree"],opt["profile"]]=dict(row,options=None,intervention=opt,frames=frame_index(row["selected"]["actions"]))
    evidence=fingerprints([protocol,Path(__file__)])
    for baseline in (True,False):
        v=root/("native_stem" if baseline else "removed_stem")
        v.mkdir()
        scene=v/"world.sdf"
        crop_world(Path(cat["source"]),scene,[] if baseline else [r["site"] for r in rows])
        add_masks(scene)
        evidence |= fingerprints([scene])
        with camera_session(v) as (probe,process):
            for (tree,label),r in ledger.items():
                opt=r["intervention"]
                shape=f"{CARD}_{r['group']}"
                move_mask(probe,shape,opt["pose"])
                base=r["selected"]["station"]["base"]
                for action in r["selected"]["actions"]:
                    i=action["index"]
                    rec=r["frames"][str(i)]
                    for phase in (("early","middle","terminal") if baseline and i==0 else ("terminal",)):
                        if process.poll() is not None:
                            raise RuntimeError("Render exited before completing the locked cases")
                        p=v/f"{tree:03d}_{label}_{i:02d}_{phase}.npz"
                        rec[phase if baseline else "without_stem"]=take(probe,base,action["poses"][phase],p,depth_only=not baseline)
                move_mask(probe,shape,[0.,0.,7.,0.,0.,0.,1.])
                print(json.dumps(dict(tree=tree,profile=label,original_stem=baseline)),flush=True)
    for r in ledger.values():
        for a in r["frames"].values():
            n,w=a["terminal"],a["without_stem"]
            with np.load(n["path"],allow_pickle=False) as raw,np.load(w["path"],allow_pickle=False) as absent:
                a["labels"],_=labels(raw,absent,site[r["site"]])
            evidence |= {f["path"]:f["sha256"] for f in a.values() if "path" in f}
    save(root/"captures.json",dict(inputs=evidence,records=list(ledger.values()),registered=[dict(tree=r["tree"],group=r["group"],
         option_count=len(r["options"])) for r in cfg["rows"]],scope=cfg["scope"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","capture"))
    for k in ("native","prior","root"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.native,a.prior,a.root)
    else:
        capture(a.root)


if __name__=="__main__":
    main()
