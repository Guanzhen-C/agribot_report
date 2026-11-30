"""Rank approach directions using stock Gazebo branches and exact MoveIt tool geometry."""

import argparse
from collections import Counter
from contextlib import ExitStack
from ctypes import CDLL, c_double, c_int, c_size_t, c_void_p
from itertools import product
import json
import math
from pathlib import Path
import struct
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_axial_capture import inside_stem
from .joint_stations import read, save


SCHEMA = "stock-orchard-tool-mesh-sampled-clearance-v1"
DEPTHS = (.012, .020, .027)
ELEVATIONS = (-.56, -.30, 0., .30, .56)
SAMPLES_M = (0., .0175, .035)
OPEN_M, HOLD_M = .0089, .0013
TOOL = "manipulator_gripper_shell"


def poses(vectors, matrices):
    return np.ascontiguousarray(np.hstack((vectors, matrices.reshape(-1, 9))), dtype=np.float64)


class Probe:
    def __init__(self, library, stack):
        self.api = CDLL(str(library))
        self.stack = stack
        signatures = dict(orchard_mesh=([c_void_p,c_size_t,c_void_p,c_size_t],c_void_p),
                          orchard_box=([c_double,c_double,c_double],c_void_p),
                          orchard_sphere=([c_double],c_void_p), orchard_release=([c_void_p],None),
                          orchard_intersections=([c_void_p,c_void_p,c_void_p,c_void_p,c_size_t,c_void_p],c_int))
        for name,(args,result) in signatures.items():
            fn=getattr(self.api,name)
            fn.argtypes,fn.restype=args,result

    def owned(self, handle):
        if not handle:
            raise ValueError("FCL failed to construct the original collision geometry")
        self.stack.callback(self.api.orchard_release, handle)
        return handle

    def mesh(self, vertices, faces):
        xyz,ids=np.ascontiguousarray(vertices,dtype=np.float64),np.ascontiguousarray(faces,dtype=np.int32)
        if (xyz.ndim!=2 or xyz.shape[1]!=3 or ids.ndim!=2 or ids.shape[1]!=3 or not np.isfinite(xyz).all()):
            raise ValueError("Invalid original mesh arrays")
        return self.owned(self.api.orchard_mesh(xyz.ctypes.data,len(xyz),ids.ctypes.data,len(ids)))

    def box(self, size):
        return self.owned(self.api.orchard_box(*size))

    def sphere(self, radius):
        return self.owned(self.api.orchard_sphere(radius))

    def hits(self, first, second, transforms, anchored=None):
        result=np.zeros(len(transforms),dtype=np.uint8)
        if not len(result):
            return result.astype(bool)
        if (transforms.dtype!=np.float64 or transforms.shape!=(len(result),12) or not transforms.flags.c_contiguous or
                anchored is not None and (anchored.dtype!=np.float64 or anchored.shape!=(1,12) or not anchored.flags.c_contiguous)):
            raise ValueError("Probe transforms must contain row-major XYZ and rotation matrices")
        if not self.api.orchard_intersections(first,anchored.ctypes.data if anchored is not None else None,
                                               second,transforms.ctypes.data,len(result),result.ctypes.data):
            raise RuntimeError("Static FCL intersection failed")
        return result.astype(bool)


def rigid(origin):
    row = origin.attrib if origin is not None else {}
    xyz = np.array(list(map(float,row.get("xyz","0 0 0").split())))
    matrix = Rotation.from_euler("xyz",list(map(float,row.get("rpy","0 0 0").split()))).as_matrix()
    return xyz,matrix


def compose(first, second):
    a,r = first
    b,s = second
    return a+r@b,r@s


def binary_stl(path):
    raw=path.read_bytes()
    if len(raw)<84 or len(raw)!=84+50*struct.unpack_from("<I",raw,80)[0]:
        raise ValueError(f"Expected stock binary triangle mesh: {path}")
    dtype=np.dtype([("normal","<f4",(3,)),("vertices","<f4",(3,3)),("attribute","<u2")])
    triangles=np.frombuffer(raw,offset=84,dtype=dtype)["vertices"].reshape(-1,3)
    xyz,ids=np.unique(triangles,axis=0,return_inverse=True)
    return xyz,ids.reshape(-1,3)


def tool_shapes(path, probe):
    config = yaml.safe_load(path.read_text())
    roots = {v["ros__parameters"]["robot_description"] for v in config.values()
             if "robot_description" in v.get("ros__parameters",{})}
    model=ET.fromstring(roots.pop())
    if roots:
        raise ValueError("Expected a single stock MoveIt description")
    by_child={j.find("child").attrib["link"]:j for j in model.findall("joint")}
    link,origins="manipulator_link1",[]
    while link!="base_link":
        j=by_child[link]
        if origins and j.attrib["type"]!="fixed":
            raise ValueError("The stock link-1 origin is not a fixed shoulder position")
        origins.append(rigid(j.find("origin")))
        link=j.find("parent").attrib["link"]
    current=(np.zeros(3),np.eye(3))
    for item in reversed(origins):
        current=compose(current,item)
    shoulder=current[0]
    joint=model.find("joint[@name='manipulator_tcp_mount']")
    if joint.attrib["type"]!="fixed" or joint.find("parent").attrib["link"]!=TOOL:
        raise ValueError("Unexpected TCP mounting transform")
    tcp,R=rigid(joint.find("origin"))
    inverse=(-R.T@tcp,R.T)
    assets=[]

    def geometry(node):
        shape,=list(node.find("geometry"))
        if shape.tag=="box":
            return probe.box(list(map(float,shape.attrib["size"].split())))
        if shape.tag=="sphere":
            return probe.sphere(float(shape.attrib["radius"]))
        if shape.tag!="mesh":
            raise ValueError(f"Unexpected stock gripper shape: {shape.tag}")
        uri=urlparse(shape.attrib["filename"])
        if uri.scheme!="file" or uri.netloc:
            raise ValueError("Use the original local MoveIt meshes")
        mesh=Path(unquote(uri.path)).resolve()
        assets.append(mesh)
        verts,faces=binary_stl(mesh)
        scale=np.array(list(map(float,shape.get("scale","1 1 1").split())))
        return probe.mesh(verts*scale,faces)

    shell,=model.findall(f"link[@name='{TOOL}']/collision")
    fixed=(geometry(shell),compose(inverse,rigid(shell.find("origin"))))
    fingers={key:[] for key in (OPEN_M,HOLD_M)}
    for index in (1,2):
        joint=model.find(f"joint[@name='manipulator_finger_joint{index}']")
        if joint.attrib["type"]!="prismatic" or joint.find("parent").attrib["link"]!=TOOL:
            raise ValueError("Unexpected Cartesian finger movement")
        direction=np.array(list(map(float,joint.find("axis").attrib["xyz"].split())))
        if not math.isclose(float(np.linalg.norm(direction)),1.,abs_tol=.0001):
            raise ValueError("Invalid prismatic finger axis")
        anchor=rigid(joint.find("origin"))
        collisions=model.findall(f"link[@name='manipulator_finger{index}']/collision")
        if not collisions:
            raise ValueError("The original finger has no stock collision geometry")
        for shape in collisions:
            handle=geometry(shape)
            contact=rigid(shape.find("origin"))
            for opening in fingers:
                origin=compose(anchor,(opening*direction,np.eye(3)))
                fingers[opening].append((handle,compose(inverse,compose(origin,contact))))
    return fixed,fingers,assets,shoulder


def approach_frames(socket, choices):
    relative=Rotation.from_euler("xyz",socket[3:]).as_matrix()
    points=np.asarray(choices)
    depths,azimuth,elevation=points.T
    cos=np.cos(elevation)
    ray=np.column_stack((cos*np.cos(azimuth),cos*np.sin(azimuth),np.sin(elevation))) @ relative.T
    jaw=np.cross(relative[:,2],ray)
    jaw/=np.linalg.norm(jaw,axis=1,keepdims=True)
    matrices=np.stack((np.cross(jaw,ray),jaw,ray),axis=2)
    return np.asarray(socket[:3])+depths[:,None]*relative[:,2],matrices,ray,relative[:,2]


def rigid_batch(centers, matrices, local):
    offset,frame=local
    return poses(centers+matrices@offset,matrices@frame)


def express_direction(socket, shoulder_at, depth, angle):
    from .anchored_reach import unit

    rotation=Rotation.from_euler("xyz",socket[3:])
    axis=rotation.apply([0.,0.,1.])
    projected=np.asarray(socket[:3])+depth*axis-shoulder_at
    projected=unit(projected-projected.dot(axis)*axis)
    az,elev=angle
    along=Rotation.from_rotvec(axis*az).apply(projected)
    local=rotation.inv().apply(along)
    return depth,math.atan2(local[1],local[0]),elev


def reference_guesses(reference, locations, shoulder):
    from .full_orchard_grasp_transfer import verified_direction

    snapshot=read(reference)
    ledger=Path(snapshot["ledger"])
    rows=read(ledger)
    signed=snapshot["inputs"]|rows["inputs"]|fingerprints([reference,ledger,Path(verified_direction.__code__.co_filename)])
    output=[]
    for site,entry in rows["sites"].items():
        for shot in entry["full_route"]:
            root=Path(shot["run"])/"episodes"/site
            accepted,events=root/"accepted.json",root/"harvest.json"
            observed=read(accepted)
            if observed["site"]!=site or observed["data"]!=shot["path"] or shot["route_complete"] is not True:
                raise ValueError("The exact observed pose does not belong to this complete episode")
            body=observed["actual_base_in_world"]
            depth_events=read(events)["events"]
            hint=verified_direction(depth_events,shot["model"])
            if hint is None:
                continue
            nomination=[r["grasp_from_socket_m"] for r in depth_events if r["event"]=="paper_stem_position_nominated" and r["site"]==site]
            depth=nomination[-1] if nomination else .020
            pivot=Rotation.from_quat(body[3:]).apply(shoulder)+body[:3]
            triplet=express_direction(locations[site]["socket_pose"],pivot,depth,hint)
            output.append(dict(site=site,choice=triplet,reference=str(accepted)))
            signed|=observed["inputs"]|fingerprints([accepted,events])
    return output,signed


def sampled_clear(probe, wood, ball, tool, pads, socket, choices):
    centers,matrices,ray,stem=approach_frames(socket,choices)
    anchor=poses((np.asarray(socket[:3])-.032*stem)[None,:],np.eye(3)[None,:,:])
    clear=np.ones(len(centers),dtype=bool)
    for d in SAMPLES_M:
        for geom,transform in (tool,*pads[OPEN_M]):
            idx=np.where(clear)[0]
            if not len(idx):
                return clear
            sample=rigid_batch(centers[idx]-d*ray[idx],matrices[idx],transform)
            collision=probe.hits(wood,geom,sample)
            if geom==tool[0]:
                collision |= probe.hits(ball,geom,sample,anchor)
            clear[idx[collision]]=False
    for geom,transform in pads[HOLD_M]:
        idx=np.where(clear)[0]
        sample=rigid_batch(centers[idx],matrices[idx],transform)
        clear[idx[probe.hits(wood,geom,sample)]]=False
    return clear


def run(a):
    cat,route,inventory=map(read,(a.catalogue,a.fixed,a.inventory))
    assets=Path(route["source"])
    arm=assets/"rdk/arm_moveit.yaml"
    wood=Path(cat["wood_cache"])
    names=lambda rows: {r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    if (len(route["waypoints"])!=23 or [r["pose"] for r in inventory["anchors"]]!=route["waypoints"] or
            names(cat["sites"])!=names(inventory["rows"]) or Path(cat["source"]).resolve()!=assets.resolve()):
        raise ValueError("Use the exact original fruit identities, poses and twenty-three-waypoint route")
    if a.site and not set(a.site)<=names(cat["sites"]).keys():
        raise ValueError("Unknown original fruit")
    signed=cat["fingerprints"]|route["inputs"]|inventory["inputs"]|fingerprints([
        a.library,a.catalogue,a.fixed,a.inventory,arm,wood,Path(__file__),Path(__file__).with_name("orchard_tool_mesh.cc")])
    require_hashes(signed)
    azimuths=np.linspace(-math.pi,math.pi,a.headings,endpoint=False).tolist()
    forest=read(wood)
    rows=[]
    with ExitStack() as stack:
        probe=Probe(a.library,stack)
        branches=probe.mesh(forest["vertices_in_world"],forest["triangles"])
        ball=probe.sphere(.035)
        shell,pads,meshes,shoulder=tool_shapes(arm,probe)
        signed|=fingerprints(meshes)
        locations={r["site"]:r for r in cat["sites"]}
        references=[]
        if a.reference is not None:
            references,receipts=reference_guesses(a.reference,locations,shoulder)
            signed|=receipts
            require_hashes(signed)
            for r in references:
                r["static_tool_clear"]=bool(sampled_clear(probe,branches,ball,shell,pads,
                    locations[r["site"]]["socket_pose"],[r["choice"]])[0])
        for r in cat["sites"]:
            if a.site and r["site"] not in a.site:
                continue
            depths=[d for d in DEPTHS if inside_stem(d,r["stem_m"])]
            choices=list(product(depths,azimuths,ELEVATIONS))
            result=sampled_clear(probe,branches,ball,shell,pads,r["socket_pose"],choices)
            clear=[list(c) for c,ok in zip(choices,result,strict=True) if ok]
            rows.append(dict(site=r["site"],tree=r["tree"],stem_m=r["stem_m"],socket_pose=r["socket_pose"],
                             tested=len(choices),candidates=clear))
            if len(rows)%128==0:
                print(json.dumps(dict(screened=len(rows),with_samples=sum(bool(row["candidates"]) for row in rows))),flush=True)
    require_hashes(signed)
    summary=Counter("sampled_tool_clear" if r["candidates"] else "no_clear_tool_sample" for r in rows)
    save(a.output,dict(schema=SCHEMA,inputs=signed,world_source=str(assets),records=rows,summary=summary,references=references,
         axes=dict(azimuths=azimuths,elevations=ELEVATIONS,depths_m=DEPTHS,approach_samples_m=SAMPLES_M),
         scope="Discrete stock tool-only geometry. Does not certify continuous approach, IK, parking, cargo or reachability."))
    print(json.dumps(dict(states=summary,reference_clear=sum(r["static_tool_clear"] for r in references),
                          reference_total=len(references),tested=sum(r["tested"] for r in rows),
                          samples=sum(len(r["candidates"]) for r in rows))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("library","catalogue","fixed","inventory","output"):
        p.add_argument("--"+field,type=lambda val:Path(val).resolve(),required=True)
    p.add_argument("--reference",type=lambda val:Path(val).resolve())
    p.add_argument("--headings",type=int,choices=range(8,37),default=12)
    p.add_argument("--site",action="append",default=[])
    run(p.parse_args())
