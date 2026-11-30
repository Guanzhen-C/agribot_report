"""Ray-audit the original target from the actual wrist and three chassis views."""

import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from urllib.parse import unquote,urlsplit
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS,MAX_STEREO_SKEW_NS
from ..parked_scene import CAMERA,TCP,WRIST_FOV,MountedArm,wrist_orientation_in_shell
from .approach_capture import fingerprints,require_hashes
from .audit_orchard_closure_alternatives import combine,stems,transform
from .catalog import file_hash
from .joint_stations import read,save
from .wood_visibility import WoodVisibility,surface


def asset(model,role):
    element = model.find(f"link/visual[@name='{role}']")
    mesh = element.find("geometry/mesh")
    loc = urlsplit(mesh.findtext("uri"))
    if loc.scheme!="file" or loc.netloc or mesh.find("scale") is not None or any(x.find("pose") is not None
           for x in (element,model.find("link"),model)):
        raise ValueError("Use the actual untransformed orchard meshes as placed by Gazebo")
    return Path(unquote(loc.path))


def mesh(doc,source):
    bank = read(doc)
    if bank["source_sha256"]!=file_hash(source):
        raise ValueError("Ray intersections must refer to the identical original rendered mesh")
    return WoodVisibility(np.asarray(bank["vertices_in_world"])[np.asarray(bank["triangles"],dtype=int)])


def rays(eye,rot,points,fov,wood,canopy):
    optical = rot.inv().apply(points-eye)
    forward = optical[:,0]
    focal = 128./math.tan(fov/2.)
    u,v = (127.5-focal*optical[:,i]/np.maximum(forward,.015) for i in (1,2))
    seen = (forward>.02)&(u>=2.)&(u<254.)&(v>=34.)&(v<222.)
    if not seen.any():
        return dict(in_view=0,wood_clear=0,opaque_canopy_clear=0)
    sampling = points[seen]
    branch = wood.occluded(eye,sampling)
    leaves = canopy.occluded(eye,sampling[~branch])
    return dict(in_view=int(seen.sum()),wood_clear=int((~branch).sum()),opaque_canopy_clear=int((~leaves).sum()))


def positions(arm, q, base, truth):
    root = Rotation.from_quat(base[3:])
    tcp,rot = arm.pose(q[:6])
    if np.linalg.norm(tcp-truth[:3])>1.e-6 or (rot.inv()*Rotation.from_quat(truth[3:7])).magnitude()>1.e-5:
        raise ValueError("The actual measured URDF and decision packet disagree on the wrist mount")
    yield "wrist",base[:3]+root.apply(tcp+rot.apply(CAMERA-TCP)),root*rot*wrist_orientation_in_shell(),WRIST_FOV
    for name,yaw in optics.CAMERA_YAW.items():
        fixed = Rotation.from_euler("z",yaw)*Rotation.from_euler("xyz",optics.MOUNT[3:])
        yield name,base[:3]+root.apply(optics.MOUNT[:3]),root*fixed,optics.WIDE_FOV


def verify_cameras(scene):
    expects = {"apple_rl_wrist":(CAMERA,wrist_orientation_in_shell(),WRIST_FOV)}
    for tag,yaw in optics.CAMERA_YAW.items():
        name = "apple_task_overview" + ("" if tag=="center" else "_"+tag)
        expects[name] = (optics.MOUNT[:3],Rotation.from_euler("z",yaw)*Rotation.from_euler("xyz",optics.MOUNT[3:]),optics.WIDE_FOV)
    for name,(offset,axis,fov) in expects.items():
        node, = scene.findall(f".//sensor[@name='{name}']")
        p,r = transform(node)
        if (not np.allclose(offset,p,rtol=0.,atol=1.e-7) or (axis.inv()*r).magnitude()>1.e-6 or
                not math.isclose(float(node.findtext("camera/horizontal_fov")),fov,abs_tol=1.e-7) or
                [int(node.findtext("camera/image/"+d)) for d in ("width","height")]!=[640,480]):
            raise ValueError("The original actor's declared camera extrinsics differ from the rendered trial")


def run(a):
    aligned, factual = map(read,(a.alignment,a.stem_audit))
    site = aligned["site"]
    actual, = (r for r in aligned["comparisons"] if r["run"]==str(a.run))
    episode = a.run/"episodes"/site
    terminal, world = episode/"route_stop_result.json",a.run/"scene/world.sdf"
    case = read(terminal)
    if factual["site"]!=site or factual["model"]!=case["model"] or len(factual["frames"])!=actual["frames"]:
        raise ValueError("This must be the same independent no-custody trajectory")
    pins = aligned["inputs"]|factual["inputs"]|fingerprints([a.alignment,a.stem_audit,terminal,world,a.wood,a.canopy,Path(__file__)])
    require_hashes(pins)
    tree = ET.parse(world).find("world")
    verify_cameras(tree)
    orchard = tree.find("model[@name='orchard_geometry']")
    wood_asset, canopy_asset = (asset(orchard,k) for k in ("trunks","leaves"))
    wood,canopy = mesh(a.wood,wood_asset),mesh(a.canopy,canopy_asset)
    pins |= fingerprints([wood_asset,canopy_asset])
    centre,axis,half,kind = stems(world)[case["model"]]
    if kind!="physical":
        raise ValueError("This must be the original physical test fruit")
    stem = centre+np.linspace(-.92*half,.92*half,num=17)[:,None]*axis
    fruit = tree.find(f"model[@name='{case['model']}']")
    fruit_link = fruit.find("link[@name='fruit']")
    body = fruit_link.find("collision[@name='fruit_body']")
    body_center,_ = combine(combine(transform(fruit),fruit_link),body)
    body_radius = float(body.findtext("geometry/sphere/radius"))
    if (not math.isclose(body_radius,.035,abs_tol=1.e-8) or not math.isfinite(half)):
        raise ValueError("The original harvest fruit and stem geometry changed")
    under = {r["frame"] for r in factual["frames"] if r["aperture_mm"]<=8.}
    started = min(under)
    parts = defaultdict(Counter)
    rows = []
    urdf = a.run/"scene/vehicle.urdf"
    pins |= fingerprints([urdf])
    arm = MountedArm(ET.parse(urdf).getroot())
    base = np.asarray(case["parked_base_in_world"])
    for evidence in factual["frames"]:
        f = episode/evidence["frame"]
        if str(f) not in aligned["inputs"]:
            raise ValueError("Do not invent a camera location absent from the actual native timeline")
        with np.load(f,allow_pickle=False) as data:
            stamp, measured, joints, real = int(data["sampled_ns"]),data["measured"],data["joints"],data["observations"]
        raw = episode/"panorama_sources"/f"{stamp}.npz"
        with np.load(raw,allow_pickle=False) as image:
            times = image["stamps_ns"]
            panorama = optics.project({k:image[k] for k in optics.CAMERA_YAW})
            observed = np.stack((image["wrist"],panorama))
            if (len(times)!=4 or max(times)-min(times)>MAX_STEREO_SKEW_NS or
                    any(not 0<=stamp-t<=MAX_CAMERA_AGE_NS for t in times) or not np.array_equal(real,observed)):
                raise ValueError("Keep each exact physical camera frame and measurement together")
        state = "closed_empty" if f.name in under else ("before_first_empty_close" if f.name<started else "other_open")
        row = dict(frame=f.name,state=state,views={})
        for name,eye,orientation,fov in positions(arm,joints,base,measured):
            body_points = surface(eye,orientation,body_center,body_radius)
            results = dict(stem=rays(eye,orientation,stem,fov,wood,canopy),
                           body=rays(eye,orientation,body_points,fov,wood,canopy))
            row["views"][name] = results
            sums = parts[state]
            for label,report in results.items():
                for k,value in report.items():
                    sums[f"{name}_{label}_{k}_frames"] += int(value>=3)
        parts[state]["frames"]+=1
        rows.append(row)
        pins |= fingerprints([raw])
    require_hashes(pins)
    save(a.output,dict(site=site,records=rows,summary={k:dict(v) for k,v in parts.items()},inputs=pins,
         scope="Read-only ray test from exact recorded simulated cameras. Leaves counted as fully opaque for a conservative bound; "
              "not pixel semantics, robot self-occlusion, or deployed position input."))
    print(json.dumps({k:dict(v) for k,v in parts.items()}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("alignment","stem-audit","run","wood","canopy","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
