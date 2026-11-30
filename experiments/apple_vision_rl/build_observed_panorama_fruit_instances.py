"""Export visible fruit-body supervision from real parked orchard panoramas."""

import argparse
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_orchard_panorama import packed_rgb
from .continuous_chunk import MAX_STEREO_SKEW_NS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_held_panorama_signal import object_pixels, panorama_rays
from .paper.audit_measured_orchard_camera_occlusion import asset, mesh
from .paper.audit_orchard_closure_alternatives import combine, transform
from .paper.joint_stations import read, save


SCHEMA = "native-panorama-observed-multifruit-bodies-v1"
REFERENCE_RADIUS_M = .028
MAX_RANGE_M = 2.4
MONITOR = {105, 294}


def visible_cells(image, core, depth, rays, eye, wood, leaves):
    labels = np.zeros_like(core)
    r,g,b = image.astype(np.float32)
    red = (r>=10.) & (r>=1.6*g+4.) & (r>=1.22*b+4.)
    support = core & red
    if support.sum() < 5:
        return labels
    positions = eye + rays[support]*depth[support,None]
    clear = ~wood.occluded(eye,positions)
    ids = np.flatnonzero(clear)
    clear[ids] &= ~leaves.occluded(eye,positions[ids])
    if clear.sum() >= 5 and clear.sum() >= .13*core.sum():
        labels[support] = clear
    return labels


def body_centres(world,census):
    model = world.find("model[@name='orchard_background_apples']")
    link = model.find("link[@name='fruit_visuals']")
    if model.findtext("static") != "true":
        raise ValueError("Do not assume objects stay at their SDF pose unless genuinely static")
    parent = combine(transform(model),link)
    static = []
    for visual in link.findall("visual"):
        name = visual.get("name")
        if not re.fullmatch(r"background_\d+_apple",name):
            continue
        key = name.removesuffix("_apple")
        center,view = combine(parent,visual)
        if not visual.findtext("geometry/mesh/uri",default="").endswith("/background_stem_up.dae"):
            raise ValueError("Only the known original apple mesh can use this conservative body support")
        static.append((key,int(census[key]["tree"]),center+view.apply([0.,0.,-.032])))
    dynamic = []
    for fruit in world.findall("model"):
        if not re.fullmatch(r"harvest_apple_\d+",fruit.get("name")):
            continue
        link = fruit.find("link[@name='fruit']")
        center,_ = combine(combine(transform(fruit),link),link.find("collision[@name='fruit_body']"))
        dynamic.append(center)
    if len(static)<950 or not dynamic:
        raise ValueError("Use the entire original orchard scene, not a crop or inserted fruit object")
    return static,dynamic


def registered_panorama(path,doc,world,displaced=False):
    center, rotation, stamps, frames = None,None,[],{}
    for lens,yaw in optics.CAMERA_YAW.items():
        name = "wide" if lens=="center" else lens
        direction = doc["view"][lens] if displaced else doc["directions"][name]
        if not direction or not direction.get("actual_base"):
            raise ValueError("Missing physical pose at original camera exposure")
        camera, = world.findall(f".//sensor[@name='apple_task_overview_{name}']")
        xyz, orient = transform(camera)
        expected = Rotation.from_euler("z",yaw)*Rotation.from_euler("xyz",optics.MOUNT[3:])
        t = int(direction["stamp_ns"])
        if displaced:
            start,end = [(p["stamp_ns"],p["base"]) for p in direction["bracket"]]
        else:
            start,end = direction["bracketing"]
        base = np.asarray(direction["actual_base"])
        if (base.shape != (7,) or not np.isfinite(base).all() or
                not np.allclose(xyz,optics.MOUNT[:3],atol=1.e-7,rtol=0.) or (orient.inv()*expected).magnitude()>1.e-6 or
                not np.isclose(float(camera.findtext("camera/horizontal_fov")),optics.WIDE_FOV,rtol=0.,atol=1.e-7) or
                not start[0] <= t <= end[0] or any(np.linalg.norm(np.asarray(v[1])-base)>.002 for v in (start,end))):
            raise ValueError("Original optics and measured stationary-base evidence disagree")
        if center is not None and np.linalg.norm(center-base)>.002:
            raise ValueError("Require the same stationary pose across the panorama")
        center,rotation = base,Rotation.from_quat(base[3:])
        stamps.append(t)
        src = path.parent/((lens if displaced else name)+".png")
        if str(src) not in doc["inputs"]:
            raise ValueError("Unsigned raw camera image")
        frames[lens] = packed_rgb(src)
    if max(stamps)-min(stamps)>MAX_STEREO_SKEW_NS:
        raise ValueError("The archived panorama exposures are not simultaneous")
    return optics.project(frames), center[:3]+rotation.apply(optics.MOUNT[:3]),rotation,stamps


def supervise(image,rays,valid,eye,static,dynamic,wood,leaves,allowed):
    positives = np.zeros_like(valid)
    ignore = np.zeros_like(valid)
    red = (image[0]>=10) & (image[0].astype(float)>=1.6*image[1]+4.) & (image[0].astype(float)>=1.22*image[2]+4.)
    evidence, candidates = [], []
    nearest = np.full(valid.shape,np.inf)
    for key,tree,xyz in static:
        d = np.linalg.norm(xyz-eye)
        if not .15 <= d <= MAX_RANGE_M:
            continue
        core,depth = object_pixels(rays,eye,xyz,REFERENCE_RADIUS_M)
        ignore |= core
        nearest[core] = np.minimum(nearest[core],depth[core])
        if allowed(tree) and (core & valid).sum()>=5:
            candidates.append((key,tree,d,core,depth))
    for xyz in dynamic:
        if np.linalg.norm(xyz-eye) <= MAX_RANGE_M:
            mask,depth = object_pixels(rays,eye,xyz,.055)
            ignore |= mask
            nearest[mask] = np.minimum(nearest[mask],depth[mask])
    for key,tree,d,core,depth in candidates:
        # A rear fruit must not inherit RGB evidence from an excluded fruit in front.
        label = visible_cells(image,core & valid & (depth<=nearest+1.e-5),depth,rays,eye,wood,leaves)
        if not label.any():
            continue
        v,u = np.nonzero(label)
        positives |= label
        evidence.append(dict(site=key,tree=tree,centroid_uv=[float(u.mean()),float(v.mean())],
                             supporting_pixels=int(label.sum()),range_m=float(d)))
    # No unlabeled red or ambiguous projection is used as a negative target.
    negatives = valid & ~binary_dilation(ignore | red,iterations=3) & image.any(axis=0)
    return positives,negatives,evidence


def run(a):
    m,census = read(a.manifest),read(a.census)["sites"]
    if m["overview_panorama"] != optics.document() or len(census)!=1016:
        raise ValueError("Require the original inventory and mounted perspective")
    train = {r["tree"] for r in m["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in m["rows"] if r["split"]!="train"}
    train -= held
    pins = fingerprints([a.manifest,a.census,a.wood,a.canopy,Path(__file__),Path(optics.__file__)])
    radial,recorded,_ = panorama_rays()
    wood = leaves = None
    images,pos,neg,rows,rejections = [],[],[],[],[]
    sources = [(p,False) for p in sorted(a.vision.glob("*/vision.json"))]
    if a.displaced:
        summary_path = a.displaced/"summary.json"
        summary = read(summary_path)
        if summary["schema"]!="signed-original-orchard-displaced-park-optical-v1":
            raise ValueError("Use a witnessed original displaced-camera survey")
        require_hashes(summary["inputs"])
        pins |= summary["inputs"] | fingerprints([summary_path])
        for item in summary["results"]:
            if item["exit"]==0:
                p = Path(item["capture"])
                if not p.is_relative_to(a.displaced) or p.name!="capture.json":
                    raise ValueError("The supplemental image receipt is outside its collection")
                sources.append((p,True))
    for receipt,displaced in sources:
        doc = read(receipt)
        tree,site = doc["tree"],doc["site"]
        if census[site]["tree"]!=tree:
            raise ValueError("The signed image site must agree with the original orchard tree inventory")
        scene = receipt.parent/"scene/world.sdf"
        if str(scene) not in doc["inputs"]:
            raise ValueError("Use the scene the images actually saw")
        require_hashes(doc["inputs"])
        world = ET.parse(scene).getroot().find("world")
        orchard = world.find("model[@name='orchard_geometry']")
        old_wood,old_leaves = asset(orchard,"trunks"),asset(orchard,"leaves")
        if wood is None:
            wood,leaves = mesh(a.wood,old_wood),mesh(a.canopy,old_leaves)
            assets = (old_wood,old_leaves)
        elif (old_wood,old_leaves)!=assets:
            raise ValueError("Mixed original orchard meshes")
        static,dynamic = body_centres(world,census)
        try:
            image,eye,orientation,stamps = registered_panorama(receipt,doc,world,displaced)
        except ValueError as exc:
            rejections.append(dict(site=site,reason=str(exc)))
            continue
        role = "train" if tree in train else "validation" if tree in MONITOR else "test"
        allowed = ((lambda t:t in train) if role=="train" else (lambda t:t==tree))
        positive,negative,instance = supervise(image,orientation.apply(radial.reshape(-1,3)).reshape(radial.shape),
                                               recorded,eye,static,dynamic,wood,leaves,allowed)
        if not instance:
            rejections.append(dict(site=site,reason="no signed visible supported body pixels"))
            continue
        table = doc["inputs"]|fingerprints([receipt,*assets])
        if any(pins[k]!=table[k] for k in pins.keys()&table.keys()):
            raise ValueError("Original scene/camera evidence conflicts")
        pins |= table
        rows.append(dict(site=site,tree=tree,role=role,instances=instance,source=str(receipt),stamps_ns=stamps,
                         displaced=displaced))
        images.append(image)
        pos.append(positive)
        neg.append(negative)
    counts = {k:dict(frames=len(t),parked_trees=len({r["tree"] for r in t}),
              fruit_instances=len({x["site"] for r in t for x in r["instances"]}),
              positive_trees=len({x["tree"] for r in t for x in r["instances"]}))
              for k in ("train","validation","test") if (t:=[r for r in rows if r["role"]==k])}
    if counts.get("train",{}).get("fruit_instances",0)<8 or not counts.get("test"):
        raise ValueError(f"No independent and materially larger optical support: {counts}; {rejections}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    data = a.output/"panorama_instances.npz"
    np.savez_compressed(data,images=np.stack(images),positive=np.stack(pos),negative=np.stack(neg))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=counts,rejections=rejections,arrays=str(data),
        inputs=pins|fingerprints([data]),scope="Conservative static visible body-color support, not instance segmentation truth "
        "or known stem coordinates at inference. Dynamic or uncertain fruit and unlabeled red cannot be negative examples."))
    print(json.dumps(dict(counts=counts,rejections=rejections)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","census","vision","wood","canopy","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--displaced",type=lambda s:Path(s).resolve())
    run(p.parse_args())
