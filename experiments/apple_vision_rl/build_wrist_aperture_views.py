"""Compare optical resolution at a fixed calibrated wrist aperture on real RGB exposures."""

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .build_paired_grasp_timing import KINDS,open_candidate
from .build_projected_contact_views import decode
from .continuous_chunk import EXECUTE_STEPS,MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,PERIOD_NS
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from .project_verified_jaw_closure import strong_closing


SCHEMA = "true-wrist-rgb-fixed-aperture-matched-resolution-v1"
SIZE = 160
WIDTH,HEIGHT = 640,480
HALF = 112


def aperture():
    forward,left,up = wrist_orientation_in_shell().inv().apply(TCP-CAMERA)
    focal = WIDTH/(2*np.tan(WRIST_FOV/2))
    x,y = round(WIDTH/2-focal*left/forward),round(HEIGHT/2-focal*up/forward)
    return (x-HALF,y-HALF,x+HALF,y+HALF)


def variants(rgb):
    if rgb.shape!=(HEIGHT,WIDTH,3) or rgb.dtype!=np.uint8:
        raise ValueError("The raw wrist lens resolution must be verifiable")
    raw = Image.fromarray(rgb)
    low = raw.resize((256,192),Image.Resampling.LANCZOS)
    frame = Image.new("RGB",(SIZE,SIZE))
    frame.paste(low.resize((SIZE,3*SIZE//4),Image.Resampling.LANCZOS),(0,SIZE//8))
    rect = aperture()
    if not (0<=rect[0]<rect[2]<=WIDTH and 0<=rect[1]<rect[3]<=HEIGHT):
        raise ValueError("The calibrated gripper aperture geometry leaves the physical camera")
    crop = lambda image,box: image.resize((SIZE,SIZE),Image.Resampling.BICUBIC,box=box)
    return np.asarray([np.asarray(p).transpose(2,0,1) for p in
                          (frame,crop(low,tuple(.4*x for x in rect)),crop(raw,rect))])


def calibrated(world):
    camera = ET.parse(world).find(".//sensor[@name='apple_rl_wrist']")
    if camera is None:
        raise ValueError("Missing archive of the original wrist sensor")
    pose = np.fromstring(camera.findtext("pose",""),sep=" ")
    if (pose.shape!=(6,) or not np.allclose(pose[:3],CAMERA,rtol=0.,atol=1.e-7) or
            (Rotation.from_euler("xyz",pose[3:]).inv()*wrist_orientation_in_shell()).magnitude()>1.e-6 or
            abs(float(camera.findtext("camera/horizontal_fov"))-WRIST_FOV)>1.e-8 or
            [int(camera.findtext("camera/image/"+axis)) for axis in ("width","height")]!=[WIDTH,HEIGHT]):
        raise ValueError("The fixed crop must use the same camera and actual gripper mounting")


def witness(entry):
    path,tape = Path(entry["proof"]),Path(entry["recording"])
    config = read(path)
    if entry.get("physical_scope","complete")=="pretransfer_only":
        if config["schema"]!="actual-orchard-incomplete-pick-stage-supervision-v1":
            raise ValueError("Cannot use unsupervised later approach as a real contact")
        clip, = (r for r in config["cases"] if r["tape"]==str(tape) and r["tree"]==entry["tree"])
        pins = config["inputs"]
        if clip["successful_pick"] or clip["complete_route"] or clip["site"]!=entry["site"]:
            raise ValueError("A partial capture cannot certify the downstream whole task")
    else:
        if (config["schema"]!="original-orchard-independent-stow-to-box-v1" or config["episode"]!=str(tape) or
                config["tree"]!=entry["tree"] or config["site"]!=entry["site"]):
            raise ValueError("The completely verified pass must prove this same tree and tape")
        pins = config["signed"]
    trace,world = (tape.parents[1]/n for n in ("stem_trace.jsonl","scene/world.sdf"))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    grip, = (e for e in events if e["event"]=="established_grip" and not e["stem_broken"])
    removed, = (e for e in events if e["event"]=="break" and e["fruit"]==grip["fruit"])
    if not (removed["left"] and removed["right"] and grip["sim_s"]<removed["sim_s"]):
        raise ValueError("Use the same recorded physical two-sided stem event")
    if str(trace) not in pins or str(tape/"samples.jsonl") not in pins:
        raise ValueError("An unsigned observation cannot donate real closure labels")
    calibrated(world)
    return round(grip["sim_s"]*1.e9),pins|fingerprints([path,world])


def make(a):
    manifest = a.data/"manifest.json"
    doc,label,wide,old,held = map(read,(manifest,a.labels,a.admission,a.provenance,a.held/"dataset.json"))
    if Path(label["source_manifest"])!=manifest or not label.get("jaw_closure_projection"):
        raise ValueError("The native physical dataset must match exactly")
    freeze = label["inputs"]|wide["inputs"]|held["inputs"]|fingerprints([manifest,a.labels,a.admission,
              a.provenance,a.held/"dataset.json",Path(__file__)])
    require_hashes(freeze)
    sources = {r["recording"]:r for r in wide["recordings"] if r.get("physical_scope","complete")!="correction_only"}
    for r in old["sources"]:
        if r["scope"]=="physical_complete":
            root = Path(r["proof"]).parent/"continuous"/r["site"]
            sources.setdefault(str(root),r|dict(recording=str(root)))
    groups = defaultdict(list)
    invisible = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    blocked = invisible | set(held["trees"])
    with np.load(a.data/"actions.npz",allow_pickle=False) as f,np.load(label["arrays"],allow_pickle=False) as g:
        state,action,eligible=f["state"],f["actions"],g["eligible"]
    for i,(d,ok) in enumerate(zip(doc["rows"],eligible,strict=True)):
        if ok and d["split"]=="train" and d["tree"] not in blocked and d["tape"] in sources:
            groups[d["tape"]].append(i)
    labels,frames,desc = [],[],[]

    def admit(path,truth,row,role):
        frames.append(variants(decode(path)))
        labels.append(truth)
        desc.append(dict(site=row["site"],tree=row["tree"],time_ns=row["time_ns"],role=role,raw=str(path)))

    for key,indices in sorted(groups.items()):
        pos = [i for i in indices if doc["rows"][i]["stage"]=="close" and strong_closing(state[i,7],action[i,:,6])]
        if not pos:
            continue
        tape = Path(key)
        try:
            tick,pins = witness(sources[key])
        except (OSError,ValueError,KeyError) as error:
            print(json.dumps(dict(tape=key,excluded=str(error))),flush=True)
            continue
        pos = [i for i in pos if doc["rows"][i]["time_ns"]+EXECUTE_STEPS*PERIOD_NS<tick]
        if not pos:
            continue
        ordered = sorted(pos,key=lambda i:doc["rows"][i]["time_ns"])
        earliest = doc["rows"][ordered[0]]["time_ns"]
        near,far = [],[]
        for i in indices:
            d=doc["rows"][i]
            lag = earliest-d["time_ns"]
            if d["stage"] not in KINDS or lag<450_000_000 or lag>10_000_000_000 or not open_candidate(state[i],action[i]):
                continue
            dist = np.linalg.norm(state[i,:3]-state[ordered[0],:3])
            if .012<=dist<.12:
                near.append(i)
            elif .12<=dist<.46:
                far.append(i)
        if not (near or far):
            continue
        samples = index_frames(tape/"samples.jsonl")
        for pool,truth,cap in ((ordered,1,4),(near,0,5),(far,0,5)):
            for n in np.linspace(0,len(pool)-1,min(cap,len(pool)),dtype=int):
                d = doc["rows"][pool[n]]
                row=samples[d["time_ns"]]
                wrist = tape/row["wrist"]
                if ((d["site"],d["tree"])!=(sources[key]["site"],sources[key]["tree"]) or str(wrist) not in pins or
                        not age_allowed(row,"wrist_ns",MAX_CAMERA_AGE_NS) or
                        not age_allowed(row,"feedback_ns",MAX_JOINT_AGE_NS)):
                    raise ValueError("A valid sample must match the signed observed image and physical tree")
                admit(wrist,truth,d,"train")
        freeze |= pins
    encoded = a.held/"observed_prefixes.npz"
    paths=defaultdict(list)
    for path in held["inputs"]:
        name=Path(path)
        if name.name.endswith("_wrist.jpg"):
            paths[name.parent.name,name.name].append(name)
    with np.load(encoded,allow_pickle=False) as f:
        for row,s,t in zip(held["rows"],f["state"],f["actions"],strict=True):
            if row["tree"] not in blocked:
                raise ValueError("Independent closures may never be seen by the fitted encoder")
            if row["stage"]=="close" and strong_closing(s[7],t[:,6]):
                truth=1
            elif row["stage"]=="approach" and open_candidate(s,t):
                truth=0
            else:
                continue
            image, = paths[row["site"],f"{row['time_ns']}_wrist.jpg"]
            admit(image,truth,row,"test")
    train = {r["tree"] for r,y in zip(desc,labels,strict=True) if r["role"]=="train" and y}
    select = lambda tree:hashlib.sha256(f"wrist-optical-calibration-545/{tree}".encode()).hexdigest()
    reserved = set(sorted(train,key=select)[:3])
    for r in desc:
        if r["role"]=="train" and r["tree"] in reserved:
            r["role"]="validation"
    counts = {k:Counter(y for r,y in zip(desc,labels,strict=True) if r["role"]==k) for k in ("train","validation","test")}
    if len(train-reserved)<7 or any(min(n[0],n[1])<8 for n in counts.values()):
        raise ValueError(f"The optical assay needs adequate samples and tree diversity: {counts}")
    require_hashes(freeze)
    a.output.mkdir(parents=True,exist_ok=False)
    pixels=a.output/"wrist_variants.npz"
    np.savez_compressed(pixels,images=np.asarray(frames),labels=np.asarray(labels))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=desc,arrays=str(pixels),counts=counts,
        variants=["full","low_crop","high_crop"],fixed_crop_pixels=list(aperture()),
        inputs=freeze|fingerprints([pixels,encoded]),scope="Image-only optical objective. No motion or contact is inferred."))
    print(json.dumps(dict(counts=counts,train_trees=len(train-reserved),validation_trees=sorted(reserved))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","admission","provenance","held","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    make(p.parse_args())
