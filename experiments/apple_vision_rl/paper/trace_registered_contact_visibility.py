"""Inspect camera visibility against an independently measured same-park grip."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..build_projected_contact_views import BASE_IDENTITY, projected
from ..continuous_rgb_targets import view_center
from ..parked_scene import WRIST_FOV
from ..task_vla_wire import OVERVIEW_FOV
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def classify(point,fov,rgb):
    x,y,z = point
    if x < .075:
        return dict(status="behind_or_too_close",uv=None)
    focal = 640/(2*math.tan(fov/2))
    u,v = 320-focal*y/x,240-focal*z/x
    if not 7 <= u < 633 or not 7 <= v < 473:
        return dict(status="outside_view",uv=None)
    support = projected(point,fov,rgb)
    return dict(status="supported" if support is not None else "not_visually_supported",uv=[.4*u,32+.4*v])


def observed_frames(root,ref):
    protocol, outcome = root/"protocol.json",root/"joint_state_trial.json"
    spec,result = read(protocol),read(outcome)
    if spec["site"]!=ref["site"] or not np.allclose(spec["park"],ref["park"],rtol=0.,atol=1.e-6):
        raise ValueError("Use an independently measured reference at the exact parked original fruit")
    require_hashes(spec["inputs"]|result["inputs"])
    grip = ref["runs"][0]["grip_witness"]
    mount = root/"scene/rdk/mission.json"
    overview = read(mount)["task_overview_pose"]
    target = np.asarray(grip["xyz_m"])
    records, images = [], []
    frozen = [protocol,outcome,mount]
    for packet in sorted(root.glob("chunk_????.npz")):
        with np.load(packet,allow_pickle=False) as data:
            rgb = data["observations"]
            tcp = data["measured"]
            stamp = int(data["sampled_ns"])
        if rgb.shape!=(2,3,256,256) or rgb.dtype!=np.uint8:
            raise ValueError("Expected the exact transmitted calibrated RGB arrays")
        actual = [Image.fromarray(cam.transpose(1,2,0)) for cam in rgb]
        native = [np.asarray(im.crop((0,32,256,224)).resize((640,480))) for im in actual]
        points = view_center(target,BASE_IDENTITY,tcp[:7],overview)
        views = [classify(p,f,x) for p,f,x in zip(points,(WRIST_FOV,OVERVIEW_FOV),native,strict=True)]
        records.append(dict(packet=packet.name,time_ns=stamp,tcp_distance_m=float(np.linalg.norm(tcp[:3]-target)),
                            wrist=views[0],overview=views[1]))
        images.append(actual)
        frozen.append(packet)
    if not records:
        raise ValueError("No transmitted camera packet to audit")
    marked = min(range(len(records)),key=lambda n:records[n]["tcp_distance_m"])
    first = {k: next((i for i,r in enumerate(records) if r[k]["status"]=="supported"),None)
             for k in ("wrist","overview")}
    return dict(site=result["site"], frames=len(records), first_supported=first,
                closest_frame=marked, observations=records), [images[0],images[marked]], frozen


def run(a):
    reference = read(a.reference)
    require_hashes(reference["evidence"])
    values, images, frozen = [], [], [a.reference,Path(__file__)]
    for run in a.run:
        report,pictures,inputs = observed_frames(run,reference)
        values.append(report|{"run":str(run)})
        images.append(pictures)
        frozen.extend(inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    panel = Image.new("RGB",(1024,256*len(values)),(18,22,24))
    for row,(value,views) in enumerate(zip(values,images,strict=True)):
        for phase,pack in enumerate(views):
            item = value["observations"][0 if phase==0 else value["closest_frame"]]
            for eye,image in enumerate(pack):
                camera = ("wrist","overview")[eye]
                im = image.copy()
                d = ImageDraw.Draw(im)
                pos = item[camera]["uv"]
                if pos:
                    x,y = pos
                    d.ellipse((x-5,y-5,x+5,y+5),outline="yellow",width=2)
                state = item[camera]["status"].replace("_"," ")
                d.text((4,6),f"{a.run[row].parent.name[-22:]} / "+
                       ("start" if phase==0 else "closest")+f" / {camera}",fill="white")
                d.text((4,18),state,fill=(230,230,230))
                panel.paste(im,((phase*2+eye)*256,row*256))
    file = a.output/"projected_contact_preview.png"
    panel.save(file)
    save(a.output/"visibility_audit.json",dict(results=values,inputs=fingerprints([*frozen,file]),
        scope="Diagnostic projection from an actual separate successful grip; a supported RGB patch is not proof of true visibility. No feedback to policy."))
    print(json.dumps([{k:r[k] for k in ("run","frames","first_supported","closest_frame")} for r in values]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    p.add_argument("--reference",type=path,required=True)
    p.add_argument("--run",type=path,action="append",required=True)
    p.add_argument("--output",type=path,required=True)
    run(p.parse_args())
