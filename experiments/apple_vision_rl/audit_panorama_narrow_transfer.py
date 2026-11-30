"""Check a local RGB encoder on calibrated perspective crops of actual panoramas."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import orchard_overview_panorama as optics
from .build_observed_panorama_fruit_instances import SCHEMA as BODY_SCHEMA
from .build_panorama_visible_contacts import raster
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_rgb_grounding import CELL, GRID, RGBGrounding, SCHEMA as HEAD_SCHEMA
from .fit_panorama_visible_contacts import PanoramaRGB
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "native-pano-calibrated-local-rgb-holdout-v1"


def direction(u,v,yaw):
    focal = 128./np.tan(optics.STOCK_FOV/2.)
    rays = np.stack((np.ones_like(u),(127.5-u)/focal,(127.5-v)/focal),axis=-1)
    axis = Rotation.from_euler("z",yaw)*Rotation.from_euler("xyz",optics.MOUNT[3:])
    return axis.apply(rays.reshape(-1,3)).reshape(rays.shape)


@lru_cache(maxsize=3)
def lookup(yaw):
    y,x = np.indices((192,256),dtype=float)
    d = direction(x,y+32.,yaw)
    az = np.rad2deg((np.arctan2(d[...,1],d[...,0])-optics.MOUNT[-1]+np.pi) % (2.*np.pi)-np.pi)
    el = np.rad2deg(np.arctan2(d[...,2],np.linalg.norm(d[...,:2],axis=-1)))
    lo,hi = optics.HORIZONTAL
    down,up = optics.VERTICAL
    return np.stack(((up-el)/(up-down)*256.-.5,(hi-az)/(hi-lo)*256.-.5))


def perspective(image,yaw):
    if image.shape!=(3,256,256) or image.dtype!=np.uint8:
        raise ValueError("Require the exact original native panorama pixels")
    out = np.zeros_like(image)
    for i in range(3):
        out[i,32:224] = map_coordinates(image[i],lookup(yaw),order=1,mode="constant",cval=0,prefilter=False)
    return out


@torch.inference_mode()
def candidates(head,image):
    views = np.stack([perspective(image,yaw) for yaw in optics.CAMERA_YAW.values()])
    x = torch.from_numpy(views).float()/127.5-1.
    logits = head.map(x,torch.ones(len(x),dtype=torch.int64)).flatten(1)
    observed = F.max_pool2d((x.amax(1,keepdim=True)>-.985).float(),8).flatten(1).bool()
    rows = []
    for (name,yaw),raw,visible in zip(optics.CAMERA_YAW.items(),logits,observed,strict=True):
        valid = visible & (raw>-1.e3)
        if valid.sum()<32:
            continue
        score = raw.masked_fill(~valid,-1.e4).softmax(0)
        i = int(score.argmax())
        u,v = (i%GRID+.5)*CELL,(i//GRID+.5)*CELL
        q = raster(direction(np.asarray(u),np.asarray(v),yaw))
        rows.append(dict(camera=name,uv=q,confidence=float(score[i])))
    if not rows:
        raise ValueError("No real camera rays could be reprojected")
    return sorted(rows,key=lambda r:-r["confidence"])


@torch.inference_mode()
def compare(local,stock,image,points):
    proposals = candidates(local,image)
    x = torch.from_numpy(image[None]).float()/127.5-1.
    p = stock.readout(stock.map(x,torch.ones(1,dtype=torch.int64)))[0]
    before = ((p[:2]+1.)*128.).numpy()
    distances = lambda q: float(np.min(np.linalg.norm(points-q,axis=1)))
    return dict(stock_uv=before.tolist(),local=proposals,stock_readout_error_px=distances(before),
                local_top_error_px=distances(proposals[0]["uv"]),local_candidates_min_error_px=min(
                    distances(r["uv"]) for r in proposals))


def run(a):
    narrow_file = a.narrow/"dataset.json"
    optical,head,contact,body,fit = map(read,(narrow_file,a.head,a.panorama,a.instances,a.fit))
    launch = Path(fit["results"][TCP_AND_JOINTS]["weights"])
    model = Path(head["head"])
    files = [narrow_file,a.head,a.panorama,a.instances,a.fit,launch,model,Path(__file__)]
    pins = fingerprints(files)
    seen = {r["tree"] for r in optical["rows"]}
    if (head["schema"]!=HEAD_SCHEMA or body["schema"]!=BODY_SCHEMA or
            head["inputs"].get(str(narrow_file))!=pins[str(narrow_file)] or head["head_sha256"]!=pins[str(model)] or
            fit["results"][TCP_AND_JOINTS]["weights_sha256"]!=pins[str(launch)]):
        raise ValueError("Only a local visual head trained with the frozen held-tree exclusion may be reviewed")
    for source in (optical,head,contact,body):
        if any(pins[k]!=source["inputs"][k] for k in pins.keys()&source["inputs"].keys()):
            raise ValueError("Conflicting original orchard source hashes")
        pins |= source["inputs"]
    require_hashes(pins)
    local,stock = RGBGrounding().eval(),PanoramaRGB().eval()
    local.load_state_dict(load_file(model,device="cpu"))
    with safe_open(launch,framework="pt",device="cpu") as weights:
        stock.load_state_dict({k:weights.get_tensor(f"panorama.{k}").float() for k in stock.state_dict()})
    raw_contact = a.panorama.parent/"frames.npz"
    with np.load(raw_contact,allow_pickle=False) as f:
        contact_frames,points = f["rgb"],f["position"]
    with np.load(body["arrays"],allow_pickle=False) as f:
        body_frames = f["images"]
    rows = []
    for name,records,images in (("physical_contact",contact["rows"],contact_frames),("static_body",body["rows"],body_frames)):
        for i,r in enumerate(records):
            if r["role"]=="train":
                continue
            if r["tree"] in (seen|set(optical["route_holdout"])) or r["tree"] not in optical["excluded_review_trees"]:
                raise ValueError("Review only unrelated optical calibration trees, never the final route cases")
            xy = (points[i:i+1] if name=="physical_contact" else
                  np.asarray([x["centroid_uv"] for x in r["instances"]]))
            rows.append(dict(kind=name,tree=r["tree"],site=r["site"],role=r["role"],reference=xy.tolist()) |
                        compare(local,stock,images[i],xy))
    metrics = {}
    for kind in ("physical_contact","static_body"):
        subset = [r for r in rows if r["kind"]==kind]
        metrics[kind] = {k:float(np.median([r[k] for r in subset])) for k in (
            "stock_readout_error_px","local_top_error_px","local_candidates_min_error_px")}
        metrics[kind]["trees"] = len({r["tree"] for r in subset})
    pins |= fingerprints([raw_contact])
    require_hashes(pins)
    save(a.output,dict(schema=SCHEMA,metrics=metrics,rows=rows,inputs=pins,
        scope="Pixel-only proposal transfer, not an action experiment. Body and grip locations are not interchangeable. "
              "The minimum over proposals uses the reference post hoc and is not a selected prediction or a pick."))
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("narrow","head","panorama","instances","fit","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
