"""Separate actual panoramic target support from the deployed image feature's readout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from safetensors import safe_open
from scipy.spatial.transform import Rotation
import torch

from .. import orchard_overview_panorama as optics
from ..build_panorama_visible_contacts import raster
from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_STEREO_SKEW_NS
from ..continuous_joint_observation import TCP_AND_JOINTS
from ..fit_panorama_visible_contacts import PanoramaRGB
from .approach_capture import fingerprints, require_hashes
from .audit_measured_orchard_camera_occlusion import asset, mesh, verify_cameras
from .audit_orchard_closure_alternatives import combine, stems, transform
from .joint_stations import read, save


def panorama_rays():
    u = (np.arange(256,dtype=float)+.5)/256.
    lo,hi = optics.HORIZONTAL
    down,up = optics.VERTICAL
    yaw,pitch = np.meshgrid(optics.MOUNT[-1]+np.deg2rad(hi-u*(hi-lo)),np.deg2rad(up-u*(up-down)))
    xyz = np.stack((np.cos(yaw)*np.cos(pitch),np.sin(yaw)*np.cos(pitch),np.sin(pitch)),axis=-1)
    views = np.stack([optics.ray_table(name,optics.WIDE_FOV)[1] for name in optics.CAMERA_YAW])
    return xyz,views.max(axis=0)>0.,views.argmax(axis=0)


def object_pixels(rays,eye,center,radius):
    offset = center-eye
    projected = rays@offset
    delta = projected**2-offset@offset+radius**2
    depth = projected-np.sqrt(np.maximum(delta,0.))
    return (delta>=0.)&(depth>.02),depth


def red_support(img,core,ring):
    r,g,b = img.astype(np.float32)
    red = (r>=10.)&(r>=1.6*g+4.)&(r>=1.22*b+4.)
    return dict(red_in_clear_projection=int((red&core).sum()),red_in_local_ring=int((red&ring).sum()),
                red_fraction_in_clear_projection=float((red&core).sum()/max(1,core.sum())),
                red_fraction_in_local_ring=float((red&ring).sum()/max(1,ring.sum())))


def measured(case,record,document):
    packet = case/record["frame"]
    with np.load(packet,allow_pickle=False) as f:
        stamp = int(f["sampled_ns"])
        filename = case/"panorama_sources"/f"{stamp}.npz"
        with np.load(filename,allow_pickle=False) as original:
            times = original["stamps_ns"]
            views = optics.project({k:original[k] for k in optics.CAMERA_YAW})
        if (len(times)!=4 or max(times)-min(times)>MAX_STEREO_SKEW_NS or
                not all(0<=stamp-t<=MAX_CAMERA_AGE_NS for t in times) or
                not np.array_equal(views,f["observations"][1]) or
                any(str(p) not in document for p in (packet,filename))):
            raise ValueError("Evaluate only exact already signed panoramic input, not a synthesized image")
    return views


@torch.inference_mode()
def run(a):
    witness = read(a.visibility)
    site = witness["site"]
    case = a.run/"episodes"/site
    stop,scene,protocol = case/"route_stop_result.json",a.run/"scene/world.sdf",a.run/"verified_route_vla.json"
    fit,park = read(a.fit)["results"][TCP_AND_JOINTS],read(stop)
    weights = Path(fit["weights"])
    pins = fingerprints([a.visibility,stop,scene,protocol,a.fit,weights,a.wood,a.canopy,Path(__file__),Path(optics.__file__)])
    if (any(witness["inputs"].get(str(p))!=pins[str(p)] for p in (stop,scene,a.wood,a.canopy)) or
            fit["weights_sha256"]!=pins[str(weights)] or read(protocol)["inputs"].get(str(weights))!=fit["weights_sha256"] or
            park["tray"]):
        raise ValueError("The model, stopped geometry and raw panorama must be the original failed independent run")
    pins |= witness["inputs"]
    require_hashes(pins)
    model = PanoramaRGB().eval()
    with safe_open(weights,framework="pt",device="cpu") as f:
        subset = {k:f.get_tensor(f"panorama.{k}").float() for k in model.state_dict()}
    model.load_state_dict(subset)
    tree = ET.parse(scene).getroot().find("world")
    verify_cameras(tree)
    orchard = tree.find("model[@name='orchard_geometry']")
    wood,leaves = (mesh(p,asset(orchard,name)) for p,name in ((a.wood,"trunks"),(a.canopy,"leaves")))
    fruit_model = tree.find(f"model[@name='{park['model']}']")
    fruit_link = fruit_model.find("link[@name='fruit']")
    body = fruit_link.find("collision[@name='fruit_body']")
    center,_ = combine(combine(transform(fruit_model),fruit_link),body)
    radius = float(body.findtext("geometry/sphere/radius"))
    stem,_,_,kind = stems(scene)[park["model"]]
    if kind!="physical" or not .030<radius<.040:
        raise ValueError("This observation must concern the unmoved physical apple, not decorative fruit")

    base = np.asarray(park["parked_base_in_world"])
    orientation = Rotation.from_quat(base[3:])
    eye = base[:3]+orientation.apply(optics.MOUNT[:3])
    rays,recorded,winners = panorama_rays()
    rays = orientation.apply(rays.reshape(-1,3)).reshape(rays.shape)
    mask,d = object_pixels(rays,eye,center,radius)
    admitted = mask&recorded
    samples = eye+rays[admitted]*d[admitted,None]
    unobstructed = ~wood.occluded(eye,samples)
    through_leaf = np.flatnonzero(unobstructed)
    unobstructed[through_leaf] &= ~leaves.occluded(eye,samples[through_leaf])
    clear = np.zeros_like(mask)
    clear[admitted] = unobstructed
    pos = np.asarray(raster(orientation.inv().apply(center-eye)))
    true_contact = np.asarray(raster(orientation.inv().apply(stem-eye)))
    grid = np.indices((256,256))[::-1].transpose(1,2,0)
    ring = recorded&~mask&(np.linalg.norm(grid-pos,axis=-1)<=14.)
    if not witness["records"]:
        raise ValueError("The held run provides no reconstructable observation on the panorama")

    output = []
    for r in witness["records"]:
        img = measured(case,r,witness["inputs"])
        t = torch.from_numpy(img[None]).float()/127.5-1.
        score = model.map(t,torch.ones(1,dtype=torch.int64))
        features = model.readout(score)[0].numpy()
        projected = (features[:2]+1.)*128.
        peak = model.grid.reshape(2,-1)[:,score.flatten().argmax()].numpy()
        distances = dict(readout_contact_error_px=float(np.linalg.norm(projected-true_contact)),
                         peak_contact_error_px=float(np.linalg.norm(peak-true_contact)))
        output.append(dict(frame=r["frame"],phase=r["state"],learned_uv=projected.tolist(),peak_uv=peak.tolist(),
             peak_probability=float(features[-1]),observed=red_support(img,clear,ring),**distances))
    summary = {}
    for phase in sorted({r["phase"] for r in output}):
        rr = [r for r in output if r["phase"]==phase]
        summary[phase] = dict(frames=len(rr),same_mask_red_support_frames=sum(r["observed"]["red_in_clear_projection"]>=3 for r in rr),
             median_red_pixels=float(np.median([r["observed"]["red_in_clear_projection"] for r in rr])),
             median_readout_error_px=float(np.median([r["readout_contact_error_px"] for r in rr])),
             median_peak_error_px=float(np.median([r["peak_contact_error_px"] for r in rr])))
    count = Counter(winners[clear].tolist())
    coverage = dict(body_uv=pos.tolist(),stem_uv=true_contact.tolist(),geometric_pixels=int(mask.sum()),
          supplied_pixels=int(admitted.sum()),clear_pixels=int(clear.sum()),
          contributing_views={k:count[i] for i,k in enumerate(optics.CAMERA_YAW)})
    require_hashes(pins)
    save(a.output,dict(site=site,coverage=coverage,results=summary,rows=output,inputs=pins,
         scope="Body sphere pixels and analytic wood/canopy ray mask only. Color support is corroboration, not pixel identity or a model action. "
               "The detached image feature is read from the deployed checkpoint; scene geometry does not enter it."))
    print(json.dumps(dict(coverage=coverage,results=summary)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("visibility","run","fit","wood","canopy","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
