"""Label image contact points using actual end-effector measurements, not fruit poses."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .continuous_joint_observation import index_frames
from .continuous_rgb_targets import sized_rgb, view_center
from .parked_scene import WRIST_FOV
from .task_vla_wire import OVERVIEW_FOV
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "orchard-physical-tcp-contact-projection-v1"
ROLES = ("train","validation","test")
EARLY = frozenset(("launch","approach","curved_approach","close"))
BASE_IDENTITY = np.array([0.,0.,0.,0.,0.,0.,1.])


def projected(point, fov, rgb):
    """Use RGB only to reject out-of-view or visually unsupported contact marks."""
    x,y,z = point
    if not np.isfinite(point).all() or x < .075 or x > 1.3:
        return None
    focal = rgb.shape[1] / (2*math.tan(fov/2))
    u,v = rgb.shape[1]/2-focal*y/x, rgb.shape[0]/2-focal*z/x
    if not 7 <= u < rgb.shape[1]-7 or not 7 <= v < rgb.shape[0]-7:
        return None
    patch = rgb[int(v)-3:int(v)+4,int(u)-3:int(u)+4].astype(np.float32)
    white_gripper = (patch.mean(axis=2) >= 205.) & (np.ptp(patch,axis=2) <= 22.)
    if np.mean(white_gripper) > .3:
        return None
    radius = int(np.clip(focal*.022/x, 12, 65))
    left,right = max(0, int(u)-radius), min(rgb.shape[1], int(u)+radius+1)
    top,bottom = max(0, int(v)-radius), min(rgb.shape[0], int(v)+radius+1)
    r,g,b = rgb[top:bottom,left:right].astype(np.float32).transpose(2,0,1)
    yy,xx = np.mgrid[top:bottom,left:right]
    red = (r >= 10.) & (r >= 1.65*g+4.) & (r >= 1.25*b+4.)
    in_view = ((xx-u)**2+(yy-v)**2) <= radius**2
    if np.count_nonzero(in_view & red) < 12:
        return None
    return [u*.4, 32.+v*.4]


def decode(path):
    with Image.open(path) as img:
        p = np.asarray(img.convert("RGB"))
    if p.shape != (480,640,3):
        raise ValueError("The calibrated native view changed resolution")
    return p


def projection_rows(proof, candidate_rows, partial=None):
    folder = proof.parent if partial is None else Path(partial["tape"]).parents[1]
    pick_file, trace, mission = (folder/f for f in ("physical_pick.json","stem_trace.jsonl","scene/rdk/mission.json"))
    data = read(proof)
    approved = data.get("signed",data.get("inputs",{}))
    actual = list(map(json.loads,trace.read_text().splitlines()))
    if partial is None:
        pick = read(pick_file)
        require_hashes(approved | pick["evidence"])
        site, grip, detach = data["site"], pick["grip"], pick["break_event"]
        if site != pick["site"] or len(pick["tray_positions"]) != 5:
            raise ValueError("The camera rows do not belong to the completed episode")
        checked = [pick_file]
    else:
        if data["schema"] != "actual-orchard-incomplete-pick-stage-supervision-v1" or partial not in data["cases"]:
            raise ValueError("Require separately witnessed partial contact supervision")
        site, harvest = partial["site"], folder/"harvest.json"
        held, = [e for e in read(harvest)["events"] if e["event"] == "continuous_bilateral_dwell"]
        grip, = [e for e in actual if e["event"] == "established_grip" and e.get("fruit") == held["model"]]
        detach, = [e for e in actual if e["event"] == "break" and e.get("fruit") == held["model"]]
        checked = [harvest]
    if (grip not in actual or detach not in actual or grip["fruit"] != detach["fruit"] or
            not detach["left"] or not detach["right"] or not grip["sim_s"] < detach["sim_s"]):
        raise ValueError("Require the same measured two-pad grip before actual detachment")
    tape = folder/"continuous"/site
    logs = tape/"samples.jsonl"
    samples = index_frames(logs)
    grip_ns = round(grip["sim_s"]*1.e9)
    nearest = min(samples, key=lambda t: abs(t-grip_ns))
    if abs(nearest-grip_ns) > 100_000_000 or not 0 <= nearest-samples[nearest]["feedback_ns"] <= 55_000_000:
        raise ValueError("The grip event has no causal measured arm frame nearby")
    tcp_at_contact = np.asarray(samples[nearest]["measured"][:3])
    # Only the camera calibration is read. No scene fruit positions are used.
    overview = read(mission)["task_overview_pose"]
    evidence = fingerprints([proof,*checked,trace,mission,logs])
    good, previous = [], 0
    for r in sorted(candidate_rows,key=lambda row: row["time_ns"]):
        stamp = r["time_ns"]
        if not 160_000_000 <= grip_ns-stamp <= 8_000_000_000 or (previous and stamp-previous < 500_000_000):
            continue
        rec = samples[stamp]
        if (rec["feedback_ns"] > stamp or stamp-rec["feedback_ns"] > 55_000_000
                or any(not 0 <= stamp-rec[k] <= 80_000_000 for k in ("wrist_ns","overview_ns"))
                or abs(rec["wrist_ns"]-rec["overview_ns"]) > 55_000_000):
            continue
        paths = [tape/rec[k] for k in ("wrist","overview")]
        if any(str(p.resolve()) not in approved for p in paths):
            continue
        rgb = [decode(p) for p in paths]
        centres = view_center(tcp_at_contact, BASE_IDENTITY, np.asarray(rec["measured"][:7]), overview)
        targets = [projected(p,f,img) for p,f,img in zip(centres,(WRIST_FOV,OVERVIEW_FOV),rgb,strict=True)]
        if not any(p is not None for p in targets):
            continue
        pixels = [p if p is not None else [-1.,-1.] for p in targets]
        good.append((r | dict(images=list(map(str,paths)),grip_feedback_ns=nearest),[sized_rgb(img) for img in rgb],pixels))
        evidence |= fingerprints(paths)
        previous = stamp
    return good,evidence


def build(corpus,out):
    manifest, source = corpus/"manifest.json", corpus/"local_provenance.json"
    doc, provenance = read(manifest),read(source)
    candidate = defaultdict(list)
    for r in doc["rows"]:
        if r["scope"] in ("physical_complete","certified_pretransfer_only") and r["stage"] in EARLY:
            candidate[r["tape"]].append(r)
    rows, rgb, pixels, rejected = [],[],[],[]
    pins = fingerprints([manifest, source, Path(__file__)])
    sources = [r for r in provenance["sources"] if r["scope"]=="physical_complete"]
    for proof in {Path(r["proof"]) for r in provenance["sources"] if r["scope"]=="certified_pretransfer_only"}:
        doc = read(proof)
        require_hashes(doc["inputs"])
        sources.extend(r | dict(proof=str(proof), partial_contact=r) for r in doc["cases"])
    for taken in sorted(sources,key=lambda r:(r["tree"],r["site"],r.get("tape",r["proof"]))):
        proof = Path(taken["proof"])
        lookup = taken.get("tape", str(proof.parent/"continuous"/taken["site"]))
        if lookup not in candidate:
            continue
        allowed = candidate[lookup]
        if any(row["tree"]!=taken["tree"] or row["site"]!=taken["site"] for row in allowed):
            raise ValueError("A camera tape crossed original orchard identities")
        try:
            frames, evidence = projection_rows(proof,allowed,taken.get("partial_contact"))
        except (ValueError, OSError, KeyError) as error:
            rejected.append(dict(proof=str(proof),reason=str(error)))
            continue
        if not frames:
            rejected.append(dict(proof=str(proof),reason="no visually supported pre-contact image"))
        for r,x,y in frames:
            rows.append(r)
            rgb.append(x)
            pixels.append(y)
        pins |= evidence
    if not rows:
        raise ValueError("No authorized original camera frames show a measured contact point")
    require_hashes(pins)
    out.mkdir(parents=True,exist_ok=False)
    archive = out/"frames.npz"
    np.savez_compressed(archive, views=np.asarray(rgb,dtype=np.uint8), pixels=np.asarray(pixels,dtype=np.float32),
        tree=np.array([r["tree"] for r in rows]), role=np.array([r["split"] for r in rows]))
    summary = {role: dict(frames=sum(r["split"]==role for r in rows),
        trees=len({r["tree"] for r in rows if r["split"]==role}),
        views=dict(Counter(cam for r,uv in zip(rows,pixels,strict=True) if r["split"]==role
                           for cam,point in zip(("wrist","overview"),uv,strict=True) if point[0]>=0))) for role in ROLES}
    save(out/"dataset.json",dict(schema=SCHEMA, counts=summary, rows=rows, rejected=rejected,
        inputs=pins | fingerprints([archive]),
        scope="2D projections of the measured TCP at actual physical contact; there are no scene target positions or actions here."))
    print(json.dumps(dict(counts=summary,rejected=len(rejected))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "output"):
        p.add_argument("--"+field,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    build(a.corpus,a.output)
