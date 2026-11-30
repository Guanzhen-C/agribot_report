"""Recompute route and wood-occlusion evidence from measured software trials."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import RADIAL_APPLE_M
from .joint_stations import read, save
from .mobile_map import Grid
from .stem_transport_mobile_result import verify
from .wood_visibility import WoodVisibility, inspect_view


def traces(path, goal):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    active = [r for r in rows if r["permitted"]]
    if not active:
        return rows, None
    x,y,h = goal
    excess = np.array([(r["pose"][0]-x)*math.cos(h)+(r["pose"][1]-y)*math.sin(h) for r in active])
    closest = min(active,key=lambda r:math.dist(r["pose"][:2],goal[:2]))
    farthest = active[int(np.argmax(excess))]
    return rows,dict(active_samples=len(active),closest_goal_m=math.dist(closest["pose"][:2],goal[:2]),
                     max_projection_past_goal_m=max(0.,float(excess.max())),
                     drive_at_farthest_mps=farthest["drive_command"][0], last_drive_sample=farthest,
                     active_drive_sources=sorted({r["drive_source"] for r in active}))


def center(site):
    return np.asarray(site["socket_pose"][:3])-[0.,0.,RADIAL_APPLE_M]


def image(output, grid, paths, records, chosen, frame, observations):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig,(ax,camera) = plt.subplots(1,2,figsize=(11,4.0),gridspec_kw={"width_ratios":[1.,1.25]},layout="constrained")
    x,y,_ = grid.config["origin"]
    res = grid.config["resolution"]
    ax.imshow(np.asarray(grid.pixels),cmap="gray",vmin=0,vmax=255,
              extent=[x,x+grid.pixels.width*res,y,y+grid.pixels.height*res])
    coords = []
    for part in ("ingress","egress"):
        xy = np.asarray(chosen[part]["selected"]["path"])
        coords.extend(xy[:,:2].tolist())
        ax.plot(*xy[:,:2].T,"k--",linewidth=1.2,label="Screened path" if part=="ingress" else "_nolegend_")
    for label,rows,color in zip(("Native MPPI","Guarded tracking"),paths,("#b41127","#00667b"),strict=True):
        xy = np.asarray([r["pose"][:2] for r in rows])
        coords.extend(xy.tolist())
        ax.plot(*xy.T,color=color,linewidth=2,label=label)
    ax.scatter(*chosen["park"][:2],s=52,color="black",marker="+",linewidths=1.5,label="Pick pose")
    a,b = np.asarray(coords).T
    ax.set(xlim=[a.min()-.25,a.max()+.25],ylim=[b.min()-.25,b.max()+.25],xlabel="Map x (m)",ylabel="Map y (m)",
           title="Ingress and the unexecuted egress")
    ax.legend(loc="lower right",fontsize=7.5,framealpha=.94)
    camera.imshow(frame)
    for i,item in enumerate(records):
        u,v = item["surface"][0]["uv"]
        camera.scatter(u,v,color=("#e9ad42","#5ae1dd")[i],s=85,facecolors="none",linewidths=1.6,
                       label=("Projected target (occluded)","Projected context")[i])
    for candidate in observations:
        u,v = (2*x for x in candidate["uv"])
        camera.scatter(u,v,s=70,marker="+",color="white",linewidths=1.7)
    camera.set_title("Archived front RGB frame (+ detected components)")
    camera.axis("off")
    camera.legend(loc="upper right",fontsize=7.5,framealpha=.87)
    fig.savefig(output,dpi=190)
    plt.close(fig)


def audit(args):
    cfg, screen, cat = (read(p) for p in (args.guard_protocol,args.screen,args.catalogue))
    require_hashes(cfg["inputs"] | cat["fingerprints"])
    plan, = [Path(k) for k in cfg["inputs"] if Path(k).name=="mobile_plan.json"]
    spec = read(plan)
    require_hashes(spec["inputs"])
    route, = spec["routes"]
    selected, = [r for r in screen["rows"] if r["pose_index"]==screen["selected_pose"]]
    pair_names = [selected["site"],selected["geometric_pair"]["context_site"]]
    baseline = verify(spec,plan,route,"temporal",args.baseline_code,args.baseline)
    guarded = verify(spec,plan,route,"temporal",args.guarded_code,args.guarded)
    paths, stats = zip(*(traces(root/"nav_truth.jsonl",selected["park"]) for root in (args.baseline,args.guarded)),strict=True)
    w = Path(cat["wood_cache"])
    data = read(w)
    wood = WoodVisibility(np.asarray(data["vertices_in_world"])[data["triangles"]])
    by_name = {item["site"]:item for item in cat["sites"]}
    events = defaultdict(list)
    for e in read(args.guarded/"harvest.json")["events"]:
        events[e["event"]].append(e)
    park, = events["paper_parking_observed"]
    made, = events["paper_visual_target_proposed"]
    instruction, = events["paper_paired_instruction_check"]
    base = park["base_in_world"]
    frame = args.guarded/"whole_task/visual_target_frame.npz"
    if (args.output.exists() or args.figure.exists() or
            str(args.baseline/"nav_truth.jsonl") not in cfg["inputs"] or
            str(args.screen) != cfg["screening"] or str(args.catalogue) not in screen["inputs"] or
            file_hash(args.catalogue) != screen["inputs"][str(args.catalogue)] or
            not 0. <= made["frame_stamp_ns"]/1e9-park["sim_time"] <= .6):
        raise ValueError("Do not overwrite audit outputs or mix unassociated observations")
    corpus = read(args.detector_corpus)
    fit_dir = args.detector_corpus.parent
    fit = read(fit_dir/"fit.json")
    if fit["corpus_sha256"] != file_hash(args.detector_corpus) or made["fit_sha256"] != file_hash(fit_dir/"fit.json"):
        raise ValueError("Detector lineage does not match the recorded native frame")
    with np.load(frame,allow_pickle=False) as raw:
        if raw["stamp_ns"].item()!=made["frame_stamp_ns"]:
            raise ValueError("Archived image stamp differs from the detector input")
        rgb, depth, camera = raw["rgb"],raw["depth_m"],raw["camera_in_base"]
        fov = float(raw["fov"])
    views = [inspect_view(wood,base,camera,center(by_name[name]),shape=depth.shape,depth=depth,fov=fov)|dict(site=name)
             for name in pair_names]
    rotation = Rotation.from_quat(base[3:])
    candidates = []
    for detected in made["candidates"]:
        point = rotation.apply(detected["center_in_base"])+base[:3]
        distances = {name:math.dist(point,center(by_name[name])) for name in pair_names}
        candidates.append(dict(uv=detected["uv"],nominal_registered_distances_m=distances))
    observed = read(args.pose_records)
    if file_hash(args.pose_records) != screen["inputs"].get(str(args.pose_records)):
        raise ValueError("Pose records do not match the sealed screen")
    item, = [r for r in observed["records"] if (r["site"],r["index"])==(pair_names[0],selected["pose_index"])]
    expected_views = [inspect_view(wood,b,camera,center(by_name[pair_names[0]]),fov=fov)
                      for b in [item["base"],*(h["pose"] for h in item["robust"] if "pose" in h)]]
    train_detector = {t for row in corpus["scenes"]["train"] for t in row["labelled_trees"]}
    grid = Grid.read(args.guarded/"scene/navigation_map/map.yaml")
    image(args.figure,grid,paths,views,selected,rgb,made["candidates"])
    report = dict(sources=fingerprints([args.guard_protocol,plan,args.screen,args.catalogue,args.pose_records,w,frame,
                  Path(__file__),Path(__file__).with_name("wood_visibility.py"),args.detector_corpus,fit_dir/"fit.json",
                  grid.path,grid.image_path,args.figure]),station=selected["pose_index"],target=pair_names[0],
                  baseline=baseline|dict(raw_nav=stats[0]), guarded=guarded|dict(raw_nav=stats[1]),
                  instruction_check=dict(passed=instruction["passed"],actual=instruction["actual_action"],
                                         counterfactual=instruction["alternative_action"]),
                  actual_visibility=views,geometric_nominal_and_perturbed=expected_views,detector_candidates=candidates,
                  detector_training_overlap={s:by_name[s]["tree"] in train_detector for s in pair_names},
                  approximate_calibration="Nominal socket centres projected from the measured parking pose before the image; never used to retarget the online policy.")
    save(args.output,report)
    print(json.dumps(dict(baseline=stats[0],guarded_ingress=guarded["observed_legs"],
                          full_task=guarded["full_task"],foreground={v["site"]:v["foreground"] for v in views},
                          detector_training_overlap=report["detector_training_overlap"])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("guard-protocol","screen","catalogue","baseline","guarded","detector-corpus","pose-records","output","figure"):
        p.add_argument("--"+key,type=lambda value: Path(value).resolve(),required=True)
    p.add_argument("--baseline-code",type=int,required=True)
    p.add_argument("--guarded-code",type=int,required=True)
    audit(p.parse_args())


if __name__=="__main__":
    main()
