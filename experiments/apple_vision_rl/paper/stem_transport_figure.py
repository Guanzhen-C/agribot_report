"""Render original camera frames for a measured temporal alignment attempt."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from parked_scene import CAMERA,WRIST_FOV,wrist_orientation_in_shell
from .approach_capture import require_hashes
from .joint_stations import read


def project(axis):
    vector = wrist_orientation_in_shell().inv().apply(np.asarray(axis)-CAMERA)
    focal = 320./np.tan(WRIST_FOV/2)
    return np.column_stack((320.-focal*vector[:,1]/vector[:,0],240.-focal*vector[:,2]/vector[:,0]))


def draw(episode,output):
    events = read(episode/"harvest.json")["events"]
    anchors, = (a["anchors"] for a in events if a["event"]=="paper_stem_temporal_anchors")
    move, = (r for r in events if r["event"]=="paper_stem_mobile_axis" and r["accepted"])
    first,second = anchors
    parts = [
        (first["path"],first["sha256"],first["axis"],"A  Pregrasp","Learned depth axis"),
        (second["path"],second["sha256"],second["axis"],"B  Mid-approach","Independent observation"),
        (move["frame"],move["frame_sha256"],move["before"]["axis"],"C  At the stem",
         f'Transported offset {move["before"]["offset_m"]*1000:+.2f} mm'),
        (move["after_frame"],move["after_sha256"],move["after"]["axis"],"D  After correction",
         f'Fresh estimate {abs(move["after"]["offset_m"])*1000:.2f} mm from center')]
    status = read(episode/"mission.json")["status"]
    fig,axes = plt.subplots(1,4,figsize=(11.8,4.30),facecolor="white")
    fig.subplots_adjust(left=.06,right=.97,bottom=.20,top=.77,wspace=.28)
    fig.suptitle("Transporting a learned stem axis through the final approach",x=.055,y=.96,ha="left",
                 fontsize=16,fontweight="bold")
    fig.text(.055,.87,"Native Gazebo wrist RGB with predictions from depth and measured arm poses",
             fontsize=10,color="#53656b")
    for i,(ax,(path,sha,axis,title,explain)) in enumerate(zip(axes,parts,strict=True)):
        require_hashes({path:sha})
        with np.load(path,allow_pickle=False) as f:
            rgb = f["wrist_rgb"]
        row = (55.,335.) if i<2 else (208.,412.)
        col = (218.,423.)
        x0,x1,y0,y1 = map(int,(*col,*row))
        ax.imshow(rgb[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
        if i<2:
            axis_pixel = project(axis)
            ax.plot(*axis_pixel.T,color="#49d6c4",lw=2)
            ax.scatter(*axis_pixel.T,color="#e1fff4",s=11)
        else:
            a,b = np.asarray(axis)
            x = np.array([-.023,-.015,.005])
            points = a+(x[:,None]-a[0])*(b-a)/(b-a)[0]
            pixels = project(points)
            ax.plot(*pixels[:2].T,color="#49d6c4",lw=2)
            ax.plot(*pixels[1:].T,color="#49d6c4",lw=1.7,linestyle="--")
        ax.set(title=title,xlim=col,ylim=row[::-1],xticks=[],yticks=[])
        ax.set_xlabel(explain,fontsize=8.8)
    result = {"mobile_cargo_succeeded":"Full route with cargo verified"}.get(status,"Full route not completed")
    sim = move["actual_local_m"][1]*1000
    fig.text(.06,.075,f"Measured lateral change {sim:+.2f} mm.  {result}.  Dashed: projected continuation.",
             fontsize=10,color="#314e53")
    with output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    draw(args.episode,args.output)


if __name__=="__main__":
    main()
