"""Keep pre-harvest launch vetoes in their original registered denominator."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_oblique_mobile import out_path


JOINT_TRAJECTORY = re.compile(r"time \[([0-9.]+)\] updating configuration")


def audit(root,out):
    lock = root/"protocol.json"
    q = read(lock)
    files = q["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(files)
    rows = []
    for j in q["jobs"]:
        r = out_path(j)
        end,log = r.with_suffix(".exit.json"),r.with_suffix(".log")
        receipt = read(end)
        files |= fingerprints([end,log])
        console = log.read_text(errors="replace")
        g,b,h = r/"gazebo.log",r/"bootstrap.log",r/"harvest.json"
        files |= fingerprints([p for p in (g,b,h) if p.is_file()])
        bootstrap = b.read_text(errors="replace") if b.is_file() else ""
        last = max((float(t) for t in JOINT_TRAJECTORY.findall(g.read_text(errors="replace"))),default=None) if g.is_file() else None
        if h.is_file():
            phase = "has_runtime_harvest_trace"
        elif "Initial arm assembly pose was not applied" in bootstrap:
            phase = "startup_joint_settle_timeout"
        elif not g.is_file() and "Another orchard research capture is running" in console:
            phase = "prelaunch_lock_contention"
        else:
            phase = "other_pre_harvest_stop"
        if phase in {"startup_joint_settle_timeout","prelaunch_lock_contention"} and receipt["code"]==0:
            raise ValueError("A failed or unavailable start was recorded as complete")
        rows.append(dict(job=j["id"],tree=j["tree"],phase=phase,return_code=receipt["code"],
                         last_joint_trajectory_sim_s=last,run=str(r)))
    require_hashes(files)
    save(out,dict(inputs=files,rows=rows,counts=Counter(v["phase"] for v in rows),
                  scope="Startup failures are unavailable policy measurements, not resets to a passing target."))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
