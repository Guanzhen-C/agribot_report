"""Enroll modern panorama-native closed-loop evidence for the same teacher recorder."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from . import collect_visited_full_harvest as target
from .approach_capture import fingerprints,require_hashes
from .continuous_native_joint_panorama_live import native_lineage
from .joint_stations import read


def checked(root,spec,manifest):
    rows=read(manifest)["rows"]
    cases=[r for r in rows if r["site"]==spec["site"]]
    trees={r["tree"] for r in cases}
    if len(trees)!=1 or any(r["tree"] in trees and r["split"]!="train" for r in rows):
        raise ValueError("Do not use any held tree to correct the VLA")
    protocol,world,receipt=(root/p for p in ("protocol.json","scene/world.sdf","native_joint_lineage.json"))
    original,record=read(protocol),read(receipt)
    trace=root/"native_gripper_contact.jsonl"
    plugin=ET.parse(world).find(".//plugin[@name='apple_research_gripper_observer']")
    if (plugin is None or Path(plugin.findtext("trace"))!=trace or
            Path(plugin.attrib["filename"]).name!="libapple_research_gripper_observer.so" or
            plugin.attrib["filename"] not in original["inputs"] or not trace.is_file() or
            original.get("overview_panorama")!=optics.document() or
            original["site"]!=spec["site"] or not np.allclose(original["park"],spec["park"],rtol=0.,atol=1.e-6)
            or record["closed_loop_complete"] or record["physically_broken"] or not record["certified_native_requests"]):
        raise ValueError("Require an unfinished, truly observed original panorama-native closed loop")
    audit=native_lineage(root)
    if any(audit[k]!=record[k] for k in ("requests","certified_native_requests","finished")) or audit["finished"]<5:
        raise ValueError("The authoritative publication receipt does not reproduce")
    first=target.source.contact_time(json.loads(line) for line in trace.read_text().splitlines())
    established=[]
    for log in sorted(root.glob("chunk_????.json")):
        summary=read(log)
        if not summary.get("finished") or not summary.get("issued"):
            continue
        csv=log.with_suffix(".npz")
        with np.load(csv,allow_pickle=False) as doc:
            ns=int(doc["sampled_ns"])
            raw=root/"panorama_sources"/f"{ns}.npz"
            with np.load(raw,allow_pickle=False) as images:
                stamps=images["stamps_ns"]
                expected=np.stack((images["wrist"],optics.project({k:images[k] for k in optics.CAMERA_YAW})))
                if (not np.array_equal(expected,doc["observations"]) or summary["stamp_ns"]!=ns or len(stamps)!=4
                        or max(stamps)-min(stamps)>MAX_STEREO_SKEW_NS or
                        any(not 0<=ns-t<=MAX_CAMERA_AGE_NS for t in stamps) or
                        not 0<=ns-int(doc["joint_ns"])<=MAX_JOINT_AGE_NS):
                    raise ValueError("The observed VLA images, joints and finished motion are not from the same decision")
            established.append(dict(raw=csv,trace=log,joints=doc["joints"],tcp=doc["measured"],stamp=ns,
                                    optical=raw,region="unfinished_approach"))
    selected=target.source.select_frontier(established,first)
    if not selected:
        raise ValueError(f"No suitable independently observed off-target state from {spec['site']}")
    pins=original["inputs"]|audit["inputs"]|fingerprints([manifest,protocol,world,receipt,trace,Path(__file__),
        root/"scene/vehicle.urdf",*(r[k] for r in selected for k in ("raw","trace","optical"))])
    require_hashes(pins)
    return selected,pins


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","teacher","manifest"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--archive",action="append",type=lambda s:Path(s).resolve(),default=[])
    p.add_argument("--per-tree",type=int,choices=(1,2,3),default=1)
    with patch.object(target.source,"checked_packets",checked):
        target.register(p.parse_args())
