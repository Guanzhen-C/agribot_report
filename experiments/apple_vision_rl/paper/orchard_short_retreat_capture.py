"""Collect the existing short lift-out branch without weakening a MoveIt check."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from . import orchard_custody_capture as capture
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session
from .stem_match_plan import pose_gap


SCHEMA = "paired-original-short-retreat-capture-v149"
DOWNWARD = ((.05, .03), (.04, .02), (.04, .04))
SHORT = (.035, -.007)
MATCH_POS_M, MATCH_ANGLE_RAD = .004, .045


def route(episode, branch):
    log = episode / "harvest.json"
    events = read(log)["events"]
    rank, = [(i, e) for i, e in enumerate(events) if e["event"] == "chain_preclose_verified"]
    retreat, = [(i, e) for i, e in enumerate(events) if e["event"] == "retreat_selected"]
    a, b = rank[1], retreat[1]
    actual = b["horizontal_m"], b["drop_m"]
    if (a["labels"] != [1, 1, 1, 1] or a["model"] != b["model"] or rank[0] >= retreat[0] or
            a["details"]["selected_retreat_m"] != list(actual) or actual not in branch or
            b["source"] != "verified_preclose_chain"):
        raise ValueError("The same measured closure and loaded route must pass all original chain checks")
    return dict(preclose_index=rank[0], retreat_index=retreat[0], model=b["model"], branch=list(actual),
                rejected_earlier=a["details"]["retreat_attempts"], path=str(log))


def freeze(prior, out):
    protocol = capture.verify(prior)
    old = prior / "verified_custody.json"
    proof = read(old)
    jobs = [r["job"] for r in proof["cases"]]
    if proof["schema"] != capture.SCHEMA or protocol["jobs"] != jobs or any(not r["data"] for r in proof["cases"]):
        raise ValueError("Every previous main-branch demonstration must be independently verified before the paired check")
    require_hashes(proof["inputs"])
    for j in jobs:
        route(prior / j["id"], DOWNWARD)
    assets = protocol["inputs"] | fingerprints([
        prior / "protocol.json", prior / "seal.json", old, Path(__file__),
        Path(__file__).with_name("chain_oracle.py"), Path(__file__).with_name("chain_runtime.py")])
    require_hashes(assets)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", protocol | dict(schema=SCHEMA, inputs=assets, main=str(prior), short=list(SHORT),
         scope="Only restrict the fresh pre-close planner query to one existing branch. The standard approach check, "
               "time limits, collision, loaded retreat/transfer/stow proof, contact, same fruit and actual release remain. "
               "Each main branch remains a separate recorded attempt; no substitution after observing a veto."))
    save(out / "seal.json", dict(inputs=fingerprints([out / "protocol.json"])))
    print(json.dumps(dict(frozen_jobs=len(jobs), original_downward_branches=DOWNWARD, tested_branch=SHORT)), flush=True)


def verify(root):
    require_hashes(read(root / "seal.json")["inputs"])
    p = read(root / "protocol.json")
    require_hashes(p["inputs"])
    if p["schema"] != SCHEMA or p["short"] != list(SHORT):
        raise ValueError("Only the sealed native short-retreat branch is eligible")
    return p


def worker(root, p, job):
    from . import chain_oracle

    check = chain_oracle.ChainChecks.check_current_grasp
    if SHORT not in chain_oracle.RETREATS:
        raise ValueError("Cannot add a retreat outside the original authorized menu")

    def checked(self, measured):
        # All other approaches and all checks keep the original menu and implementation.
        with patch.object(chain_oracle, "RETREATS", (SHORT,)):
            return check(self, measured)

    with patch.object(chain_oracle.ChainChecks, "check_current_grasp", checked):
        capture.worker(root, p, job)


def audit(root, p):
    capture.audit(root, p)
    prior = Path(p["main"])
    before, after = prior / "verified_custody.json", root / "verified_custody.json"
    a, b = read(before), read(after)
    signed = a["inputs"] | b["inputs"] | fingerprints([before, after, Path(__file__)])
    rows = []
    for original, changed in zip(a["cases"], b["cases"], strict=True):
        j = original["job"]
        if changed["job"] != j:
            raise ValueError("The original parked assignment cannot be replaced")
        link = dict(job=j, main=original["status"], short=changed["status"], error=changed.get("error"),
                    main_data=original["data"], short_data=changed["data"], trace=None)
        old = route(prior / j["id"], DOWNWARD)
        if changed["data"]:
            small = route(root / j["id"], (SHORT,))
            xyz, angle = pose_gap(original["evidence"]["frames"][0]["tcp"], changed["evidence"]["frames"][0]["tcp"])
            base, yaw = pose_gap(original["evidence"]["frames"][0]["base"], changed["evidence"]["frames"][0]["base"])
            if abs(changed["evidence"]["physical_step_m"][0] - math.hypot(*SHORT)) > .006:
                raise ValueError("The physically measured short retreat does not match the selected branch length")
            link["trace"] = dict(main=old, short=small, before_move_tool_gap_m=xyz, before_move_tool_gap_rad=angle,
                                 base_gap_m=base, base_gap_rad=yaw,
                                 matched=xyz <= MATCH_POS_M and angle <= MATCH_ANGLE_RAD and
                                         base <= MATCH_POS_M and yaw <= MATCH_ANGLE_RAD,
                                 measured_distances_m=[original["evidence"]["physical_step_m"][0],
                                                       changed["evidence"]["physical_step_m"][0]])
        rows.append(link)
    require_hashes(signed)
    save(root / "verified_retreat_pairs.json", dict(schema=SCHEMA, inputs=signed, rows=rows,
         scope="Same assigned parked target with two separately executed expert custodial branches. "
               "Matched labels compare actual preceding pose; no assumption that cold starts are identical."))
    stats = {s: Counter("matched" if r["trace"] and r["trace"]["matched"] else r["short"]
                         for r in rows if r["job"]["split"] == s) for s in capture.PARKS}
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "worker", "record", "audit"))
    for name in ("root", "prior"):
        p.add_argument("--"+name, type=lambda v: Path(v).resolve(), required=name == "root")
    p.add_argument("--job")
    p.add_argument("--limit", type=int, default=sum(map(len, capture.PARKS.values())))
    args = p.parse_args()
    with sealed_hash_session():
        if args.mode == "freeze":
            freeze(args.prior, args.root)
        else:
            if os.environ.get("ROS_DOMAIN_ID") != "96" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
                raise RuntimeError("Run only the isolated software simulator")
            cfg = verify(args.root)
            if args.mode == "worker":
                job, = [j for j in cfg["jobs"] if j["id"] == args.job]
                worker(args.root, cfg, job)
            elif args.mode == "record":
                with patch.object(capture, "__spec__", __spec__):
                    capture.record(args.root, cfg, args.limit)
            else:
                audit(args.root, cfg)
