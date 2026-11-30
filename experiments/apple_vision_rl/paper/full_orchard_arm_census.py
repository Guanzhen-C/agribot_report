"""Use private, parallel MoveIt-only slots to screen original fruit not yet tried."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import full_orchard_arm_preflight as native
from .approach_capture import fingerprints, require_hashes
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER
from .joint_stations import read, save


DOMAINS = (90, 91, 92)


def slot_config(shard):
    domain = str(DOMAINS[shard])
    return dict(ROS_DOMAIN_ID=domain,ROS_LOCALHOST_ONLY="1",RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
                CYCLONEDDS_URI=f'<CycloneDDS><Domain id="{domain}"><Discovery><ParticipantIndex>auto</ParticipantIndex>'
                '<MaxAutoParticipantIndex>40</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>')


def pending(coverage, dataset, reports, shard):
    if (coverage["schema"],dataset["schema"]) != (COVERAGE,LEDGER):
        raise ValueError("Use the original coverage and a witnessed collection ledger")
    all_sites = {row["site"]:row for row in coverage["rows"]}
    if len(all_sites) != len(coverage["rows"]) or all_sites.keys() != dataset["sites"].keys() or any(
            r["tree"] != dataset["sites"][s]["tree"] for s,r in all_sites.items()):
        raise ValueError("Coverage and ledger must preserve the same complete original inventory")
    tried = set()
    for r in reports:
        if r["schema"] != native.SCHEMA:
            raise ValueError("Only actual native solver receipts count as previous checks")
        for row in r["results"]:
            s = row["site"]
            if s not in all_sites or row["tree"] != all_sites[s]["tree"]:
                raise ValueError("A preflight tried a different orchard identity")
            if row["parks"]:
                tried.add(s)
    remaining = [s for s,r in all_sites.items() if r["parks"] and s not in tried and not dataset["sites"][s]["full_route"]]
    remaining.sort(key=lambda s: (all_sites[s]["parks"][0]["arc_m"],s))
    return remaining[shard::len(DOMAINS)]


def census_planner(shard):
    @contextmanager
    def isolated(root,catalog):
        expected = slot_config(shard)
        if any(os.environ.get(k) != v for k,v in expected.items()) or os.environ.get("ROS_DISCOVERY_SERVER"):
            raise RuntimeError("Use the dedicated loopback-only native planner slot")
        require_hashes(catalog["fingerprints"])
        import rclpy
        from full_local import managed
        from .chain_oracle import ChainOracle

        source = Path(catalog["source"])
        names = [j.get("name") for j in ET.parse(source/"vehicle.urdf").findall("joint") if j.get("type")!="fixed"]
        lock_file = Path("/tmp")/f"orchard-census-{os.getuid()}-{DOMAINS[shard]}.lock"
        with lock_file.open("a") as lock, ExitStack() as stack:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            rclpy.init()
            stack.callback(rclpy.try_shutdown)
            guard = rclpy.create_node("orchard_census_domain_guard",enable_rosout=False,start_parameter_services=False)
            try:
                deadline = time.monotonic()+.45
                while time.monotonic() < deadline:
                    rclpy.spin_once(guard,timeout_sec=.05)
                    if any(n != guard.get_name() for n,_ in guard.get_node_names_and_namespaces()):
                        raise RuntimeError("The private preflight domain already has a node")
            finally:
                guard.destroy_node()
            stack.enter_context(managed("move_group",[os.environ["APPLE_RL_MOVE_GROUP"],"--ros-args",
               "--params-file",str(source/"rdk/arm_moveit.yaml"),"-p","use_sim_time:=false"],root))
            oracle = ChainOracle(.32,.75,names)
            stack.callback(oracle.destroy_node)
            yield oracle
    return isolated


def run(a):
    cover,ledger = map(read,(a.coverage,a.ledger))
    reports = list(map(read,a.prior))
    signed = cover["inputs"]|ledger["inputs"]|fingerprints([a.coverage,a.ledger,*a.prior,Path(__file__)])
    for evidence in reports:
        signed |= evidence["inputs"]
    require_hashes(signed)
    sites = pending(cover,ledger,reports,a.shard)
    print(json.dumps(dict(domain=DOMAINS[a.shard],previously_unchecked=len(sites))),flush=True)
    if not sites:
        return
    fixed = {r["site"] for r in read(a.reference/"verified_collection.json")["captures"]}
    if fixed & set(sites):
        raise ValueError("The newest reference is not represented in the supplied collection ledger")
    with patch.object(native,"planning_session",census_planner(a.shard)):
        native.run(a.coverage,a.catalogue,a.reference,a.output,sites,[],len(sites),a.parks,a.angles)
    report = a.output/"arm_preflight.json"
    result = read(report)
    if [r["site"] for r in result["results"]] != sites:
        raise RuntimeError("The worker did not screen every distinct assigned identity")
    require_hashes(signed|result["inputs"])
    save(a.output/"census_receipt.json",dict(inputs=signed|result["inputs"]|fingerprints([report]),
          domain=DOMAINS[a.shard],sites=sites,report=str(report),
          scope="Native planning only. No drive, camera, contact or actual harvest claim."))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda value:Path(value).resolve()
    for key in ("coverage","catalogue","reference","ledger","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--prior",type=path,action="append",required=True)
    p.add_argument("--shard",type=int,choices=range(len(DOMAINS)),required=True)
    p.add_argument("--parks",type=int,choices=range(1,5),default=3)
    p.add_argument("--angles",type=int,choices=range(1,25),default=12)
    run(p.parse_args())
