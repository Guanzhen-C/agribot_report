"""Score a measured deadline overrun as a timed-out transition, not a missing trial."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED, VERIFIED, frame_receipt
from .orchard_anchor_route_bank import T_SIM_NS, T_WALL_NS
from .orchard_anchor_route_value import learn


def account(original, output):
    raw = read(original)
    if raw["schema"]!=VERIFIED:
        raise ValueError("Require the original audited physical bank")
    signed = raw["inputs"]|fingerprints([original,Path(__file__)])
    require_hashes(signed)
    converted = []
    for case in raw["rows"]:
        for name, r in case["options"].items():
            if r["status"]!="motion_budget_exceeded":
                continue
            src = Path(r["source"])
            o = read(src)
            bound = o["begin_ns"]+T_SIM_NS
            if (str(src) not in signed or not o["returned"] or o["reached_legs"]!=4 or
                    o["frame_end_ns"]<=bound or o["elapsed_wall_s"]*1e9>T_WALL_NS):
                # We lack individual wall receipts; keep unknown wall-time cases unavailable.
                continue
            first = o["frames"]["first"]
            t = max(first["matched_ns"])
            if not o["begin_ns"]<t<bound or not 0<o["reserved_s"]<T_SIM_NS*1e-9:
                continue
            frame_receipt(first,r["goal"][0],case["base"],signed)
            r.update(status=OBSERVED,actual_outcome="observed_sim_deadline_overrun",frames=dict(first=first),
                     elapsed_s=T_SIM_NS*1e-9,useful=False)
            converted.append(dict(tree=case["tree"],profile=case["profile"],choice=name,
                                  actual_finish_s=o["elapsed_s"],charged_s=T_SIM_NS*1e-9,
                                  first_before_cutoff_s=(t-o["begin_ns"])*1e-9,source=str(src)))
    require_hashes(signed)
    save(output,raw|dict(inputs=signed,measured_timeout_transitions=converted,
         scope="Secondary deadline accounting. The recorded first state exists before both deadlines. "
               "A route whose terminal exposure is late gets zero benefit with time charged to the fixed cutoff. "
               "No late frame or late axis label enters training. Original acquisition and primary scores unchanged."))
    print(json.dumps(dict(vetoes_counted=len(converted),rows=converted)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit","analysis","optics","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    table = a.output/"timed_evidence.json"
    account(a.audit,table)
    learn(a.analysis,table,a.optics,a.output/"fit")
