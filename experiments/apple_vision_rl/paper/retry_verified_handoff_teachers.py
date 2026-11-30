"""Record a checked retraction only for an observed teacher planning refusal."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import collect_visited_full_harvest as original
from . import collect_visited_retract_full_harvest as retract
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


ELIGIBLE_REFUSALS = (retract.REFUSAL, "RuntimeError: No certified native orientation-constrained tray path")


def register(a):
    plans, tasks, inputs = None, [], fingerprints([Path(__file__)])
    for root in a.prior:
        protocol, summary = root/"protocol.json", root/"summary.json"
        if not protocol.is_file() or not summary.is_file():
            continue
        source = read(protocol)
        if source["full_visited_schema"] != original.SCHEMA:
            raise ValueError("The retry must originate in a real visited-state collection")
        current = {k:source[k] for k in ("schema","source","bench","fixture")}
        if plans is not None and current != plans:
            raise ValueError("Do not combine different physical environments")
        plans = current
        newer = source["inputs"] | fingerprints([protocol,summary])
        if any(newer[k] != inputs[k] for k in newer.keys() & inputs.keys()):
            raise ValueError("Do not retry against changed original assets")
        inputs |= newer
        for case in source["tasks"]:
            path = root/"results"/f"{case['key']}.json"
            status = read(path)
            log = path.with_suffix(".log")
            stage = root/"trials"/case["key"]/"visited_stage.json"
            if status["proof"] or status["returncode"] != 1 or not stage.is_file():
                continue
            text = log.read_text()
            if not any(message in text for message in ELIGIBLE_REFUSALS):
                continue
            resumed = read(stage)
            if resumed["source"] != case["from_archive"]:
                raise ValueError("A checked teacher retraction cannot use a different observed posture")
            inputs |= resumed["inputs"] | fingerprints([stage,path,log])
            tasks.append(case | dict(correction_role=case["correction_role"]+":retract", retry_source=str(path)))
    if not tasks:
        raise ValueError("No direct teacher with a checked start and explicit planning refusal needs a retry")
    require_hashes(inputs)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json", plans | dict(inputs=inputs, tasks=tasks, full_visited_schema=original.SCHEMA,
         offline_retract_only=True, scope="Reproduce the actual visited pose; checked teacher retraction then original harvest."))
    print(json.dumps({"rescues":[r["key"] for r in tasks]}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--prior",type=lambda s:Path(s).resolve(),action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode == "register":
        register(a)
    elif a.mode == "campaign":
        with patch.object(original,"__spec__",__spec__):
            original.campaign(a)
    else:
        retract.worker(a)
