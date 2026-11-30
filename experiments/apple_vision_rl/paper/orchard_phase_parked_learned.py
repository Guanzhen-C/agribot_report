"""Execute the unchanged learned view chooser on both known parked phase-error fixtures."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

from . import orchard_phase_parked as parked
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_phase_native import VARIANT
from .orchard_pregrasp_value import ViewValue


def freeze(source, fit, root):
    original = source/"protocol.json"
    p, q = map(read,(original,fit))
    if p["schema"] != parked.SCHEMA or len(p["jobs"]) < 2:
        raise ValueError("Use both of the previously registered phase-error fixtures")
    require_hashes(p["inputs"]|q["inputs"])
    files = fingerprints([original,fit,Path(__file__),Path(__file__).with_name("orchard_pregrasp_value.py")])
    jobs = [j | dict(role="learned") for j in p["jobs"] if j["role"] == "native"]
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",p | dict(learned_fit=str(fit),inputs=p["inputs"]|q["inputs"]|files,jobs=jobs,
        scope="Untouched learned view chooser on both known parked development fixtures. "
              "Not a new fit, independent tree test, or mobile departure."))


@contextmanager
def selected(root):
    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    value = ViewValue(Path(p["learned_fit"]),VARIANT)
    original,check = parked.wrap,parked.validate_retry
    parked.wrap = lambda base,role,overhead,_:original(base,role,overhead,value)
    parked.validate_retry = lambda doc,config,signed,_:check(doc,config,signed,value)
    try:
        yield
    finally:
        parked.wrap,parked.validate_retry = original,check


def batch(root):
    from .collect import simulation_slot

    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    with simulation_slot():
        for j in p["jobs"]:
            out = root/f"{j['tree']}_learned"
            receipt = out.with_suffix(".exit.json")
            if receipt.exists():
                continue
            args = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out),
                    "--tree",str(j["tree"])]
            print(json.dumps(dict(tree=j["tree"],stage="learned_start")),flush=True)
            with out.with_suffix(".log").open("x",buffering=1) as log:
                status = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            save(receipt,dict(code=status,argv=args))
            print(json.dumps(dict(tree=j["tree"],code=status)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for k in ("source","fit","root","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    a = p.parse_args()
    if a.action == "freeze" and a.source and a.fit:
        freeze(a.source,a.fit,a.root)
    elif a.action == "batch":
        batch(a.root)
    elif a.action == "run" and a.output and a.tree is not None:
        with selected(a.root):
            parked.run(a.root,a.tree,"learned",a.output)
    elif a.action == "audit":
        with selected(a.root):
            parked.audit(a.root)
    else:
        p.error("Specify the comparison or a registered learned role")
