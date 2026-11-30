"""Run single-early-view transport on the original V22 mobile failure frames."""

import argparse
import json
from pathlib import Path

import torch

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import displacement
from .stem_axis_benchmark import load_models
from .stem_transport_data import FULL_M, input_only, rgbd
from .stem_transport_fit import estimate, get_terminal, with_maps


def run(source,fit,output):
    reference = read(source)
    require_hashes(reference["sources"])
    x = read(fit)
    require_hashes(x["plan"])
    select = x["selected"]
    cfg = x["heads"][select]
    nets = load_models(cfg,"cpu")
    late,cutoff = get_terminal(Path(x["late"]))
    paths = []
    lookup = {}
    for r in reference["runs"]:
        early,close = (input_only(rgbd(Path(r[k]["frame"])),d) for k,d in (("pregrasp",FULL_M),("at_stem",None)))
        key = r["mode"]
        paths.append(dict(key=key,frames=dict(early=early,terminal=close)))
        lookup[key] = r
    views = with_maps(paths,nets,late,cutoff)
    prediction = {}
    for key,data in views.items():
        truth = lookup[key]["at_stem"]["nominal_intercept_mm"]
        compare = {}
        for method in ("terminal","untransported","early_only","early_verified"):
            result = estimate(data,cfg["cutoff"],method)
            action = displacement(result)*1000.
            compare[method] = dict(proposed_mm=action,nominal_residual_mm=abs(truth-action),evidence=result)
        prediction[key] = dict(nominal_offset_mm=truth,methods=compare)
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(results=prediction,fitted_head=select,
                     sources=fingerprints([source,fit])|reference["sources"],
                     scope="Development replay only. No midpoint was recorded, and no command was executed."))
    print(json.dumps({k:{m:round(d["proposed_mm"],3) for m,d in v["methods"].items()}
                      for k,v in prediction.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source","fit","output"):
        p.add_argument("--"+field,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.source,a.fit,a.output)


if __name__=="__main__":
    main()
