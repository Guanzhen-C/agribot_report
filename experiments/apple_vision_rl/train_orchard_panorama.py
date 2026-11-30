"""Adapt the native 16x7 SmolVLA head to true side-coverage panorama observations."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_overview_panorama as optics, train_wide_orchard_bridge as stock
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


PANORAMA_MASS = .62


def panorama_inputs(data,ids):
    images,state,prompt,action = data.batch(ids)
    for n,i in enumerate(ids):
        scope = data.rows[i]["scope"]
        if scope!=optics.SCOPE:
            fov = optics.WIDE_FOV if scope.startswith("wide_") else optics.STOCK_FOV
            images[n,1] = optics.project({"center":images[n,1]},fov)
    return images,state,prompt,action


def run(a):
    base_pool, store = stock.training_pool,stock.save
    admission = a.data/"panorama_admission.json"
    manifest = read(a.data/"manifest.json")
    if manifest["overview_panorama"]!=optics.document():
        raise ValueError("The training bank belongs to a different panorama projection")
    if read(admission)["trees"] < 3:
        raise ValueError("Do not train on only one or two repeated fruit identities")
    pins = fingerprints([Path(__file__),Path(optics.__file__),admission])

    def separate(data,wide):
        ids,weights = base_pool(data,wide)
        if wide:
            native = np.asarray([data.rows[i]["scope"]==optics.SCOPE for i in ids])
            if np.count_nonzero(native)<240 or not np.any(~native):
                raise ValueError("Require real panoramic poses and a retained central-view rehearsal set")
            weights[native] *= PANORAMA_MASS/weights[native].sum()
            weights[~native] *= (1.-PANORAMA_MASS)/weights[~native].sum()
        return ids,weights

    def signed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(overview_panorama=optics.document(),
                joint_and_rgb_contract_unchanged=True,panorama_mass_within_wide=PANORAMA_MASS,
                inputs=doc["inputs"]|pins)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][TCP_AND_JOINTS] |= dict(overview_panorama=optics.document(),
                real_panorama_updates=a.steps,real_panorama_windows=read(admission)["windows"])
        return store(path,doc)

    with (patch.object(stock,"training_pool",separate),patch.object(stock,"measures",panorama_inputs),
          patch.object(stock,"save",signed)):
        stock.fit(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","fit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--lr",type=float,default=2.2e-5)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = p.parse_args()
    if args.steps<1 or args.lr<=0.:
        p.error("Expect a positive training schedule")
    run(args)
