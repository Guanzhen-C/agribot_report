"""Offline mechanism check: do signed native VLA weights respond to a changed panorama?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .native_fk_loss import TrajectoryFK
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .train_native_visual_motion_pairs import differential, enrolled
from .wrist_conditioned_native_actor import SCHEMA, WristConditionedNativeVLA


@torch.inference_mode()
def event(actor, arm, images, state, actions, chosen):
    records = []
    for tree,i,seed in chosen:
        _, stats = differential(actor,arm,images[i],state[i],actions[i],seed)
        records.append(dict(tree=tree,index=i,seed=seed,**{k:float(v) for k,v in stats.items()}))
    return records


def run(a):
    images,state,actions,groups,pins = enrolled(a)
    manifest_path = a.data/"manifest.json"
    lay = read(manifest_path)["layout"]
    arm = TrajectoryFK(a.urdf)
    chosen = [(tree,i,69900+k) for tree,group in sorted(groups.items())
              for k,i in enumerate((group[0],group[-1]))]
    actor = WristConditionedNativeVLA("cpu",JointLayout.from_document(lay),a.urdf)
    results = {}
    for label,file in (("before",a.before),("after",a.after)):
        config = file.parent/"protocol.json"
        net = read(file)["results"][TCP_AND_JOINTS]
        frozen = read(config)["inputs"]
        if (net["wrist_readiness_context"]!=SCHEMA or frozen.get(str(manifest_path))!=pins[str(manifest_path)] or
                net["mounted_urdf_sha256"]!=pins[str(a.urdf)] or
                any(pins[k]!=frozen[k] for k in pins.keys()&frozen.keys())):
            raise ValueError("Only the same original pipeline and camera/actuator geometry may be compared")
        digests = {net["weights"]:net["weights_sha256"]}
        require_hashes(digests)
        pins |= fingerprints([file,config])|digests
        actor.restore(Path(net["weights"]))
        actor.policy.eval()
        results[label] = event(actor,arm,images,state,actions,chosen)
        print(json.dumps({label:results[label]}),flush=True)
    metric = ("relative","causal","response")
    summary = {k:float(np.median([new[k]-old[k] for old,new in zip(results["before"],results["after"],strict=True)]))
               for k in metric}
    pins |= fingerprints([Path(__file__)])
    require_hashes(pins)
    save(a.output,dict(results=results,paired_delta=summary,inputs=pins,
         scope="In-sample evidence of the motion-pair mechanism only; not local controller validation or deployment."))
    print(json.dumps(dict(paired_delta=summary)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","urdf","pairs","before","after","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
