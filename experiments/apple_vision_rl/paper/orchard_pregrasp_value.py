"""Load the frozen choice head and verify its portable inference against the saved report."""

import argparse
from pathlib import Path

import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .orchard_pregrasp_fit import LEARNERS, SEEDS, TEMPERATURES, decision, first_features
from .orchard_pregrasp_pairs import CHOICES


class ViewValue:
    def __init__(self,report,variant):
        doc=read(report)
        require_hashes(doc["inputs"])
        if variant not in LEARNERS or doc["original_margin"]!=.12:
            raise ValueError("The extra view chooser is distinct from the original native VLA threshold")
        info=doc["modeling"][variant]
        self.variant=variant
        self.temperature=info["temperature"]
        if self.temperature not in TEMPERATURES or info["file"] not in doc["inputs"]:
            raise ValueError("Use only the registered calibration and signed weights")
        self.models=[]
        with np.load(info["file"],allow_pickle=False) as f:
            self.center,self.scale=f["center"],f["scale"]
            if (self.center.ndim!=1 or self.center.shape!=self.scale.shape or
                    not np.isfinite(self.center).all() or not np.isfinite(self.scale).all() or np.any(self.scale<=0)):
                raise ValueError("Invalid normalization in the frozen view chooser")
            for i in range(len(SEEDS)):
                w,b,v,d=(f[f"{i}_{tag}"] for tag in ("0.weight","0.bias","2.weight","2.bias"))
                if (w.shape,b.shape,v.shape,d.shape)!=((12,len(self.center)),(12,),(2,12),(2,)):
                    raise ValueError("Invalid observation-only policy shape")
                if not all(np.isfinite(a).all() for a in (w,b,v,d)):
                    raise ValueError("Nonfinite observation scores are not safe to deploy")
                self.models.append((w,b,v,d))

    def predict(self,first_context):
        raw=first_features(first_context,self.variant)
        if raw.shape!=self.center.shape:
            raise ValueError("The expected native observation features changed")
        measured=np.clip((raw-self.center)/self.scale,-5.,5.)
        votes=[]
        for w,b,v,d in self.models:
            z=(v@np.tanh(w@measured+b)+d)/self.temperature
            votes.append(1./(1.+np.exp(-np.clip(z,-60.,60.))))
        return np.mean(votes,axis=0)

    def choose(self,first_context,costs):
        scores=self.predict(first_context)
        return decision(scores,[costs[a] for a in CHOICES]),dict(zip(CHOICES,scores.tolist(),strict=True))


def verify(scores_path,report_path):
    report=read(report_path)
    data=read(scores_path)
    require_hashes(data["inputs"]|report["inputs"])
    rows=[r for r in data["rows"] if r["fold"]=="test"]
    if len(rows)!=len(report["test"]):
        raise ValueError("The held-out rows have changed since the comparison")
    for m in LEARNERS:
        fitted=ViewValue(report_path,m)
        for r,v in zip(rows,report["test"],strict=True):
            name,probs=fitted.choose(r,{a:r["options"][a]["planned_s"] for a in CHOICES})
            if (r["tree"],r["context"])!=(v["tree"],v["context"]) or not np.allclose(
                    [probs[a] for a in CHOICES],v["probabilities"][m],rtol=0.,atol=2e-7) or name!=v["results"][m]["action"]:
                raise ValueError("The saved head did not reproduce a declared held-out policy decision")
    print(f"Reproduced {len(rows)*len(LEARNERS)} held-out model choices",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("scores","report"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    verify(a.scores,a.report)
