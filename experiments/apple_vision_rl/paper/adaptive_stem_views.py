"""Select a corroborated pair from bounded approach-camera observations."""

from itertools import combinations
import math

from .stem_match_plan import pose_gap
from .stem_transport import MAX_CHANGE_M, persistent


MAX_ADVANCE_M = .054
EXTRA_STOPS_M = (.045,.053)
MIN_PAIR_M = .013  # Same lower bound as native transport; also check between anchors.


def choose_pair(anchors, terminal):
    candidates = []
    for left,right in combinations((a for a in anchors if a is not None),2):
        a,b = sorted((left,right),key=lambda x:x["stamp"])
        d,_ = pose_gap(a["tcp"],b["tcp"])
        if d<MIN_PAIR_M or a["stamp"]==b["stamp"]:
            continue
        sample = persistent([a,b],terminal)
        if sample["valid"]:
            score = (sample["fragment"]["inliers"],min(a["span_m"],b["span_m"]),-max(a["residual_m"],b["residual_m"]))
            candidates.append((score,sample,a,b))
    if not candidates:
        return dict(valid=False,reason="No independent pair corroborated by the terminal image")
    offsets = [r[1]["offset_m"] for r in candidates]
    if max(offsets)-min(offsets)>MAX_CHANGE_M:
        return dict(valid=False,reason="Plausible view pairs disagree in the same measured jaw frame",
                    competing_offsets_m=offsets)
    _,result,a,b = max(candidates,key=lambda p:p[0])
    if not math.isfinite(result["offset_m"]):
        raise ValueError("Nonfinite optical alignment proposal")
    return result|dict(support_stamps_ns=[a["stamp"],b["stamp"]],support_paths=[a["path"],b["path"]],
                       valid_pairs=len(candidates))
