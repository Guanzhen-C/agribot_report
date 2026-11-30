"""Acquire missing stem evidence before a fresh VLA decision, in Gazebo only."""

import argparse
from pathlib import Path

import numpy as np

from . import stem_transport_centered, wrist_handoff
from .adaptive_stem_views import EXTRA_STOPS_M, MAX_ADVANCE_M, choose_pair
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis_benchmark import maps
from .stem_match_plan import pose_gap
from .stem_transport_data import FULL_M, progress


SCHEMA = "bounded-stem-acquisition-before-vla-v1"


def freeze(handoff, previous, output):
    hand = read(handoff)
    require_hashes(hand["inputs"])
    h = read(previous/"harvest.json")["events"]
    rejected = [e for e in h if e["event"]=="task_policy_step" and e["guard_state"]=="at_stem"]
    anchors, = [e for e in h if e["event"]=="paper_stem_temporal_anchors"]
    if (len(rejected)!=1 or rejected[0]["action"]!="RIGHT" or len(anchors["anchors"])!=2 or
            anchors["anchors"][0] is not None or anchors["anchors"][1] is None or
            read(previous/"mission.json")["status"]!="failed"):
        raise ValueError("Use the recorded missing-axis failure; do not overwrite a successful condition")
    paths = [Path(anchors[k]) for k in ("original_frame","middle_frame")]
    save(output,dict(schema=SCHEMA,handoff=str(handoff),settings=dict(stops_m=list(EXTRA_STOPS_M),pre_vote=True),
                     inputs=fingerprints([handoff,previous/"harvest.json",previous/"mission.json",*paths,
                        Path(__file__),Path(__file__).with_name("adaptive_stem_views.py"),
                        Path(__file__).with_name("run_stem_view_recovery.sh")]),
                     scope="Post-diagnosis study, same route and challenge. No change to VLA output or native contact gate."))


def execute(protocol, output):
    cfg = read(protocol)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA or cfg["settings"]!=dict(stops_m=list(EXTRA_STOPS_M),pre_vote=True):
        raise ValueError("Wrong research observation policy")
    original = stem_transport_centered.CenteredRollout

    class RecoverStem(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.optics_before_vote = self._in_reobserve = False

        def sniff(self):
            first = self.frame(self.approach_frame)
            point0 = self.current()
            super().sniff()
            if sum(a is not None for a in self.anchors)>=2:
                return
            # Extra views follow only the original collision-checked ADVANCE segment, with the jaws open.
            axis = np.asarray(self.direction)
            for i,stop in enumerate(EXTRA_STOPS_M):
                if not .027<stop<=MAX_ADVANCE_M:
                    raise ValueError("Unexpected additional pregrasp observation offset")
                self.move(point0[:3]+stop*axis,point0[3:])
                finish = self.current()
                along = float(np.dot(finish[:3]-point0[:3],axis))
                distance,rotation = pose_gap(finish,[*(point0[:3]+stop*axis),*point0[3:]])
                if distance>.0015 or rotation>.012 or not self.arm.parking_engaged:
                    raise RuntimeError("Additional camera motion did not reach the checked observation pose")
                step,_,wrist,overview = self.approach_frame
                self.observe(step,f"_stem_additional_{i+1}",after=(wrist,overview))
                next_ = self.frame(self.approach_frame)
                remain = FULL_M-progress(first,next_)
                if not .018<=remain<.065:
                    raise RuntimeError("Measured additional view left the trained stand-off interval")
                result = self.anchor(next_,remain)
                self.anchors.append(result)
                self.arm.event("paper_stem_adaptive_view",index=i,advance_m=along,remaining_m=remain,
                               observation=next_["path"],anchor=result,measured_stamp_ns=next_["stamp"])
                if sum(a is not None for a in self.anchors)>=2:
                    return

        def infer(self, evidence):
            late,cutoff = self.axis_head["late"]
            prob, = maps(late,"depth_mask",[evidence],"cpu")
            return choose_pair(self.anchors,evidence|dict(prob=prob,cutoff=cutoff))

        def observe(self,step,suffix="",after=None):
            values = super().observe(step,suffix,after)
            if (self.phase!="at_stem" or not self.axis_interference or self.optics_before_vote or self._in_reobserve):
                return values
            self._in_reobserve = True
            try:
                self.arm.event("paper_stem_pre_vla_observation",step=step,stamp_ns=values[2],
                               mode="observe and center before asking the frozen model for its next action")
                super().realign()
                self.optics_before_vote = True
                a,b = self.axis_frame[2:]
                return super().observe(step,"_after_checked_alignment",after=(a,b))
            finally:
                self._in_reobserve = False

        def realign(self):
            if not self.optics_before_vote:
                raise RuntimeError("Cannot enter closure before recorded optical centering")
            ev = self.evidence()
            estimate = self.infer(ev) if ev is not None else dict(valid=False)
            accepted = (ev is not None and pose_gap(self.current(),ev["tcp"])[0]<.0008 and estimate["valid"] and
                        abs(estimate["offset_m"])<=stem_transport_centered.TOLERANCE_M)
            self.arm.event("paper_stem_post_vla_recheck",passed=bool(accepted),estimate=estimate,
                           threshold_m=stem_transport_centered.TOLERANCE_M)
            if not accepted:
                raise RuntimeError("The latest observation does not support closing")

    try:
        stem_transport_centered.CenteredRollout = RecoverStem
        wrist_handoff.execute(Path(cfg["handoff"]),output)
    finally:
        stem_transport_centered.CenteredRollout = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    for key in ("handoff","previous","protocol","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    a = p.parse_args()
    if a.action=="freeze" and a.handoff and a.previous:
        freeze(a.handoff,a.previous,a.output)
    elif a.action=="run" and a.protocol:
        execute(a.protocol,a.output)
    else:
        p.error("Supply the validated integration protocol and missing-axis attempt")


if __name__=="__main__":
    main()
