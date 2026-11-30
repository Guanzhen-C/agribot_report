"""Retry a native VLA reserve refusal once with fresh inputs and a wider flow bank."""

import argparse
from collections import deque
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from .. import bounded_native_sampling_wire as wire,grounded_native_joint_wire as usual
from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_feasible_ensemble as ensemble,full_orchard_native_vla as mobile
from . import limit_guarded_native_vla as limits,route_vla_stop as stop
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


WIDE_COUNT=48
WALL_BUDGET_S=24.
NO_ACTION="No unchanged model candidate passes native movement and collision checks"
RESERVE_REASONS={
    "Native candidate exhausts the arm joint reserve",
    "A native collision-limited prefix does not restore the joint reserve",
}


def watched_refusal(error,batch,chunk):
    axes=batch.get("reserve_axes",[])
    refusals=[r.get("rejected") for key in ("collision","kinematic") for r in batch.get(key,[])]
    if (str(error)!=NO_ACTION or batch.get("selected") is not None or batch.get("count")!=8
            or chunk.get("issued") is not False or chunk.get("error")!=NO_ACTION
            or chunk.get("stamp_ns")!=batch.get("joint_observation",{}).get("stamp_ns")
            or not axes or any(type(x) is not int or not 1<=x<=6 for x in axes)
            or not any(r in RESERVE_REASONS for r in refusals)
            or "The measured starting state is in collision" in refusals):
        return ()
    return tuple(sorted(set(axes)))


def inward(path,bounds,axes):
    initial,_,final,admitted=limits.reserves(path,bounds)
    return admitted and all(final[i-1]-initial[i-1]>=limits.RECOVER_RAD for i in axes)


class WiderStopActions(stop.RouteStopActions):
    def run_chunk(self,arm,previous,record):
        ledger=record.with_name(record.stem+"_candidates.json")
        try:
            return super().run_chunk(arm,previous,record)
        except RuntimeError as refusal:
            if not ledger.is_file() or not record.is_file():
                raise
            batch,chunk=read(ledger),read(record)
            axes=watched_refusal(refusal,batch,chunk)
            if not axes:
                raise

        old_stamp=chunk["stamp_ns"]
        archive=record.parent/"resampling"/record.stem
        archive.mkdir(parents=True,exist_ok=False)
        old=[record,ledger,record.with_suffix(".npz")]
        for source in old:
            source.rename(archive/source.name)
        raw=record.parent/"panorama_sources"/f"{old_stamp}.npz"
        inputs=fingerprints([*(archive/source.name for source in old),raw])
        pending=deque()
        source_actor=self.actor
        selector=ensemble.select
        clock_owner=None
        inference_start=None
        sampled=0

        def samples(images,state,instruction):
            nonlocal clock_owner,inference_start,sampled
            if clock_owner is None:
                clock_owner=images,state.copy(),instruction
                inference_start=time.monotonic()
            if images is not clock_owner[0] or not np.array_equal(state,clock_owner[1]) or instruction!=clock_owner[2]:
                raise ValueError("A wider bank may not combine different camera or joint snapshots")
            if not pending:
                remainder=WALL_BUDGET_S-(time.monotonic()-inference_start)
                if remainder<=0. or sampled>=WIDE_COUNT:
                    raise TimeoutError("Wider bounded VLA inference budget exhausted")
                pending.extend(source_actor.bank(images,state,instruction,wire.BATCH_MAX,wire.WIDE_SIGMA,
                                                 timeout=min(15.,remainder)))
            sampled+=1
            return pending.popleft()

        def select(chunks,compile):
            if len(chunks)!=WIDE_COUNT or pending or sampled!=WIDE_COUNT or time.monotonic()-inference_start>WALL_BUDGET_S:
                raise RuntimeError("Wide candidates exceed or do not fill the registered inference budget")

            def checked(action,native_collision):
                path=compile(action,native_collision=native_collision)
                if not inward(path,self.bounds,axes):
                    raise ValueError("Wider native prefix does not move all refused axes inward")
                return path

            best,proof=selector(chunks,checked)
            return best,proof|dict(widened_retry=True,refused_axes=list(axes),noise_sigma=wire.WIDE_SIGMA,
                                   baseline_frame_ns=old_stamp)

        try:
            with (patch.object(self,"actor",samples),patch.object(ensemble,"CANDIDATES",WIDE_COUNT),
                  patch.object(ensemble,"select",select)):
                return super().run_chunk(arm,max(previous,old_stamp),record)
        finally:
            has_candidate=ledger.is_file()
            data=read(record) if record.is_file() else {}
            fresh_stamp=data.get("stamp_ns")
            if fresh_stamp is not None and fresh_stamp<=old_stamp:
                raise ValueError("The widened action decision requires a strictly later measured frame")
            fresh_raw=record.parent/"panorama_sources"/f"{fresh_stamp}.npz"
            pins=[p for p in (record,ledger,record.with_suffix(".npz"),fresh_raw) if p.is_file()]
            save(archive/"receipt.json",dict(baseline_frame_ns=old_stamp,retry_frame_ns=fresh_stamp,
                axes=axes,model_samples=sampled,selected=read(ledger)["selected"] if has_candidate else None,
                issued=data.get("issued",False),finished=data.get("finished",False),inputs=inputs|fingerprints(pins)))


def run(a):
    model=read(a.fit)["results"][TCP_AND_JOINTS]
    if model.get("wrist_readiness_context")!=wire.CONTEXT_SCHEMA:
        raise ValueError("The widened trial requires the signed learned wrist context")
    capture,write=mobile.route.save,mobile.save
    files=[Path(__file__),Path(wire.__file__),Path(stop.__file__),
           Path(wire.__file__).with_name("wrist_conditioned_native_actor.py")]
    code=fingerprints(files)

    def protocol(path,doc):
        if path.name=="capture_protocol.json":
            doc |= dict(inputs=doc["inputs"]|code,wrist_readiness_context=wire.CONTEXT_SCHEMA,
                native_resampling=dict(baseline_count=8,wide_count=WIDE_COUNT,noise_sigma=wire.WIDE_SIGMA,
                    max_inference_wall_s=WALL_BUDGET_S,only_one_retry_per_refusal=True,fresh_snapshot=True,
                    only_full_guarded_inward_actions=True))
        return capture(path,doc)

    def signed(path,doc):
        if path.name=="verified_vla_stop.json":
            receipts=sorted(path.parent.glob("resampling/*/receipt.json"))
            for receipt in receipts:
                evidence=read(receipt)
                require_hashes(evidence["inputs"])
                doc["inputs"] |= evidence["inputs"]|fingerprints([receipt])
        return write(path,doc)

    with (patch.object(usual,"connect",wire.connect),patch.object(stop,"RouteStopActions",WiderStopActions),
          patch.object(mobile.route,"save",protocol),patch.object(mobile,"save",signed)):
        a.use="route"
        limits.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("plan","wood","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
