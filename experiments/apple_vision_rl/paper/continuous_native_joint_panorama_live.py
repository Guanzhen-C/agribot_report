"""Run the original safety checks on exact VLA output decoded from its joint manifold."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .. import continuous_joint_policy_wire as transport, native_joint_policy_wire as native
from ..continuous_dataset import sha256
from ..continuous_joint_observation import TCP_AND_JOINTS
from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk, SCHEMA
from . import continuous_orchard_live as live, continuous_panorama_live as panorama
from . import continuous_sim_finger_roundoff as normalize
from .approach_capture import fingerprints
from .check_continuous_action_lineage import audit
from .joint_stations import read, save


def action_key(chunk):
    return np.ascontiguousarray(chunk,dtype="<f8").tobytes()


def native_lineage(root):
    control = audit(root)
    urdf = root/"scene/vehicle.urdf"
    plant = NativeChunk(urdf)
    requests = root/"native_joint_requests.jsonl"
    rows = [json.loads(line) for line in requests.read_text().splitlines()] if requests.is_file() else []
    if len(rows)!=control["requests"]:
        raise ValueError("The logged model TCP commands and predicted joint sequences do not reconcile")
    consumed, contracted = 0,0
    for path in sorted(root.glob("chunk_????_candidates.json")):
        group = read(path)
        with np.load(path.with_name(path.name.replace("_candidates.json",".npz")),allow_pickle=False) as packet:
            measured = np.r_[packet["measured"],packet["joints"][:6]]
        for policy,issued in zip(rows[consumed:consumed+group["count"]],group["actions_before_dispatch"],strict=True):
            proposed = policy["tcp_actions"]
            if not np.array_equal(proposed,issued):
                raise ValueError("The compiler received a different action from the one paired with the model joints")
            native.check_certificate(plant,measured,proposed,policy["predicted_joints"])
            contracted += policy["steps_contracted"]
        consumed += group["count"]
    if consumed!=len(rows):
        raise ValueError("There are model forecasts which cannot be tied to a camera batch")
    pins = fingerprints([urdf,*([requests] if requests.is_file() else []),Path(__file__)])
    return control|dict(certified_native_requests=consumed,steps_contracted_by_action_decoder=contracted,
                        inputs=control["inputs"]|pins)


def run(a):
    config = read(a.fit)["results"][TCP_AND_JOINTS]
    if config.get("native_latent")!=SCHEMA:
        raise ValueError("Refuse to interpret an older Cartesian checkpoint as joint motion")
    certificates = {}
    images_owner, measured_packet = None,None
    out = a.output/"native_joint_requests.jsonl"
    original_save = live.save

    @contextmanager
    def connect(checkpoint,log,digest,layout,mode):
        urdf = a.output/"scene/vehicle.urdf"
        if mode!=TCP_AND_JOINTS or sha256(urdf)!=config["mounted_urdf_sha256"]:
            raise ValueError("The generated local scene has a different actuator geometry")
        with native.connect(checkpoint,log,digest,layout,urdf) as actor:
            def predict(views,packet,text):
                nonlocal images_owner,measured_packet
                if views is not images_owner or not np.array_equal(packet,measured_packet):
                    certificates.clear()
                    images_owner,measured_packet = views,packet.copy()
                actions,q,scaled = actor(views,packet,text)
                key = action_key(actions)
                if key in certificates and not np.array_equal(certificates[key],q):
                    raise RuntimeError("Different joint branches must not share ambiguous wire actions")
                certificates[key] = q
                with out.open("a") as stream:
                    stream.write(json.dumps(dict(tcp_actions=actions.tolist(),predicted_joints=q.tolist(),
                                                 steps_contracted=scaled),allow_nan=False)+"\n")
                return actions
            yield predict

    def compile_only_model(anchor,actions,seen,now,measured,lower,upper,rate,_solve,collision_free,fk):
        q = certificates.get(action_key(actions))
        if q is None or measured_packet is None or not np.array_equal(anchor,measured_packet[:8]):
            raise ValueError("No exact certificate for this synchronized RGB state and native action")
        return compile_timed_prefix(anchor,actions,seen,now,measured,lower,upper,rate,
                                    native.cert_solver(anchor,actions,q),collision_free,fk)

    def protocol(path,doc):
        if path.name=="protocol.json":
            doc |= dict(native_latent=SCHEMA,geometry_verifier="independent FK of actual policy joints",
                limits_and_moveit_unchanged=True,inputs=doc["inputs"]|fingerprints([Path(__file__),Path(native.__file__)]))
        return original_save(path,doc)

    with (patch.object(transport,"connect",connect),patch.object(normalize,"compile_timed_prefix",compile_only_model),
          patch.object(live,"save",protocol)):
        panorama.run(a)
    save(a.output/"native_joint_lineage.json",native_lineage(a.output))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
