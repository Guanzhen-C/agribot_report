import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .catalog import file_hash
from .contact_protocol import OPEN_M
from .orchard_mobile_sparse_capture import SCHEMA, audit_shots, positions, validate_events
from .orchard_sparse_capture_enrollment import PER_LAYOUT, nominations


class MobileSparseTests(unittest.TestCase):
    def test_enrollment_has_distinct_trees_and_no_outcome_selection(self):
        source = []
        for base, layout in ((53000,"central_leader"),(63000,"open_v")):
            for i in range(6):
                for j in (0,1):
                    source.append(dict(layout=layout,tree=base+i,park_id=f"{base+i}_{j}",nomination_order=j,
                        terrain_demand_rad=(i+1)*.01+j*.001,route_vetoes=[] if i != 2 else ["ingress"],passed=j == 1))
        rows = nominations(source, {53000,63000})
        self.assertEqual(len(rows), 2*PER_LAYOUT)
        self.assertEqual([r["tree"] for r in rows], [53001,63001,53003,63003,53004,63004])
        self.assertFalse(any(r["passed"] for r in rows))

    def test_capture_alternates_shift_order_and_returns_to_center(self):
        self.assertEqual([q[0] for q in positions(20)], [0,.002,0,-.002,0])
        self.assertEqual([q[0] for q in positions(21)], [0,-.002,0,.002,0])
        self.assertEqual(sum(q[1] for q in positions(21)), 11)

    def test_observation_cannot_be_counted_as_picking(self):
        history = [dict(event="paper_target_preselected",site="a",model="one"),
                   dict(event="task_action_executed",action="PREGRASP"),
                   dict(event="mobile_sparse_capture_done",site="a",model="one")]
        self.assertEqual(validate_events(history,"a",True)["model"], "one")
        for extra in (dict(event="preclose_rank"),dict(event="task_action_executed",action="ADVANCE"),
                      dict(event="stem_detached_from_tree")):
            with self.assertRaises(ValueError):
                validate_events([*history,extra],"a",True)
        for site, done in (("b",True),("a",False)):
            with self.assertRaises(ValueError):
                validate_events(history,site,done)

    def test_raw_signed_frames_and_restored_pose_are_required(self):
        origin = [.4,.1,.62,0.,0.,0.,1.]
        base = [1.,3.,0.,0.,0.,0.,1.]
        site = dict(tree=100,site="only")
        socket = [1.3,3.7,.65]
        t = 1_000_000_000
        journal = dict(**site, schema=SCHEMA,origin=origin, body=base,groups=[],socket_world=socket,began_ns=t,
                       completed=True,final=origin)
        with tempfile.TemporaryDirectory() as folder:
            for i,(offset,n) in enumerate(positions(site["tree"])):
                shifted = origin.copy()
                shifted[1] += offset
                moving = dict(began_ns=t+50_000_000,ended_ns=t+150_000_000,points=2) if i else None
                if moving:
                    t = moving["ended_ns"]
                frames = []
                for j in range(n):
                    t += 150_000_000
                    f = Path(folder)/f"{i}_{j}.npz"
                    np.savez_compressed(f, wrist_rgb=np.zeros((480,640,3),np.uint8),
                        wrist_depth_m=np.full((480,640),.13,np.float32),overview_rgb=np.zeros((480,640,3),np.uint8),
                        wrist_rgb_ns=t,depth_ns=t,overview_ns=t,joint_ns=t,joints=[0.]*6+[OPEN_M]*2,
                        tcp_in_base=shifted,base_in_world=base)
                    frames.append(dict(path=str(f),sha256=file_hash(f),phase="pregrasp",socket_world=socket,matched_ns=[t,t]))
                journal["groups"].append(dict(index=i,offset_m=offset,commanded=shifted,frames=frames,move=moving,after_tcp=shifted))
            journal["ended_ns"] = t+100_000_000
            proof = {}
            out = audit_shots(journal,site,proof)
            self.assertEqual(len(proof),11)
            self.assertEqual([g["geometric_label"] for g in out], ["ADVANCE","LEFT","ADVANCE","RIGHT","ADVANCE"])
            invalid = copy.deepcopy(journal)
            invalid["groups"][1]["frames"][1] = invalid["groups"][1]["frames"][0]
            with self.assertRaises(ValueError):
                audit_shots(invalid,site,{})
            invalid = copy.deepcopy(journal)
            invalid["final"][1] += .005
            with self.assertRaises(ValueError):
                audit_shots(invalid,site,{})


if __name__ == "__main__":
    unittest.main()
