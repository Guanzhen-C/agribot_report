"""Keep the measured mobile stage tied to its original route and synchronized evidence."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .catalog import file_hash
from .joint_routes import arc
from .orchard_oblique_mobile import certify_routes, matched_frame
from .orchard_oblique_mobile_challenge import CLOSER_M, measure_shift


def route_case():
    park = [.42,1.38,-.4]
    length = 1.65

    def leg(curve, towards):
        displacements = ([-length,-.7,0.] if towards else [0.,.7,length])
        return dict(curvature_m_inv=curve,arc_length_m=length,adjacent_curvatures_clear=True,
                    path=[arc(park,curve,ds) for ds in displacements])

    pair = dict(ingress=leg(-.59,True),egress=leg(.34,False),clears_both=True)
    return dict(park=park,routes=dict(conservative=pair))


class MobileObservationCase(unittest.TestCase):
    def test_registered_curved_legs_share_one_forward_park(self):
        case = route_case()
        available = certify_routes(case,case["park"],1.30,"conservative")
        self.assertEqual(available["ingress"]["path"][-1],available["egress"]["path"][0])
        self.assertEqual(available["egress"]["arc_length_m"],1.65)

    def test_a_clear_route_cannot_move_the_park_or_imply_a_tighter_turn(self):
        case = route_case()
        with self.assertRaises(ValueError):
            certify_routes(case,[.421,1.38,-.4],1.30,"conservative")
        broken = deepcopy(case)
        broken["routes"]["conservative"]["ingress"]["curvature_m_inv"] = -1.2
        with self.assertRaises(ValueError):
            certify_routes(broken,broken["park"],1.30,"conservative")
        different = deepcopy(case)
        different["routes"]["conservative"]["egress"]["path"][-1][1] += .002
        with self.assertRaises(ValueError):
            certify_routes(different,different["park"],1.30,"conservative")

    def test_retry_references_only_the_measured_synchronized_file(self):
        with TemporaryDirectory() as parent:
            raw = Path(parent)/"actual_camera.npz"
            pose = [0.,0.,0.,0.,0.,0.,1.]
            np.savez_compressed(raw, depth_stamp_ns=130_000_000,overview_stamp_ns=120_000_000,
                                wrist_rgb=np.ones((12,12,3),dtype=np.uint8),
                                wrist_depth_m=np.ones((12,12),dtype=np.float32),
                                tcp_in_base=pose,base_in_world=pose,joint_positions=[.0089,.0089])
            event = dict(event="native_optical_joint_sync",step=1,depth_stamp_ns=130_000_000,
                         accepted=True,frame=str(raw),sha256=file_hash(raw))
            fake = matched_frame(type("PhysicalSampler",(),{}))()
            fake.arm = SimpleNamespace(report={"events":[event]})
            row = fake.frame((1,"_requested_suffix",130_000_000,120_000_000))
            self.assertEqual(row["path"],str(raw))
            with self.assertRaises(ValueError):
                fake.frame((1,"_unmatched_overview",130_000_000,119_000_000))
            with self.assertRaises(RuntimeError):
                fake.frame((1,"_unmatched_wrist",131_000_000,120_000_000))
            event["sha256"] = "0"*64
            with self.assertRaises(ValueError):
                fake.frame((1,"_changed_capture",130_000_000,120_000_000))

    def test_measured_displacement_does_not_reduce_to_a_requested_pose(self):
        p = [0.,0.,0.,0.,0.,0.,1.]
        moved = [0.,0.,CLOSER_M,*p[3:]]
        event = dict(event="phase_challenge_position",axis=[0.,0.,1.],initial=p,target=moved,
                     measured=[0.,0.,CLOSER_M-.0003,*p[3:]],request_m=CLOSER_M,begin_ns=100,present_ns=200)
        self.assertAlmostEqual(measure_shift([event])["actual_axial_m"],CLOSER_M-.0003)
        for override in (dict(measured=p),dict(measured=[.002,0.,CLOSER_M,*p[3:]]),dict(present_ns=100)):
            with self.assertRaises(ValueError):
                measure_shift([event|override])


if __name__=="__main__":
    unittest.main()
