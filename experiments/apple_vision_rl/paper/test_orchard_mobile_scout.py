import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import orchard_mobile_scout as trial
from .orchard_mobile_contact_reobserve import CURVED_LIMIT_MPS, PacedPrecision, same_contact_frame
from .orchard_mobile_scout_evidence import command_receipts
from .orchard_mobile_scout_precision import PrecisionIngress
from .orchard_mobile_reserved_parking import reserves
from .orchard_mobile_slope_brake import SlopeBrake
from .route_arc_control import ForwardArc


class MobileScoutTests(unittest.TestCase):
    def test_precision_ingress_only_extends_checked_positive_crawl(self):
        a=ForwardArc((0.,0.,0.),1.65,0.,1.30)
        b=PrecisionIngress((0.,0.,0.),1.65,0.,1.30)
        self.assertEqual(a.command((1.20,0.),0.,(.09,0.)),b.command((1.20,0.),0.,(.09,0.)))
        self.assertIsNone(a.command((1.632,0.),0.,(.039,0.)))
        self.assertGreater(b.command((1.632,0.),0.,(.039,0.))[0],0.)
        self.assertIsNone(b.command((1.645,0.),0.,(.039,0.)))
        with self.assertRaises(ValueError):
            b.command((1.641,.12),0.,(.039,0.))

    def test_terrain_selection_does_not_move_the_shared_station(self):
        class ClearMap:
            config={"resolution":.04}

            def covers_footprint(self,pose,hull):
                return True

        parked=(1.,2.,.08)
        road=trial.path_samples(ClearMap(),[(-.15,-.2),(.30,.2)],parked,1.3,-1)
        self.assertEqual(len(road),31)
        self.assertTrue(all(math.dist(r["path"][-1],parked)<1e-12 for r in road))
        flat={k:0. for k in trial.SUPPORT_KEYS}
        with patch.object(trial,"support",return_value=flat):
            selected=trial.best_ground_path(ClearMap(),[(-.15,-.2),(.30,.2)],parked,1.3,-1,None,None)
        self.assertEqual(selected["chosen"]["curvature_m_inv"],0.)

    def test_paced_curve_keeps_native_steering_radius(self):
        a=PrecisionIngress((0.,0.,0.),1.65,.60,1.30)
        b=PacedPrecision((0.,0.,0.),1.65,.60,1.30)
        pre=a.command((0.,0.),0.,(.04,0.))
        slow=b.command((0.,0.),0.,(.04,0.))
        self.assertAlmostEqual(slow[0],CURVED_LIMIT_MPS)
        self.assertAlmostEqual(slow[1]/slow[0],pre[1]/pre[0])

    def test_detach_reobservation_rejects_motion_and_stale_images(self):
        pose=[0.,0.,0.,0.,0.,0.,1.]
        ref=((100,100),pose,pose,[0.]*8)
        sample=((100_000_100,100_000_100),pose,pose,[0.]*8)
        self.assertTrue(same_contact_frame(ref,sample,ref[0]))
        self.assertFalse(same_contact_frame(ref,sample,sample[0]))
        self.assertFalse(same_contact_frame(ref,(sample[0],pose,pose,[0.]*7+[.001]),ref[0]))
        self.assertFalse(same_contact_frame(ref,((2_000_000_100,2_000_000_100),pose,pose,[0.]*8),ref[0]))

    def test_reserve_detects_path_with_only_nominal_heading_clearance(self):
        class Map:
            def covers_footprint(self,pose,hull):
                return abs(pose[2])<.045

        row=dict(path=[[0.,0.,0.],[1.65,0.,0.]])
        setup=dict(footprint=[[-.18,-.3],[.6,-.3],[.6,.3],[-.18,.3]],padding_m=.045)
        r=reserves(Map(),setup,row)
        self.assertTrue(r["extra_translation_clear"])
        self.assertFalse(r["heading_clear"])

    def test_slope_braking_does_not_raise_the_velocity_envelope(self):
        controller=SlopeBrake((0.,0.,0.),1.65,0.,1.30)
        self.assertIsNone(controller.command((1.617,0.),0.,(.106,0.)))
        self.assertIsNotNone(controller.command((1.60,0.),0.,(.106,0.)))
        self.assertIsNotNone(controller.command((1.637,0.),0.,(.135,0.)))

    def test_drive_receipt_requires_guarded_permission_and_motion(self):
        marks=[dict(event="following",phase="mobile_to_pickup",sim_time=1.),
               dict(event="registered_arc_brake",phase="mobile_to_pickup",sim_time=1.,source_stamp_sec=2.02)]
        cases=[dict(sim_time_sec=1.+.2*i,permitted=True,drive_source="short",drive_command=[.1,0.],
                    pose=[.02*i,0.]) for i in range(6)]
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"nav_truth.jsonl"
            p.write_text("".join(json.dumps(c)+"\n" for c in cases))
            r=command_receipts(p,marks)["mobile_to_pickup"]
            self.assertEqual(r["positive_records"],6)
            self.assertGreater(r["movement_m"],0.)
            p.write_text("".join(json.dumps(c|dict(drive_source="nav"))+"\n" for c in cases))
            with self.assertRaises(ValueError):
                command_receipts(p,marks)


if __name__=="__main__":
    unittest.main()
