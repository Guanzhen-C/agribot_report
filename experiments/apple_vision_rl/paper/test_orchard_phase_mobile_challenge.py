"""Test independent enrollment and raw original vote attribution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from task_vla_wire import Action
from .catalog import file_hash
from .orchard_phase_mobile_challenge import nominate
from .orchard_phase_mobile_challenge_evidence import initial_vote, verify_view


class TestMobilePhaseChallenge(unittest.TestCase):
    def test_non_camera_nomination_can_qualify_before_observing_any_new_motion(self):
        design = {"rows":[dict(tree=10006,site="fruit_a",selected={"camera":["a"],"arm":["b","c"]})]}
        p = {tag:dict(tree=10006,site="fruit_a",robust_joint=tag!="a") for tag in ("a","b","c")}
        report = {"records":[dict(tree=10006,site="fruit_a",methods=design["rows"][0]["selected"])],"parks":p}
        reserve = {tag:dict(layout="central_leader",tree=10006,site="fruit_a",modes=["arm"],
                            both_legs_clear_mm=amount,development_residual_example_mm=45.6937)
                   for tag,amount in (("a",60),("b",40),("c",60))}
        row, = nominate(report,design,reserve,set(),"central_leader")
        self.assertEqual(row["chosen"]["park"],"c")
        self.assertEqual(row["status"],"enrolled")
        row, = nominate(report,design,reserve,{10006},"central_leader")
        self.assertIsNone(row["chosen"])
        self.assertEqual(row["status"],"previous_mobile_exposure")

    def test_legacy_does_not_relabel_initial_vla_action(self):
        s = [0.]*len(Action)
        s[Action.CLOSE],s[Action.ADVANCE] = .85,.3
        events = [dict(event="pregrasp_reobservation",step=1,stamps=[10,11],scores=s,legal="ADVANCE"),
                  dict(event="task_policy_step",step=1,guard_state="pregrasp",action="ADVANCE",accepted=True,
                       wrist_stamp_ns=21,scores=s)]
        item = initial_vote(events,1,10)
        self.assertEqual(item["action"],"CLOSE")
        with self.assertRaises(ValueError):
            initial_vote(events,1,21)

    def test_extant_sensor_frame_has_to_match_the_actual_checked_view(self):
        canonical = [0.,0.,0.,0.,0.,0.,1.]
        shifted = [.016,0.,0.,0.,0.,0.,1.]
        motion = dict(axis=[1.,0.,0.],initial=canonical,target=shifted,measured=shifted,base=canonical,
                      request_m=.016,begin_ns=100,present_ns=200,step=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"measured.npz"
            np.savez(path,tcp_in_base=shifted,base_in_world=canonical,depth_stamp_ns=np.int64(210))
            events = [dict(event="native_optical_joint_sync",step=1,accepted=True,depth_stamp_ns=210,
                           frame=str(path),sha256=file_hash(path))]
            self.assertEqual(verify_view(motion,events,{})["actual_shift_mm"],16.)
            with self.assertRaises(ValueError):
                verify_view(motion|dict(measured=[.023,0.,0.,0.,0.,0.,1.]),events,{})


if __name__ == "__main__":
    unittest.main()
