"""Keep the original jaw tolerance while matching an actual camera timestamp."""

from types import SimpleNamespace
import unittest

from .contact_protocol import OPEN_M
from .orchard_measured_repair import deltas, eligible_frame


class ExposureEvidenceTests(unittest.TestCase):
    open_jaws = [OPEN_M,OPEN_M]
    shifted = [OPEN_M-.00041,OPEN_M]
    start = 2_000_000_000

    def test_reject_unbracketed_frames_and_bad_current_feedback(self):
        good = [(self.start,self.open_jaws),(self.start+20_000_000,self.open_jaws)]
        self.assertIsNone(eligible_frame(good,self.start+21_000_000,self.open_jaws))
        self.assertIsNone(eligible_frame(good,self.start-1,self.open_jaws))
        self.assertIsNone(eligible_frame(good,self.start+12_000_000,self.shifted))
        self.assertEqual(eligible_frame(good,self.start+12_000_000,self.open_jaws),good[-1])

    def test_nearest_bad_sample_cannot_be_replaced_with_a_convenient_older_one(self):
        history = [(self.start,self.open_jaws),(self.start+25_000_000,self.shifted)]
        self.assertIsNone(eligible_frame(history,self.start+20_000_000,self.open_jaws))

    def test_frame_with_a_long_joint_gap_is_not_admitted(self):
        history = [(self.start,self.open_jaws),(self.start+200_000_000,self.open_jaws)]
        self.assertIsNone(eligible_frame(history,self.start+100_000_000,self.open_jaws))

    def test_delta_uses_joint_names_and_rejects_a_changed_arm(self):
        a = SimpleNamespace(joint_state=SimpleNamespace(name=["b","a"],position=[0.,1.]))
        b = SimpleNamespace(joint_state=SimpleNamespace(name=["a","b"],position=[0.,1.]))
        self.assertEqual(deltas(a,b),dict(a=-1.,b=1.))
        b.joint_state.name[0] = "new"
        with self.assertRaises(RuntimeError):
            deltas(a,b)
