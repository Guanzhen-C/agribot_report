"""Only a genuine stationary reopening segment may carry the auxiliary label."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .build_native_empty_reopen_windows import PERTURBED, captured_pin, contains_reopen
from .continuous_chunk import HORIZON


class ReopenWindowTests(unittest.TestCase):
    def test_open_before_movement(self):
        state = np.zeros(14)
        state[7] = .004
        actions = np.zeros((HORIZON,8))
        actions[:,6:] = np.linspace(.002,.0089,HORIZON)[:,None]
        actions[:4,6:] = np.linspace(.002,.006,4)[:,None]
        self.assertTrue(contains_reopen(state,actions))
        actions[2,0] = .045
        self.assertFalse(contains_reopen(state,actions))

    def test_already_open_is_not_a_recovery(self):
        state = np.zeros(14)
        state[7] = .0178
        actions = np.zeros((HORIZON,8))
        actions[:,6:] = .0089
        self.assertFalse(contains_reopen(state,actions))

    def test_driven_low_jaw_is_matched_by_packet_stamp_and_source(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            raw = root/"episodes"/"a"/"chunk_0010.npz"
            feedback = root/"driven_training_feedback.json"
            protocol = root/"capture_protocol.json"
            item = dict(packet=str(raw),stamp_ns=10,low_before_any_observed_contact=True)
            feedback.write_text(json.dumps(dict(result=dict(site="a",tree=1),records=[item])))
            row = dict(site="a",tree=1,from_archive=str(raw),capture_root=str(root),archived_ns=10)
            files = {str(p) for p in (feedback,protocol,raw)}
            self.assertTrue(captured_pin(row,[root],files))
            self.assertFalse(captured_pin(row|dict(archived_ns=11),[root],files))
            self.assertFalse(captured_pin(row,[root],files-{str(feedback)}))

    def test_intervention_does_not_turn_an_archived_open_frame_into_a_native_failure(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            raw = root/"episodes"/"a"/"chunk_0010.npz"
            feedback = root/"driven_training_feedback.json"
            files = {str(raw),str(feedback),str(root/"capture_protocol.json")}
            stamp = 1_000_000_000
            item = dict(packet=str(raw),stamp_ns=stamp,aperture_m=.0177,low_before_any_observed_contact=False)
            result = dict(site="a",tree=1,first_external_contact_ns=None)
            feedback.write_text(json.dumps(dict(result=result,records=[item])))
            row = dict(site="a",tree=1,from_archive=str(raw),capture_root=str(root),archived_ns=stamp)
            self.assertFalse(captured_pin(row,[root],files))
            perturbed = row|dict(correction_role=PERTURBED)
            self.assertTrue(captured_pin(perturbed,[root],files))
            result["first_external_contact_ns"] = stamp-10
            feedback.write_text(json.dumps(dict(result=result,records=[item])))
            self.assertFalse(captured_pin(perturbed,[root],files))


if __name__ == "__main__":
    unittest.main()
