import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .probe_held_wrist_camera_acquisition import enroll, summarized, verified_snapshot


class HeldWristCameraAcquisitionTests(unittest.TestCase):
    def test_a_clear_endpoint_with_a_closed_prefix_is_not_open_acquisition(self):
        def state(gap,clear,angle):
            return dict(gap_mm=gap,opaque_canopy_clear=clear,in_view=clear,angle_deg=angle)
        rows = [dict(batch=1,start=state(22,0,50),proposed_prefix=[state(2,0,35),state(22,8,25)]),
                dict(batch=1,start=state(22,0,50),proposed_prefix=[state(22,0,35),state(22,8,25)])]
        checked = summarized(rows,{1:"off_camera_open"})["off_camera_open"]
        self.assertEqual(checked["endpoint_stem_clear"],2)
        self.assertEqual(checked["endpoint_stem_clear_and_stayed_open"],1)
        self.assertEqual(checked["median_front_axis_gain_deg"],25.)

    def test_frame_identity_is_required(self):
        with self.assertRaisesRegex(ValueError,"match"):
            enroll(dict(site="x",records=[dict(frame="chunk_0001.npz")]),
                   dict(site="x",frames=[dict(frame="chunk_0002.npz")]))

    def test_old_source_is_reverified_without_using_its_current_contents(self):
        with TemporaryDirectory() as d:
            original,snapshot = (Path(d)/p for p in ("trainer.py","frozen.py"))
            original.touch()
            snapshot.write_bytes(b"old source\n")
            before = {str(original):hashlib.sha256(b"old source\n").hexdigest()}
            stamp,replaced = verified_snapshot(before,original,snapshot)
            self.assertTrue(replaced)
            self.assertEqual(stamp,{str(snapshot):before[str(original)]})
            snapshot.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError,"exact signed"):
                verified_snapshot(before,original,snapshot)
