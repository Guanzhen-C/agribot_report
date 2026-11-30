import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .orchard_fixed_world_mobile import fixed_body
from .orchard_fixture_feasibility import FIXTURE_ID
from .orchard_station_hold import qualifying_window, within
from .orchard_station_qualification import settled
from .orchard_station_reissue import replacement
from .orchard_stop_close_factors import crossed, outcome


def body(x, y=0., yaw=0.):
    return [x, y, 0., *Rotation.from_euler("z", yaw).as_quat().tolist()]


def log(n=21, noisy=0):
    return [dict(sim_time_sec=i*.102, measured_twist=[.025 if i<noisy else .001,0.],
                 pose=body(i*.00012), permitted=False, drive_command=[0.,0.]) for i in range(n)]


class StationQualificationTests(unittest.TestCase):
    def test_allow_wait_only_inside_original_drift_and_footprint_envelope(self):
        row = log()[0]
        self.assertTrue(within(row, [0.,0.,0.], body(0.), lambda p:True))
        self.assertFalse(within(row, [0.,0.,0.], body(0.), lambda p:False))
        row["pose"] = body(.016)
        self.assertFalse(within(row, [0.,0.,0.], body(0.), lambda p:True))
        row["pose"] = body(0., yaw=.101)
        self.assertFalse(within(row, [0.,0.,0.], body(0.), lambda p:True))
        row["pose"], row["permitted"] = body(0.),True
        self.assertFalse(within(row, [0.,0.,0.], body(0.), lambda p:True))

    def test_late_stop_is_admitted_only_after_new_full_rest_window(self):
        rows = log(noisy=7)
        self.assertEqual(qualifying_window(rows[:15]),(None,None))
        window, evidence = qualifying_window(rows)
        self.assertGreaterEqual(window["last_s"]-window["first_s"],1.)
        self.assertTrue(evidence["passed"])
        self.assertTrue(settled(rows,window)["passed"])
        self.assertEqual(qualifying_window(rows[:8]+rows[13:]),(None,None))

    def test_station_needs_fresh_pose_even_if_control_has_been_disabled(self):
        rows = log()
        with_frame_skip = [r for i,r in enumerate(rows) if i!=14]
        self.assertEqual(qualifying_window(with_frame_skip),(None,None))
        rows[-1]["drive_command"][0] = .02
        self.assertEqual(qualifying_window(rows),(None,None))

    def test_branch_is_loaded_at_the_exact_world_pose_and_not_stashed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"world.sdf"
            path.write_text("<sdf><world/></sdf>")
            shape = dict(pose=body(2.,3.,.41),length_m=.028,radius_m=.0033)
            fixed_body(path,shape)
            model = ET.parse(path).find(f"world/model[@name='{FIXTURE_ID}']")
            vals = list(map(float,model.findtext("pose").split()))
            self.assertEqual(vals[:3],[2.,3.,0.])
            self.assertTrue(math.isclose(vals[-1],.41))
            self.assertEqual(model.findtext("static"),"true")
            self.assertEqual(float(model.findtext("link/collision/geometry/cylinder/radius")),.0033)

    def test_reissue_replaces_only_the_new_generated_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"repeat_1/scene/rdk/mission.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}")
            update = replacement(root,"repeat_1")
            update(path,dict(hpm6750_enabled=False))
            self.assertIn('"hpm6750_enabled": false',path.read_text())
            shared = root/"shared.json"
            shared.write_text("{}")
            path.unlink()
            path.symlink_to(shared)
            with self.assertRaises(ValueError):
                update(path,dict(hpm6750_enabled=False))
            self.assertEqual(shared.read_text(),"{}")

    def test_replay_keeps_wrist_summary_with_its_images_and_not_overview(self):
        pair = [dict(views=np.full((3,3,2,2),i,dtype=np.uint8),state=np.full(30,i,dtype=np.float32)) for i in (0,1)]
        views, state = crossed(pair,(1,0,0,1))
        self.assertTrue((views[:2]==1).all() and (views[2]==0).all())
        self.assertTrue((state[26:28]==1).all() and (state[2:20]==0).all() and (state[28:30]==0).all())
        self.assertTrue((state[:2]==1).all() and (state[20:26]==1).all())

    def test_replayed_closing_margin_uses_full_action_vocabulary(self):
        values = [-1.]*13
        values[6],values[7] = .12,.14
        score, runner = outcome(values)
        self.assertLess(score,0.)
        self.assertEqual(runner,"DETACH")


if __name__=="__main__":
    unittest.main()
