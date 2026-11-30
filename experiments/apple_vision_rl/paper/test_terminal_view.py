import io
import json
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP
from .terminal_view_capture import compose
from .terminal_view_departure import concatenate_at_start, end_horizon, hook, stop_length
from .terminal_view_forecast import WRIST, plausible_axis, visibility
from .terminal_view_plan import angle_sequence


class TerminalViewTests(unittest.TestCase):
    def test_candidate_axis_offsets_keep_distinct_first_baseline(self):
        actions=angle_sequence([-.3,-.2])
        self.assertEqual(actions[0],(-.3,-.2))
        self.assertIn((-.3,-.06),actions)
        self.assertEqual(len(actions),len(set(actions)))

    def test_camera_chain_uses_body_rotation_before_world_translation(self):
        base=[1.,3.,.1,*Rotation.from_euler("z",math.pi/2).as_quat()]
        at=compose(base,[.2,0.,.05,0.,0.,0.,1.])
        np.testing.assert_allclose(at[:3],[1.,3.2,.15])
        np.testing.assert_allclose(at[3:],base[3:])

    def test_absent_ray_not_mislabeled_as_free(self):
        ray=lambda d: CAMERA+WRIST.apply([d,0.,-.01*d/.12])
        target=np.asarray([ray(.12)])
        for depth,column in ((.08,1),(.12,0),(.15,2)):
            np.testing.assert_array_equal(visibility(target,np.asarray([ray(depth)]))[0],np.eye(5)[column])
        np.testing.assert_array_equal(visibility(target,np.empty((0,3)))[0],np.eye(5)[3])

    def test_geometry_only_guess_requires_valid_stem_axis(self):
        flat=[0.,0.,0.,0.,0.,0.,1.]
        tilted=[0.,0.,0.,*Rotation.from_euler("y",math.pi/2).as_quat()]
        xyz,n=plausible_axis([],tilted,flat)
        self.assertEqual(n,0)
        np.testing.assert_allclose(xyz[:,2],TCP[2])
        with self.assertRaises(ValueError):
            plausible_axis([],flat,flat)

    def test_endpoint_never_truncates_below_observed_stop_margin(self):
        self.assertEqual(end_horizon(.075,.063,.052),.075)
        self.assertIsNone(end_horizon(.075,.24,.052))
        self.assertIsNone(end_horizon(.125,.063,.052))
        self.assertGreater(stop_length(.085),stop_length(.065))

    def test_preview_checks_both_stop_trajectories_without_artificial_link(self):
        p=[0.,0.,0.]
        a,b,c=[1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]
        self.assertEqual(concatenate_at_start([p,a],[p,b],[p,c]),[p,a,p,p,b,p,p,c])
        trace=io.StringIO()
        arc,preview=hook(p,trace)
        primary=arc(tuple(p),1.6,0.,.3)
        cmd=primary.command([1.52,0.],0.,[.05,.02])
        points=preview([1.52,0.],0.,*cmd)
        log=json.loads(trace.getvalue())
        self.assertAlmostEqual(max(q[0] for q in points),1.6)
        self.assertEqual(len(points),33)
        self.assertEqual(log["length"],1.6-1.52)
        self.assertEqual(len(preview([0.,0.],0.,.04,0.)),7)


if __name__=="__main__":
    unittest.main()
