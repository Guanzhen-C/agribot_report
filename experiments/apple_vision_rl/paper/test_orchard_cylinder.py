import unittest

import numpy as np

from .orchard_contact_truth import TOOL, closure_summary, physical
from .orchard_cylindrical_center import radial, solve
from .orchard_cylindrical_center_live import select


class CylinderTests(unittest.TestCase):
    def test_visible_surfaces_recover_center_instead_of_point_mean(self):
        rad = .0018
        seed = [[-.010,-.0003,.070],[.006,-.0003,.070]]
        checks = []
        for angle in (-.9, .6, 1.8):
            x,t = np.meshgrid(np.linspace(-.019,.013,24),np.linspace(angle-.56,angle+.56,9))
            center = np.array([0.,-.0008,.071])
            cloud = center+np.stack((x,rad*np.sin(t),rad*np.cos(t)),axis=-1).reshape(-1,3)
            origin = center+np.array([-.016,.080*np.sin(angle),.080*np.cos(angle)])
            checks.append((cloud,origin))
        est = solve(checks,seed,rad)
        self.assertTrue(est["valid"])
        self.assertLess(abs(est["offset_m"]+.0008),.00005)
        _,d = radial(np.array([[0.,-.8,72.8]]),np.array([-.8,71.,0.,0.]))
        self.assertAlmostEqual(d[0],1.8)

    def test_no_revert_to_uncorrected_estimator_after_moving_with_cylinder(self):
        legacy = dict(valid=True,offset_m=0.)
        available = dict(valid=True,offset_m=-.0009)
        no_view = dict(valid=False)
        self.assertEqual(select(legacy,no_view,False),(legacy,False,"original"))
        self.assertEqual(select(legacy,available,False),(available,True,"calibrated_cylinder"))
        estimate,used,source = select(legacy,no_view,True)
        self.assertFalse(estimate["valid"])
        self.assertTrue(used)
        self.assertEqual(source,"lost_cylinder")

    def test_measured_stem_residual_precedes_ramp(self):
        identity = [0.,0.,0.,0.,0.,0.,1.]
        r = np.sqrt(.5)
        shape = dict(radius_m=.0018,length_m=.033,pose=identity,pads=[
            dict(pose=[0.,sign*.0056,.018,0.,0.,0.,1.],size=[.018,.0112,.018]) for sign in (1,-1)])
        obs = dict(links={TOOL:identity,"fruit":[0.,-.0007,.071,0.,r,0.,r],
                   "manipulator_finger1":[0.,.0089,.0543,0.,0.,0.,1.],
                   "manipulator_finger2":[0.,-.0089,.0543,0.,0.,0.,1.]})
        after = obs|dict(links=obs["links"]|{"fruit":[0.,-.0005,.071,0.,r,0.,r]})
        self.assertAlmostEqual(physical(obs,shape)["intercept_m"][1],-.0007)
        final = closure_summary([obs|dict(wall_ns=30),after|dict(wall_ns=70)],dict(wall_ns=50),shape)
        self.assertAlmostEqual(final["ideal_lateral_allowance_m"],.0005)
        self.assertAlmostEqual(final["post_socket_excursion_m"][1],.0002)
        with self.assertRaises(ValueError):
            closure_summary([after|dict(wall_ns=70)],dict(wall_ns=50),shape)
