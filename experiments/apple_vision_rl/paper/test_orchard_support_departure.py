"""Fixed geometry and identical control endpoints under orchard pacing."""

from io import StringIO
import json
import unittest

from .cargo_curve import MAX_VX
from .orchard_prospective_trials import order, projected
from .orchard_support_departure import MIN_PREVIEW_MPS, paced, perturb, speed_at


class TerrainPaceTests(unittest.TestCase):
    profile = [dict(along_m=d,warp_bound_rad=w) for d,w in [(0.,0.),(.1,.1),(.2,0.),(.3,0.),(.6,0.)]]

    def test_brake_ahead_of_terrain_peak(self):
        speed, warp = speed_at(self.profile,0.)
        self.assertAlmostEqual(speed,MIN_PREVIEW_MPS)
        self.assertAlmostEqual(warp,.1)
        self.assertEqual(speed_at(self.profile,.3),(MAX_VX,0.))

    def test_keep_steering_and_skip_ingress(self):
        class Source:
            start = (0.,0.,0.)

            def project(self,*_):
                return 0.,0.,0.

            def command(self,*_):
                return .10,-.036

        f = StringIO()
        c = paced(Source,Source.start,self.profile,"preview",f)()
        command = c.command([0.,0.],0.,[0.,0.])
        self.assertAlmostEqual(command[1]/command[0],-.36)
        self.assertAlmostEqual(command[0],MIN_PREVIEW_MPS)
        self.assertEqual(json.loads(f.getvalue())["condition"],"preview")
        self.assertEqual(paced(Source,[1.,0.,0.],self.profile,"preview",StringIO())().command([],0.,[]),(.10,-.036))

    def test_lateral_offset_rotates_with_body(self):
        self.assertEqual(perturb([1.,2.,0.],.05,0.),[1.,2.05,0.])

    def test_projection_only_reads_named_geometric_score(self):
        for tree in (0,17,45):
            self.assertEqual(set(order(tree)),{"learned","projected"})
        self.assertEqual(projected(None,[dict(geometric_hint=.25),dict(geometric_hint=-.1)],0).tolist(),[.25,-.1])
