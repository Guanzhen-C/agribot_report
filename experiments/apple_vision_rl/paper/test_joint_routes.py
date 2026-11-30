import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from .joint_routes import arc, geometric_pair, leg
from .mobile_map import blocked_segment
from .route_arc_control import ForwardArc
from .test_mobile_map import grid_file


class JointRoutesTest(unittest.TestCase):
    def test_circular_integral_is_reversible_in_distance(self):
        origin = [2., 3., math.pi/2.]
        self.assertEqual(arc(origin, 0., 0.), origin)
        for k in (-.65, 0., .65, 1.e-12):
            with self.subTest(k=k):
                advanced = arc(origin, k, 1.65)
                expected_yaw = math.remainder(origin[2]+k*1.65, math.tau)
                self.assertAlmostEqual(advanced[2], expected_yaw)
                self.assertLess(math.dist(arc(advanced,k,-1.65),origin), 1.e-10)

    def test_forward_curve_bypasses_an_unknown_cell_barrier(self):
        pixels = Image.new("L", (60,50), 254)
        ImageDraw.Draw(pixels).rectangle((34,28,36,31), fill=205)
        hull = [(x,y) for x,y in ((.14,.12),(.14,-.12),(-.1,-.12),(-.1,.12))]
        park = [2.,2.,0.]
        with tempfile.TemporaryDirectory() as folder:
            grid = grid_file(Path(folder)/"grid",pixels)
            self.assertIsNotNone(blocked_segment(grid,[park,arc(park,0.,1.65)],hull))
            for direction in (-1,1):
                option = leg(grid,hull,park,1.3,direction)["selected"]
                path = option["path"]
                self.assertEqual(path[-1 if direction<0 else 0], park)
                self.assertLess(abs(option["curvature_m_inv"]), 1./1.3)
                if direction>0:
                    self.assertNotEqual(option["curvature_m_inv"], 0.)
                self.assertIsNone(blocked_segment(grid,path,hull))
                for a,b in zip(path,path[1:]):
                    self.assertGreater((b[0]-a[0])*math.cos(a[2])+(b[1]-a[1])*math.sin(a[2]),0.)

    def test_no_path_through_unknown_or_outside(self):
        pixels = Image.new("L", (30,30), 205)
        ImageDraw.Draw(pixels).rectangle((12,12,17,17), fill=254)
        with tempfile.TemporaryDirectory() as folder:
            grid = grid_file(Path(folder)/"grid",pixels)
            hull = [(.1,.1),(.1,-.1),(-.1,-.1),(-.1,.1)]
            self.assertIsNone(leg(grid,hull,[1.5,1.5,0.],1.3,1)["selected"])
            with self.assertRaises(ValueError):
                leg(grid,hull,[1.5,1.5,0.],0.,-1)

    def test_tracker_projects_across_heading_wrap_and_reaches_stop_without_reverse(self):
        for curvature in (-.55,0.,.55):
            with self.subTest(curvature=curvature):
                model = ForwardArc((2.3,5.8,-2.9),1.65,curvature,1.3)
                p = arc(model.start,curvature,.8)
                error = model.project(p[:2],p[2])
                self.assertLess(math.dist(error,(.8,0.,0.)),1.e-9)
                x,y,h = model.start
                pose,twist = [x-.018*math.sin(h),y+.018*math.cos(h),h+.04],(0.,0.)
                for _ in range(500):
                    command = model.command(pose[:2],pose[2],twist)
                    if command is None:
                        break
                    vx,wz = twist = command
                    self.assertGreater(vx,0.)
                    self.assertLess(abs(wz/vx),1./model.radius)
                    pose = arc(pose,wz/vx,.05*vx)
                else:
                    self.fail("Controller never reached the registered brake envelope")
                self.assertLess(math.dist(pose[:2],model.goal[:2]),.04)
                self.assertTrue(model.can_brake(pose[:2],pose[2],twist))

    def test_tracker_vetoes_a_pose_past_the_end_and_invalid_feedback(self):
        model = ForwardArc((0.,0.,0.),1.65,-.55,1.3)
        overshot = arc(model.start,model.curvature,1.73)
        with self.assertRaisesRegex(ValueError,"left the certified"):
            model.command(overshot[:2],overshot[2],(.08,-.045))
        with self.assertRaisesRegex(ValueError,"Nonfinite"):
            model.command([0.,0.],math.nan,(0.,0.))

    @patch("experiments.apple_vision_rl.paper.joint_routes.projection")
    def test_pair_preflight_requires_two_stable_distinguishable_components(self, project):
        sites = [dict(site=s,tree=i,socket_pose=[.4,i*.12,.65,0.,0.,0.]) for s,i in zip("abc",range(1,4))]
        bases = [[0.,0.,0.,0.,0.,0.,1.],[0.,0.,.02,0.,0.,0.,1.]]
        project.side_effect = lambda site,pose,z: [site["tree"]*100.,220.]
        result = geometric_pair("a", sites[:2], bases)
        self.assertEqual((result["side"],result["context_site"]),("left","b"))
        self.assertIsNone(geometric_pair("a",sites,bases))
        project.side_effect = lambda site,pose,z: [(3-site["tree"] if z>.01 else site["tree"])*100.,220.]
        self.assertIsNone(geometric_pair("a",sites[:2],bases))


if __name__ == "__main__":
    unittest.main()
