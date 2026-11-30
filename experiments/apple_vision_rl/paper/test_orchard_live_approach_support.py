import math
from types import SimpleNamespace
import unittest

from .orchard_alternate_park_handoff import roster
from .orchard_live_approach_support import OFFSETS, actual_twig, offered, straight_query
from .orchard_terminal_pitch_pair import changed_direction


class LocalAngleSupportTests(unittest.TestCase):
    def test_fixed_neighbourhood_excludes_the_original_directions(self):
        original = [[-.125,-.20],[-.485,-.20],[-.305,-.36],[-.125,-.10]]
        result = offered([dict(actual_angles=a) for a in original])
        self.assertEqual(len(result),len(OFFSETS)-1)
        self.assertTrue(all(math.dist(a,b)>.02 for a in result for b in original))
        self.assertTrue(all(-1.2<=a<=1.2 and -.42<=p<=.25 for a,p in result))

    def test_can_neither_invent_a_reference_nor_exceed_the_safe_menu(self):
        for data in ([],[dict(actual_angles=[float("nan"),-.20])],[dict(actual_angles=[1.18,-.20])]):
            with self.subTest(data=data),self.assertRaises(ValueError):
                offered(data)

    def test_actual_twig_readback_uses_only_the_original_entity_query(self):
        from agribot_hil_apple.harvest import pose

        def state(name,service,request):
            self.assertEqual((name,request.name,request.reference_frame),
                             ("/gazebo/get_entity_state","fixture","world"))
            return SimpleNamespace(success=True,state=SimpleNamespace(pose=pose([.1,.2,.3])))

        self.assertEqual(actual_twig(SimpleNamespace(call=state),"fixture"),[.1,.2,.3,0.,0.,0.,1.])

    def test_failed_straight_path_is_a_veto_and_never_reaches_loaded_check(self):
        def no_path(*args):
            raise RuntimeError("Cartesian fraction 0.059")

        owner = SimpleNamespace(target=[0.,0.,0.],direction=[1.,0.,0.],q=[0.,0.,0.,1.])
        checker = SimpleNamespace(start_valid=True,grasp=[.075,0.,0.],cartesian=no_path)
        result = straight_query(owner,checker,None,dict(tcp=[.026,0.,0.]))
        self.assertEqual(result["labels"],[0,None,None,None])
        self.assertEqual(result["error"],"Cartesian fraction 0.059")

    def test_park_priority_cannot_nominate_two_nearly_identical_headings(self):
        rows = [dict(park=k,pose=[0.,0.,y],common=n,clear_mm=60,eligible=ok)
                for k,y,n,ok in (("a",1.,6,True),("b",1.1,6,True),("c",-1.,5,True),
                                ("d",2.,7,False),("e",.1,8,True))]
        self.assertEqual([r["park"] for r in roster(rows,[0.,0.,0.])],["a","c"])

    def test_pitch_only_change_keeps_azimuth_about_the_calibrated_stem(self):
        old = [math.cos(.2),0.,-math.sin(.2)]
        a = changed_direction(old,[0.,0.,1.],(0.,.1))
        self.assertAlmostEqual(a[0],math.cos(.1))
        self.assertAlmostEqual(a[1],0.)
        self.assertAlmostEqual(a[2],-math.sin(.1))
        with self.assertRaises(ValueError):
            changed_direction(old,[0.,0.,.5],(0.,.1))
