import unittest

from .orchard_capture_reserve_study import budget
from .orchard_single_terminal_path import best, sole
from .orchard_terrain_spawn_diagnostic import CLEARANCE_M, corrected_height


class SinglePathTests(unittest.TestCase):
    @staticmethod
    def candidate(index,good):
        return dict(index=index,complete=good,labels=[1]*4 if good else [0,None,None,None],features=[1.])

    def test_the_fallback_admits_one_live_path_not_a_missing_or_ranked_bank(self):
        a,b = self.candidate(4,True),self.candidate(0,False)
        self.assertIs(sole([a,b]),a)
        self.assertIsNone(sole([a]))
        self.assertIsNone(sole([b,self.candidate(1,False)]))
        self.assertIsNone(sole([a,self.candidate(1,True)]))

    def test_complete_flag_or_feature_vector_alone_cannot_qualify(self):
        a,b = self.candidate(4,True),self.candidate(0,False)
        self.assertIsNone(sole([a|dict(labels=[1,1,1,0]), b]))
        del a["features"]
        self.assertIsNone(sole([a,b]))
        with self.assertRaises(ValueError):
            sole([a,a])

    def test_optically_attractive_but_physically_late_path_never_wins(self):
        cases = dict(preserve_selected_sightline=dict(result="sequence_veto",value=1.0),
                     visible_midpoint_forward=dict(result="admitted",value=0.2))
        self.assertEqual(best(cases),"visible_midpoint_forward")
        cases["visible_midpoint_forward"]["result"] = "planning_veto"
        self.assertIsNone(best(cases))

    def test_spawn_preserves_clearance_at_the_highest_effective_support(self):
        heights = [-.10,-.08,-.091,-.10]
        offsets = [-.126,-.126,-.128,-.128]
        wheels = [dict(surface_m=z,bottom_in_model_m=o) for z,o in zip(heights,offsets,strict=True)]
        result = corrected_height(wheels)
        self.assertAlmostEqual(result,.058)
        self.assertAlmostEqual(min(result+o-z for z,o in zip(heights,offsets,strict=True)),CLEARANCE_M)
        with self.assertRaises(ValueError):
            corrected_height(wheels[:3])
        wheels[0]["surface_m"] = float("nan")
        with self.assertRaises(ValueError):
            corrected_height(wheels)

    def test_timing_reserve_is_computed_before_ranking_and_does_not_grant_time(self):
        self.assertEqual(budget([1.,1.1]),2.9)
        self.assertEqual(budget([1.8,2.0,1.9]),3.8)
        with self.assertRaises(ValueError):
            budget([1.9,float("inf")])


if __name__=="__main__":
    unittest.main()
