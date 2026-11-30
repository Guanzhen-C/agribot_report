"""The training route must keep all canonical waypoints and no legacy arm commands."""

import unittest

from .collect_driven_training_native_failures import keep_only


class DrivenTrainingPlanTests(unittest.TestCase):
    def test_removing_old_targets_does_not_remove_fixed_waypoints(self):
        waypoints = [[i,1,0] for i in range(23)]
        source = dict(schema="old",full_map="map",source="source",start=[-1,1,0],fixed_waypoints=waypoints,
                      pass_order=list(range(1,24)),local_only=True,teacher_hints="legacy",legs=[
            dict(passes=[1,2],harvest=dict(sites=["old"],pose=[1,2,0])),
            dict(passes=[],harvest=dict(sites=["wanted"],pose=[1,3,0],lead_in=[-1,3,0],
                                       rejoin=[3,3,0],legacy_motion="omit")),
            dict(passes=[],harvest=dict(sites=["another"],pose=[4,3,0])),
            dict(passes=list(range(3,24)),harvest=None),
        ])
        route,stop = keep_only(source,"wanted")
        self.assertEqual(route["fixed_waypoints"],source["fixed_waypoints"])
        self.assertEqual(route["legs"][0]["goals"],waypoints[:2])
        self.assertEqual(route["legs"][1]["goals"],[[-1,3,0],[1,3,0]])
        self.assertEqual(route["legs"][2]["goals"],[[3,3,0],*waypoints[2:]])
        self.assertNotIn("teacher_hints",route)
        self.assertNotIn("legacy_motion",stop)
        with self.assertRaises(ValueError):
            keep_only(source,"missing")


if __name__ == "__main__":
    unittest.main()
