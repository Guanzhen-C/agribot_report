import unittest

import numpy as np

from ..continuous_chunk import HORIZON, MAX_GAP_M
from .audit_native_candidate_progress import analyze_batch


class CandidateProgressTest(unittest.TestCase):
    def test_unqueried_and_refused_actions_are_not_certified_alternatives(self):
        actions = np.zeros((4,HORIZON,7))
        actions[:,:,6] = MAX_GAP_M
        actions[1:,:,0] = .014
        actions[3,:,6] = .003
        packet = dict(count=4,selected=0,actions_before_dispatch=actions.tolist(),
            kinematic=[dict(candidate=i,timed_segments=4) for i in range(4)],
            collision=[dict(candidate=0,collision_checked_segments=4),dict(candidate=1,rejected="branch"),
                       dict(candidate=3,collision_checked_segments=4)])
        observed = [0.,0.,0.,0.,0.,0.,1.,MAX_GAP_M]
        command = dict(issued=True,actions=actions[0].tolist(),execution={"segments":[{}]*4})
        result = analyze_batch(packet,observed,np.array([.06,0.,0.]),command)
        self.assertEqual(result["better_kinematic_unchecked"],[2])
        self.assertEqual(result["better_collision_certified"],[3])
        self.assertEqual(result["candidates"][1]["collision_result"],"refused")
        self.assertTrue(result["candidates"][3]["closure_near_witness"])

    def test_kinematically_impossible_closure_does_not_count_as_supported(self):
        actions = np.zeros((1,HORIZON,7))
        packet = dict(count=1,selected=None,actions_before_dispatch=actions.tolist(),
                      kinematic=[dict(candidate=0,rejected="timing")],collision=[])
        model = analyze_batch(packet,[0.,0.,0.,0.,0.,0.,1.,MAX_GAP_M],np.zeros(3),dict(issued=False))
        self.assertFalse(model["candidates"][0]["clear_close"])
        self.assertIsNone(model["chosen"])


if __name__=="__main__":
    unittest.main()
