import unittest

from .continuous_chunk import EXECUTE_STEPS
from .probe_held_far_wrist_recovery import VIEWS, summarize


class HeldFarWristScoreTest(unittest.TestCase):
    def test_positive_progress_requires_open_jaw_and_complete_mechanical_prefix(self):
        data = []
        for view,loss in zip(VIEWS,(0.,2.),strict=True):
            data.extend([
                dict(frame=1,seed=5,view=view,start_deg=80.,raw_gain_deg=3.-loss,open_prefix=True,
                     certified_segments=EXECUTE_STEPS,checked_gain_deg=3.-loss),
                dict(frame=2,seed=5,view=view,start_deg=113.,raw_gain_deg=4.-loss,open_prefix=False,
                     certified_segments=EXECUTE_STEPS,checked_gain_deg=4.-loss),
                dict(frame=3,seed=5,view=view,start_deg=113.,raw_gain_deg=5.-loss,open_prefix=True,
                     certified_segments=EXECUTE_STEPS-1,checked_gain_deg=5.-loss),
            ])
        result = summarize(data)
        first = result[VIEWS[0]]
        self.assertEqual(first["positive_raw"],2)
        self.assertEqual(first["positive_open_mechanical"],1)
        self.assertEqual(first["rear_hemisphere"]["positive_open_mechanical"],0)
        self.assertEqual(first["complete_rate_reserve"],2)
        self.assertEqual(result["paired_unaltered_minus_blurred_deg"],2.)
