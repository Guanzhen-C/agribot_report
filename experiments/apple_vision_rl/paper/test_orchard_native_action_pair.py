import unittest

from .orchard_native_action_pair import ASSIGNMENTS, SCHEMA, assigned_rank


class CandidateAssignmentTests(unittest.TestCase):
    def setUp(self):
        tag,sel = ASSIGNMENTS[0]
        self.cfg = dict(case=dict(park_id=tag,assigned_action=sel,assigned_trim_m=-.00018,action_protocol=SCHEMA))
        self.candidates = [dict(trim_m=-.00018,score=.2),dict(trim_m=.00018,score=.7)]

    def test_execute_preassigned_rank_without_changing_candidate_scores(self):
        native = lambda *_:(self.candidates,1)
        result, index = assigned_rank(native)(self.cfg,[],[],[],None,None)
        self.assertIs(result,self.candidates)
        self.assertEqual(index,0)

    def test_no_assignment_can_override_native_abstention(self):
        native = lambda *_:(self.candidates,None)
        self.assertIsNone(assigned_rank(native)(self.cfg,[],[],[],None,None)[1])

    def test_disallow_a_different_menu_or_an_unregistered_action(self):
        native = lambda *_:([dict(trim_m=-.0002),self.candidates[1]],1)
        with self.assertRaises(ValueError):
            assigned_rank(native)(self.cfg,[],[],[],None,None)
        with self.assertRaises(ValueError):
            assigned_rank(native)(dict(case=self.cfg["case"]|dict(assigned_action=2)),[],[],[],None,None)


if __name__ == "__main__":
    unittest.main()
