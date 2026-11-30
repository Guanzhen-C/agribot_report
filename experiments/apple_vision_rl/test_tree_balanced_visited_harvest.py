import unittest

from .train_tree_balanced_visited_harvest import merge_by_tree


class TreeBalancedVisitedTest(unittest.TestCase):
    def test_multiple_recordings_do_not_create_more_tree_choices(self):
        proof_to_tree={"proof_a":27,"proof_b":27,"proof_c":152}
        pool={"proof_a":[(0,4),(0,5)],"proof_b":[(1,7)],"proof_c":[(2,0)]}
        merged=merge_by_tree(pool,proof_to_tree)
        self.assertEqual(dict(merged),{27:[(0,4),(0,5),(1,7)],152:[(2,0)]})

    def test_does_not_replace_stock_training_sampler(self):
        self.assertIsNone(merge_by_tree({232:[1,2],207:[3]},{}))
        self.assertIsNone(merge_by_tree({"known":[1],"unknown":[2]},{"known":232}))
        self.assertIsNone(merge_by_tree({},{}))


if __name__=="__main__":
    unittest.main()
