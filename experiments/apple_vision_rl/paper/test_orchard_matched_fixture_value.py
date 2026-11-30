import unittest
from unittest.mock import patch

from .orchard_anchor_route_bank import T_SIM_NS
from . import orchard_matched_fixture_value as replay


class MatchedFixtureValueTests(unittest.TestCase):
    def test_real_overrun_keeps_only_an_actual_predeadline_first_frame(self):
        begin = 5_000_000_000
        first = {"matched_ns":[begin+200_000_000]*2}
        record = dict(returned=True,reached_legs=4,begin_ns=begin,frame_end_ns=begin+T_SIM_NS+7_000_000,
                      elapsed_wall_s=10.5,reserved_s=7.2,frames={"first":first,"terminal":"late.npz"})
        item = dict(status="motion_budget_exceeded",source="raw.json",goals=["first","second","terminal"])
        with patch.object(replay,"read",return_value=record),patch.object(replay,"frame_receipt") as verify:
            out = replay.timed_option(item,{"base":"base"}, {"raw.json":"hash"})
        self.assertEqual(out["frames"],{"first":first})
        self.assertFalse(out["useful"])
        self.assertEqual(out["elapsed_s"],8.)
        verify.assert_called_once_with(first,"first","base",{"raw.json":"hash"})

    def test_fixed_side_spends_time_but_does_not_continue_after_failed_anchor(self):
        option = dict(anchor_ready=False,useful=False,first_s=2.1,elapsed_s=7.1)
        row = dict(tree=137,profile="aimed_minus",status="available",transitions={"aimed_minus":option})
        outcome = replay.fixed([row],"aimed_minus")
        self.assertEqual(outcome["useful"],0)
        self.assertFalse(outcome["rows"][0]["continued"])
        self.assertEqual(outcome["rows"][0]["time_s"],2.1)
        self.assertAlmostEqual(outcome["tree_mean_utility"],-2.1*replay.PRICE)


if __name__=="__main__":
    unittest.main()
