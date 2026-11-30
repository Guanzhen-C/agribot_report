"""Check mechanism isolation and simulator-time joining without altered deadlines."""

import math
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from .orchard_deadline_harvest import contact_budget
from .orchard_factorized_evidence import timing
from .orchard_factorized_schedule import MAX_CLOCK_WAIT_NS,choice,join_clock
from .orchard_route_reserve import padding_reserve,planar_residual_bounds
from .mobile_map import Grid


def option(i,score,seconds,kind="switch",ok=True):
    return dict(index=i,score=score,remaining_s=seconds,kind=kind,certified=ok)


class Isolation(unittest.TestCase):
    def test_same_bank_disentangles_old_top_and_shorter_variant(self):
        original=option(4,.91,10.809)
        slower=option(0,.83,10.61)
        continuation=option(0,.83,8.669,kind="continue")
        rows=[original,slower,continuation,option(8,1.2,8.1,ok=False)]
        self.assertEqual(choice(rows,"switch_top"),original)
        self.assertIsNone(choice(rows,"time_only"))
        self.assertEqual(choice(rows,"continue_only"),original)
        self.assertEqual(choice(rows,"combined"),continuation)

    def test_continuation_only_does_not_rerank_to_a_lower_score(self):
        a=option(0,.9,10.5)
        b=option(0,.9,8.4,kind="continue")
        c=option(1,1.,11.)
        self.assertEqual(choice([a,b],"continue_only"),b)
        self.assertEqual(choice([a,b,c],"continue_only"),c)

    def test_time_only_can_select_a_faster_switch(self):
        a=option(4,1.,10.1)
        b=option(2,.9,9.3)
        self.assertEqual(choice([a,b],"time_only"),b)


class SimulatorClock(unittest.TestCase):
    def test_wait_uses_true_current_clock_and_same_original_image_age(self):
        t=2_000_000_000
        ticks=iter((t,t+13_000_000))
        measured=join_clock(t+3_000_000,lambda:next(ticks),lambda:None)
        self.assertEqual(measured["after_ns"],t+13_000_000)
        self.assertTrue(measured["accepted"])
        budget=contact_budget([measured["image_ns"]],measured["after_ns"],9.995)
        self.assertFalse(budget["admitted"])

    def test_far_future_or_reset_is_rejected(self):
        self.assertFalse(join_clock(2_060_000_000,lambda:2_000_000_000,lambda:None)["accepted"])
        ticks=iter((2_000_000_000,1_990_000_000))
        self.assertFalse(join_clock(2_005_000_000,lambda:next(ticks),lambda:None)["accepted"])

    def test_clock_that_does_not_advance_times_out_without_changing_image_time(self):
        wall=iter((0,MAX_CLOCK_WAIT_NS,MAX_CLOCK_WAIT_NS))
        z=join_clock(2_004_000_000,lambda:2_000_000_000,lambda:None,lambda:next(wall))
        self.assertFalse(z["accepted"])
        self.assertEqual(z["image_ns"],2_004_000_000)

    def test_second_view_budget_cannot_use_an_earlier_clock(self):
        joined=dict(accepted=True,image_ns=2_004_000_000,after_ns=2_009_000_000)
        anchor=[joined["image_ns"]]
        time=2_008_000_000
        budget=dict(event="orchard_second_view_budget",sim_time=time*1e-9,first_anchor_ns=anchor[0],
                    **contact_budget(anchor,time,9.995))
        with self.assertRaisesRegex(ValueError,"accepted original anchor"):
            timing([budget],dict(time_ns=2_003_000_000),[joined])


class RouteReserve(unittest.TestCase):
    def test_extra_padding_detects_clearance_loss_in_original_raster(self):
        cells=Image.new("L",(100,100),255)
        ImageDraw.Draw(cells).rectangle((0,39,99,40),fill=0)
        grid=Grid(Path("map.yaml"),Path("map.pgm"),dict(origin=[0,0,0],resolution=.01,negate=0,free_thresh=.2),cells)
        footprint=[(.1,.065),(.1,-.065),(-.1,-.065),(-.1,.065)]
        near=padding_reserve(grid,[(.3,.5,0),(.6,.5,0)],footprint,.02)
        distant=padding_reserve(grid,[(.3,.32,0),(.6,.32,0)],footprint,.02)
        self.assertEqual((near["last_clear_mm"],near["first_blocked_mm"]),(0,10))
        self.assertEqual((distant["last_clear_mm"],distant["first_blocked_mm"]),(60,None))

    def test_planar_translation_and_rotation_guard_remain_separate_from_height(self):
        bound,=planar_residual_bounds([(.003,.004,7,.3,.4,.2)],[(1,0)])
        self.assertAlmostEqual(bound,.005+2*math.sin(.1))
