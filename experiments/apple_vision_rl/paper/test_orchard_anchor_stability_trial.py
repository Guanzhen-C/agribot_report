from pathlib import Path
import tempfile
import unittest

import numpy as np

from .orchard_anchor_causal_stability import select_camera
from .orchard_anchor_sim_clock import ARGS, research_observer
from .orchard_anchor_stability_trial import SOURCE, SPAN_NS, WALL_AGE_NS, Window, receipt


BASE = [1.,2.,0.,0.,0.,0.,1.]
TCP = [.3,.2,.9,0.,0.,0.,1.]
T = 1_000_000_000


def packet(dt,**overrides):
    stamp = T+dt
    return dict(ns=stamp,received_ns=10*T+dt,joint_ns=10*T+dt-1,pose=BASE,speed=.01,yaw=0.,
                source=SOURCE,parked=True,free=True,complete=True)|overrides


def fill(w):
    for i in range(4):
        w.offer(packet(i*T//10))


class StableReceiptTests(unittest.TestCase):
    def test_extends_interval_only_with_a_new_measured_packet(self):
        w = Window(BASE,TCP)
        fill(w)
        self.assertEqual(len(w.proof(T+SPAN_NS-1,10*T+SPAN_NS)),4)
        w.offer(packet(SPAN_NS))
        self.assertIsNone(w.proof(T+SPAN_NS,10*T+SPAN_NS))
        self.assertIsNone(w.proof(T,10*T+SPAN_NS+WALL_AGE_NS+1))

    def test_motion_and_duplicates_with_bad_feedback_invalidate_history(self):
        for bad in (dict(speed=.04),dict(yaw=.051),dict(complete=False),dict(parked=False),dict(free=False),
                    dict(pose=[1.005,*BASE[1:]]),dict(joint_ns=10*T-2*WALL_AGE_NS)):
            w = Window(BASE,TCP)
            fill(w)
            w.offer(packet(SPAN_NS,**bad))
            w.offer(packet(SPAN_NS+1))
            self.assertIsNone(w.proof(T,10*T+SPAN_NS+1))
            self.assertEqual(w.generation,1)

    def test_gap_or_rewound_stream_cannot_reuse_old_stability(self):
        for end in (SPAN_NS+210_000_000,10_000_000):
            w = Window(BASE,TCP)
            fill(w)
            w.offer(packet(end))
            self.assertIsNone(w.proof(T+SPAN_NS,10*T+max(end,SPAN_NS)))
            self.assertEqual(w.generation,1)

    def test_receipt_verifies_both_original_snapshot_and_current_interval(self):
        ns = T+SPAN_NS+60_000_000
        with tempfile.TemporaryDirectory() as name:
            file = Path(name)/"anchor_0.npz"
            np.savez(file,depth_ns=ns,tcp_in_base=TCP,base_in_world=BASE,measured_base_speed=.01,measured_base_yaw_rate=0.)
            anchor = dict(path=str(file),sha256="bound",matched_ns=[ns,ns],snapshot_ns=200_000_000)
            body = dict(mode="rolling",path=str(file),sha256="bound",matched_ns=[ns,ns],
                        floor_ns=T+SPAN_NS-1,wait_ns=80_000_000,checked_at_ns=10*T+SPAN_NS,
                        base=BASE,goal=TCP,samples=[packet(i*T//10) for i in range(4)])
            receipt(file,body,anchor,"rolling")
            with self.assertRaises(ValueError):
                receipt(file,body|dict(floor_ns=T+SPAN_NS),anchor,"rolling")
            with self.assertRaises(ValueError):
                receipt(file,body|dict(checked_at_ns=10*T+SPAN_NS+WALL_AGE_NS+1),anchor,"rolling")
            with self.assertRaises(RuntimeError):
                receipt(file,body|dict(goal=[TCP[0]+.002,*TCP[1:]]),anchor,"rolling")

    def test_camera_requires_a_causal_stamp_and_allocates_no_synthetic_data(self):
        times = [975_000_000,1_010_000_000,1_250_000_000,1_121_000_000]
        examined = {"outside":0}
        rgb,depth = object(),object()

        def receive(match):
            return rgb,depth,next(t for t in times if match(t))

        values = select_camera(receive,1_000_000_000,examined,lambda t:t>1_100_000_000)
        self.assertEqual(values,(rgb,depth,1_121_000_000))
        self.assertEqual(examined["outside"],2)
        self.assertEqual(examined["rejected_min_ns"],times[0])
        self.assertEqual(examined["rejected_max_ns"],times[2])

    def test_only_research_fruit_observer_switches_clocks(self):
        invoke = research_observer(lambda name, argv, out, env: argv)
        base = ["/usr/bin/python3", "-m", "agribot_hil_apple.fruit_observer"]
        other = ["/usr/bin/python3", "-m", "agribot_hil_apple.arm_servo"]
        self.assertEqual(invoke("fruit_observer", base, None), base + ARGS)
        self.assertIs(invoke("arm_servo", other, None), other)
        self.assertEqual(len(base), 3)
        with self.assertRaises(ValueError):
            invoke("fruit_observer", other, None)


if __name__=="__main__":
    unittest.main()
