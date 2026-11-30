import unittest
from types import SimpleNamespace

import numpy as np

from . import retreat_progress as witness
from .orchard_native_retreat_latched_sample import latch


class RetreatCertificateTests(unittest.TestCase):
    def setUp(self):
        model = "harvest_apple_2"
        base = [0., 0., .1, 0., 0., 0., 1.]
        start = [.5, .1, .4, 0., 0., 0., 1.]
        goal = [*(np.asarray(start[:3])+witness.signed_delta(start, [0.,1.,0.])), *start[3:]]
        self.motion = dict(model=model, branch=list(witness.SHORT), stem=[0.,1.,0.], start=start, goal=goal,
             base_start=base, dispatch_ns=1_100_000_000, finished_ns=2_000_000_000,
             finished_wall_ns=6_000_000_000, joint_goal={"joint1": .45})
        body = [dict(ns=k, received_ns=6_000_000_000+k-2_000_000_000, joint_ns=6_000_000_000+k-2_000_000_000,
                     pose=base, speed=.006, yaw=.002, source=witness.still.SOURCE, parked=True, free=True, complete=True)
                for k in (2_100_000_000, 2_200_000_000, 2_300_000_000, 2_400_000_000)]
        self.query = dict(held=model, requested=model, deposited=False, parked=True, unrestrained=True,
             wrist_ns=2_450_000_000, decision_ns=2_460_000_000, body_ns=2_400_000_000,
             wall_ns=6_460_000_000, joint_wall_ns=6_420_000_000, base=base, body_packets=body, tcp=goal,
             joints={"joint1": .451}, contact={str(side): [[2_440_000_000, [
                 f"hil_ackermann::manipulator_finger{side}::pad", f"{model}::fruit::grasp_stem"]]]
                 for side in (1,2)})

    def test_actual_signed_motion_changes_only_history_fields(self):
        proof = witness.assess(self.motion, self.query)
        self.assertTrue(proof["accepted"])
        self.assertAlmostEqual(proof["projected_m"], np.hypot(*witness.SHORT))
        s = np.zeros(30, np.float32)
        s[22], s[24] = 4., 2.
        s[25] = proof["projected_m"]/.10
        s[29] = 4.*s[25]
        changed, note = witness.qualify(s,proof)
        self.assertEqual(note, "normalized_physical_travel")
        self.assertEqual(np.flatnonzero(changed-s).tolist(), [25,29])

    def test_equal_magnitude_backward_and_wrong_goal_do_not_qualify(self):
        start, goal = (np.asarray(self.motion[k]) for k in ("start", "goal"))
        backward = [*(2.*start[:3]-goal[:3]), *start[3:]]
        actual = witness.assess(self.motion, self.query | dict(tcp=backward))
        self.assertEqual(actual["reason"], "signed_endpoint")
        self.assertLess(actual["projected_m"], 0.)
        replanned = witness.assess(self.motion | dict(goal=backward), self.query | dict(tcp=backward))
        self.assertEqual(replanned["reason"], "different_planned_goal")

    def test_custody_and_freshness_are_required_independently(self):
        checks = [
            (dict(held="apple_other"), "identity_or_mode"),
            (dict(wrist_ns=self.motion["finished_ns"]),"causal_clock"),
            (dict(joint_wall_ns=self.motion["finished_wall_ns"]),"stale_joints"),
            (dict(base=[.02,0.,.1,0.,0.,0.,1.]),"missing_continuous_base"),
            (dict(contact={"1":self.query["contact"]["1"],"2":[]}),"no_fresh_same_fruit_contact"),
            (dict(joints={"joint1":.47}), "joint_endpoint"),
        ]
        raw = np.zeros(30, np.float32)
        for edit, reason in checks:
            with self.subTest(reason=reason):
                proof = witness.assess(self.motion, self.query | edit)
                self.assertEqual(proof["reason"], reason)
                self.assertIs(witness.qualify(raw, proof)[0], raw)

    def test_original_sample_is_latched_before_same_stamp_replacement(self):
        first = dict(ns=400, pose=[0.,0.,0.])
        later = dict(ns=400, pose=[.00001,0.,0.])
        arm = SimpleNamespace(wait_observation=lambda: first, _anchor_window=SimpleNamespace(rows=[first]))
        actor = SimpleNamespace(phase="clear", arm=arm)

        def real_observation(b, step, suffix="", after=None):
            packet = b.arm.wait_observation()
            b.arm._anchor_window.rows[0] = later
            return packet

        def consume(original):
            def observe(b, *args, **kwargs):
                return original(b, *args, **kwargs), b.arm._anchor_window.rows[0]
            return observe

        actual, history = latch(real_observation, consume)(actor, 5)
        self.assertEqual(actual, history)
        self.assertNotEqual(history, later)
        self.assertIsNone(arm._anchor_window)
