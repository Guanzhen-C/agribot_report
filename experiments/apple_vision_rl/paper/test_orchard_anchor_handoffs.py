from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from .orchard_anchor_measured_handoff import dispatched_joint_gap, recertify, reserve_s
from .orchard_anchor_temporal_handoff import AdvanceConsensus, SIM_BUDGET_NS, SPACING_NS


POSE = [0.,0.,0.,0.,0.,0.,1.]
LOCKED_ANGLE = [-.6,-.2]


def sample(stamp, *, tcp=POSE, joints=(0.,)*8):
    return (stamp,stamp),tcp,POSE,joints


def vote(margin=.6):
    return dict(accepted=margin>=.12,margin=margin,model_input="input.npz",scores=[1.,0.])


def state(names, values):
    return SimpleNamespace(joint_state=SimpleNamespace(name=names,position=values))


class AnchorHandoffTests(unittest.TestCase):
    def test_reserve_counts_real_frames_and_omits_stationary_motion(self):
        self.assertAlmostEqual(reserve_s([None,1.,2.],3),4.86)
        self.assertEqual(reserve_s([None],0),0.)

    def test_joint_gap_uses_joint_identity_not_array_order(self):
        desired = state(["joint1","joint2"],[.7,.2])
        live = state(["joint2","joint1"],[.202,.7])
        self.assertAlmostEqual(dispatched_joint_gap(desired,live),.002)
        with self.assertRaises(RuntimeError):
            dispatched_joint_gap(desired,state(["unrelated","joint1"],[.202,.7]))

    def test_recertification_retries_the_same_angle_only_for_final_transient(self):
        rejected = dict(labels=[1,1,1,0],details={"stow_after_release":"motion planning code -2"})
        passed = dict(labels=[1,1,1,1],details={})
        chain = Mock()
        chain.read_target.return_value = "target","grasp","stem",None
        chain.checks.check.side_effect = [rejected,passed]
        self.assertIs(recertify(chain,"fruit",LOCKED_ANGLE),chain.checks.last_staging)
        self.assertEqual([c.args for c in chain.checks.check.call_args_list],[tuple(LOCKED_ANGLE)]*2)
        self.assertEqual(chain.checks.inspect_start.call_count,2)

    def test_other_full_chain_failure_does_not_retry_or_fallback(self):
        chain = Mock()
        chain.read_target.return_value = "target","grasp","stem",None
        chain.checks.check.return_value = dict(labels=[1,0,0,0],details={})
        with self.assertRaises(RuntimeError):
            recertify(chain,"fruit",LOCKED_ANGLE)
        chain.checks.check.assert_called_once_with(*LOCKED_ANGLE)

    def test_low_margin_is_not_counted_as_a_vote(self):
        c = AdvanceConsensus(.12)
        self.assertFalse(c.add(sample(1),"ADVANCE",vote(.015)))
        self.assertFalse(c.add(sample(1+SPACING_NS),"ADVANCE",vote()))
        self.assertTrue(c.add(sample(1+2*SPACING_NS),"ADVANCE",vote()))
        self.assertFalse(c.records[0]["usable"])
        with self.assertRaises(RuntimeError):
            c.add(sample(1+3*SPACING_NS),"ADVANCE",vote())

    def test_pose_change_or_stale_image_cannot_authorize_advance(self):
        st = 1+SPACING_NS
        changed = [*POSE]
        changed[0] = .004
        for bad in (sample(1),sample(1+SIM_BUDGET_NS+1),sample(st,tcp=changed),
                    sample(st,joints=(.004,0.,0.,0.,0.,0.,0.,0.))):
            with self.subTest(sample=bad):
                c = AdvanceConsensus(.12)
                self.assertFalse(c.add(sample(1),"ADVANCE",vote()))
                with self.assertRaises(RuntimeError):
                    c.add(bad,"ADVANCE",vote())

    def test_contradictory_raw_vote_resets_confirmation(self):
        c = AdvanceConsensus(.12)
        self.assertFalse(c.add(sample(1),"ADVANCE",vote()))
        self.assertFalse(c.add(sample(1+SPACING_NS),"CLOSE",vote()))
        self.assertFalse(c.add(sample(1+2*SPACING_NS),"ADVANCE",vote()))


if __name__=="__main__":
    unittest.main()
