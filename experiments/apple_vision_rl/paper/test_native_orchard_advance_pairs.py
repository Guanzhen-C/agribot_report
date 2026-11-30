"""Tests for measured paired supervision and matched whole-vocabulary replay."""

import unittest

import numpy as np

from task_vla_wire import Action
from .native_orchard_phase_capture import FRUITS, verify_stroke
from .native_orchard_phase_fit import PHASES, pair_loss, schedule
from .native_orchard_phase_input_cross import crossover, shapley


class NativeAdvancePairTest(unittest.TestCase):
    def test_certify_measured_open_stroke_not_a_second_immobile_frame(self):
        before = dict(phase="pregrasp",model=FRUITS[0],step=2,wrist_stamp_ns=100,
                      overview_stamp_ns=100,tcp=[.1,.2,.3],axis=[0.,1.,0.],remaining_m=.075,
                      base=[1.,2.,.04,0.,0.,0.,1.])
        valid = before|dict(phase="at_stem",step=3,wrist_stamp_ns=500,overview_stamp_ns=500,
                            tcp=[.1,.275,.3],remaining_m=0.)
        self.assertAlmostEqual(verify_stroke(before,valid)["travel_m"],.075)
        for other in (valid|dict(tcp=before["tcp"]),valid|dict(model=FRUITS[1]),
                      valid|dict(overview_stamp_ns=100),valid|dict(base=[1.,2.016,.04,0.,0.,0.,1.])):
            with self.subTest(other=other), self.assertRaises(ValueError):
                verify_stroke(before,other)

    def test_training_schedule_mixes_only_exact_pairs_with_all_action_rehearsal(self):
        legacy = [dict(path="archived",actions=list(map(int,Action)))]
        pairs = [dict(path=f"paired{i}",fruit=f,step=0,actions=list(PHASES)) for i,f in enumerate(FRUITS)]
        rows = list(schedule(legacy,pairs,64,42))
        together = [r for r in rows if r["paired"]]
        self.assertEqual([r["indices"][:2] for r in together[:2]],[
            [["paired0",0],["paired0",1]],[["paired1",0],["paired1",1]]])
        self.assertEqual(len(together),32)
        self.assertEqual({label for r in rows for label in r["labels"]},set(Action))
        self.assertEqual(rows,list(schedule(legacy,pairs,64,42)))

    def test_auxiliary_loss_cannot_hide_one_bad_endpoint(self):
        import torch

        target = torch.tensor(PHASES,dtype=torch.long)
        scores = torch.zeros((2,len(Action)))
        scores[0,Action.ADVANCE] = 2.
        scores[1,Action.CLOSE] = 20.
        regular = pair_loss(scores,target,.6)
        early = scores.clone()
        early[0,Action.CLOSE] = 3.
        other = scores.clone()
        other[0,Action.DETACH] = 3.
        self.assertGreater(pair_loss(early,target,.6),regular+1.)
        self.assertGreater(pair_loss(other,target,.6),regular+1.)

    def test_stream_cross_replaces_only_registered_channels(self):
        earlier = np.zeros((3,2)),np.arange(4)
        later = np.ones((3,2)),np.arange(4)+10
        x,s = crossover(earlier,later,0b1010)
        self.assertEqual(x[:,0].tolist(),[0.,1.,0.])
        self.assertEqual(s.tolist(),[10,11,12,13])
        self.assertEqual(shapley([0.,2.,5.,11.],2),[4.,7.])
