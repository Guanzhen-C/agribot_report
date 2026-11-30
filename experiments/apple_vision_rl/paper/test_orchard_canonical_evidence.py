import unittest

import numpy as np

from .orchard_canonical_evidence_fit import conservative, counts, forecast, prediction
from .orchard_canonical_observability import NSELECT, NZ, NR, action_features, descriptor, support
from .orchard_evidence_cohort import split


class CanonicalEvidenceTests(unittest.TestCase):
    def test_canonical_volume_is_target_relative_and_ignores_nearby_surface(self):
        x = np.array([1.,2.,3.])
        p = np.array([[.001,0.,0.],[.003,0.,.005],[.008,0.,0.],[0.,0.,.022]])
        histogram = support(p+x,x)
        self.assertEqual(histogram.shape,(NZ,NR))
        self.assertEqual(histogram.sum(),2)
        np.testing.assert_array_equal(histogram.sum(axis=0),[1,1,0])

    def test_two_observations_are_required(self):
        with self.assertRaises(ValueError):
            descriptor([None],None)

    def test_calibration_abstains_without_both_classes_or_on_a_tie(self):
        self.assertIsNone(conservative(np.array([.9,.9]),np.array([False,True])))
        self.assertIsNone(conservative(np.array([.9,.8]),np.array([False,False])))
        t = conservative(np.array([.8,.8,.92,.3]),np.array([False,True,True,False]))
        self.assertGreater(t,.8)
        self.assertEqual(counts(np.array([.8,.8,.92,.3]),np.array([False,True,True,False]),t),
                         {"n":4,"tp":1,"fp":0,"fn":1,"tn":2})

    def test_registered_split_never_shares_trees_and_is_order_invariant(self):
        roster = [dict(tree=t,layout="a" if t<5 else "b") for t in range(10)]
        chosen = split(roster)
        self.assertEqual(chosen,split(list(reversed(roster))))
        self.assertEqual(list(chosen.values()).count("test"),4)
        self.assertEqual(list(chosen.values()).count("calibration"),2)
        with self.assertRaises(ValueError):
            split([*roster,roster[0]])

    def test_first_frame_features_and_budget_do_not_consume_future_images(self):
        pose = np.array([0,0,0,0,0,0,1],dtype=float)
        image = (pose,pose,np.full((480,640),.12,dtype=np.float32))
        data = action_features(image,pose,pose,{"stay":3.,"retreat":9.})
        self.assertEqual(len(data["stay"]["x"]),NSELECT)
        m = dict(mean=[0.]*NSELECT,scale=[1.]*NSELECT,
                 ensemble=[[dict(w=np.zeros((2,NSELECT)).tolist(),b=[2.,1.])]])
        np.testing.assert_allclose(prediction(m,data["stay"]["x"]),1/(1+np.exp(-np.array([2.,1.]))))
        a = forecast(m,data)
        self.assertEqual(set(a),{"stay"})
        data["stay"].update(native=False,fraction=0.,visible=False,proof=np.inf)
        self.assertEqual(a,forecast(m,data))
        self.assertEqual(forecast(m,data,{"retreat"}),{})


if __name__=="__main__":
    unittest.main()
