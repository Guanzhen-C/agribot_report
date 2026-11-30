import unittest

from ..parked_scene import FINGERS, JOINTS
from .route_vla_stop import verify_publications


class RouteStopPublicationTest(unittest.TestCase):
    def setUp(self):
        trajectory = [[0.]*8,[.01]*8]
        self.chunk = dict(issued=True,finished=True,execution=dict(
            published_ns=20,native_setpoints=trajectory,native_delays_sec=[.02,0.]))
        self.message = dict(sim_time_ns=20,joint_names=JOINTS+FINGERS,positions=trajectory,delays_sec=[.02,0.])

    def test_accepts_exact_issued_prefix_and_ignores_refusal(self):
        self.assertEqual(verify_publications([dict(issued=False),self.chunk],[self.message]),1)

    def test_refuses_any_non_vla_trajectory_or_delays(self):
        with self.assertRaises(ValueError):
            verify_publications([self.chunk],[self.message,self.message])
        with self.assertRaises(ValueError):
            verify_publications([self.chunk],[self.message|dict(delays_sec=[.10,0.])])
        with self.assertRaises(ValueError):
            verify_publications([self.chunk|dict(finished=False)],[self.message])


if __name__=="__main__":
    unittest.main()
