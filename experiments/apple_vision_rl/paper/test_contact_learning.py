import unittest

import numpy as np

from .contact_learning import comparable, cutoff, matrix, metrics, observations


class ContactLearningTest(unittest.TestCase):
    def make_frames(self):
        stamps = np.array([0, 300_000_000, 500_000_000, 740_000_000, 1_000_000_000])
        return dict(rgb=np.ones((5, 36, 48, 3), dtype=np.uint8)*127,
                    depth_m=np.full((5, 36, 48), .2, dtype=np.float32),
                    camera_ns=np.stack([stamps, stamps], axis=1), joint_at_frame_ns=stamps,
                    joints_at_frame=np.full((5, 8), .0040, dtype=np.float32))

    def test_observations_invariant_to_outcome_frames(self):
        frames = self.make_frames()
        clean, _ = observations(frames, 0)
        frames["rgb"][4] = 0
        frames["depth_m"][4] = 0
        frames["joints_at_frame"][4] = 0
        new, _ = observations(frames, 0)
        np.testing.assert_array_equal(clean, new)

    def test_rejects_future_joint_or_late_camera_frame(self):
        a = self.make_frames()
        a["joint_at_frame_ns"] = a["joint_at_frame_ns"].copy()
        a["joint_at_frame_ns"][3] += 1
        with self.assertRaises(ValueError):
            observations(a, 0)
        b = self.make_frames()
        b["camera_ns"][3] = 870_000_000
        with self.assertRaises(ValueError):
            observations(b, 0)

    def test_scramble_preserves_current_and_set_of_causal_history(self):
        signal = np.arange(12).reshape(4, 3).astype(np.float32)
        case = dict(id="station:1", features=signal)
        original = matrix([case], "ordered", 204, "features")[0].reshape(4, 3)
        snapshot = matrix([case], "snapshot", 204, "features")[0].reshape(4, 3)
        control = matrix([case], "shuffled", 204, "features")[0].reshape(4, 3)
        np.testing.assert_array_equal(original[0], snapshot[0])
        np.testing.assert_array_equal(original[0], control[0])
        self.assertEqual(sorted(original[1:].tolist()), sorted(control[1:].tolist()))
        self.assertFalse(np.array_equal(original, control))
        self.assertFalse(np.any(snapshot[1:]))

    def test_rank_only_same_station_and_reject_equal_calibration_negative(self):
        cases = [dict(id=str(i), tree=10+i//2, station=station, wanted=w,
                      label=("bilateral" if w else "partial"))
                 for i, (station, w) in enumerate((("a", 1), ("a", 0), ("b", 1), ("b", 0)))]
        values = [.9, .8, .6, .4]
        self.assertEqual(comparable(cases), [(0, 1), (2, 3)])
        result = metrics(cases, values, cutoff(cases, values, .5))
        self.assertEqual((result["within_station_accuracy"], result["authorize_positive"], result["authorize_negative"]),
                         (1., 1, 0))


if __name__ == "__main__":
    unittest.main()
