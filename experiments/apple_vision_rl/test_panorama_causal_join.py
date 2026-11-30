import unittest

from .build_orchard_panorama import joined


class PanoramaCausalJoinTest(unittest.TestCase):
    def setUp(self):
        self.t = 1_000_000_000
        self.main = dict(wrist_ns=self.t-5, overview_ns=self.t-6)
        self.side = dict(t_ns=self.t,frames={k:f"{self.t}_{k}.jpg" for k in ("left","right")},
                         stamps_ns={"wrist":self.t-5,"wide":self.t-6,
                                    "left":self.t-7,"right":self.t-8})

    def test_same_causal_packet_can_enter_training(self):
        self.assertEqual(joined(self.main,self.side,self.t),self.side["frames"])

    def test_misaligned_future_and_old_frames_are_rejected(self):
        self.assertIsNone(joined(self.main|{"wrist_ns":self.t-6},self.side,self.t))
        for bad in (self.t+1,self.t-100_000_000,self.t-70_000_000):
            with self.subTest(bad=bad):
                other = self.side|{"stamps_ns":self.side["stamps_ns"]|{"right":bad}}
                self.assertIsNone(joined(self.main,other,self.t))

    def test_cannot_relabel_an_unrelated_image(self):
        self.side["frames"]["left"] = "another_left.jpg"
        with self.assertRaises(ValueError):
            joined(self.main,self.side,self.t)


if __name__=="__main__":
    unittest.main()
