"""The offline intervention changes only the panorama centre and has a matched control."""

import unittest

import torch

from .probe_native_panorama_causal_influence import intervened


class InterventionTests(unittest.TestCase):
    def test_preserves_all_non_location_channels(self):
        original = torch.tensor([[.1,-.1,.014,.04,.08],[-.1,.1,.033,.02,.11]])
        correct = intervened(original,[128.,128.],1)
        opposite = intervened(original,[128.,128.],-1)
        self.assertTrue(torch.equal(correct[:,:2],torch.zeros_like(correct[:,:2])))
        self.assertTrue(torch.equal(original[:,2:],correct[:,2:]))
        self.assertTrue(torch.equal(original[:,2:],opposite[:,2:]))
        self.assertTrue(torch.equal(correct[:,:2]-original[:,:2],original[:,:2]-opposite[:,:2]))

    def test_rejects_invalid_opposite_control(self):
        with self.assertRaises(ValueError):
            intervened(torch.tensor([[.95,.8,.014,.04,.08]]),[128.,128.],-1)


if __name__ == "__main__":
    unittest.main()
