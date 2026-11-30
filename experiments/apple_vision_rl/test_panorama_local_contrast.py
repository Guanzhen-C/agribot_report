"""Guards for the offline position-free visual experiment."""

import unittest

import numpy as np
import torch

from .fit_panorama_local_contrast import LocalContactMap, metrics, translate


class LocalContactMapTests(unittest.TestCase):
    def test_translate_moves_observations_and_labels_without_wrapping(self):
        source = np.zeros((3,256,256),dtype=np.uint8)
        source[:,85,80] = 42
        source[:,255,255] = 255
        view, point = translate(source,np.array([80.,85.],dtype=np.float32),24,16)
        self.assertEqual(point.tolist(),[104.,101.])
        self.assertTrue((view[:,101,104]==42).all())
        self.assertEqual(np.count_nonzero(view),3)

    def test_missing_pixels_are_excluded_and_appearance_scores_translate(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)
        model = LocalContactMap()
        source = torch.full((1,3,256,256),-1.)
        source[:,:,56:184,48:152] = torch.rand(1,3,128,104)
        other = torch.full_like(source,-1.)
        other[:,:,72:200,72:176] = source[:,:,56:184,48:152]
        score, shifted = model.heat(torch.cat((source,other)))
        self.assertEqual(score[0,0],-1.e4)
        self.assertTrue(torch.allclose(score[7:23,6:19],shifted[9:25,9:22]))
        model.objective(source,torch.tensor([[112.,111.]])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model.heat(torch.full_like(source,-1.))

    def test_metric_uses_whole_tree_medians(self):
        marks = np.array([[100.,100.],[100.,100.],[200.,200.]])
        report = metrics(marks + [[0,0],[0,0],[20,0]], marks, np.array([1,1,2]))
        self.assertEqual(report["tree_median_px"],10.)
        self.assertEqual(report["swap_wins"],3)


if __name__ == "__main__":
    unittest.main()
