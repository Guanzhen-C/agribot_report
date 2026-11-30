"""Do not train a visibility negative on ordinary in-frame uncertainty."""

import unittest

import numpy as np

from .build_measured_panorama_parallax import relation


class OpticalEvidenceTests(unittest.TestCase):
    def test_black_or_uncorroborated_in_frame_is_unresolved(self):
        panorama = np.zeros((3,256,256),dtype=np.uint8)
        self.assertEqual(relation([120,130],True,panorama),"appearance_unresolved")
        panorama[:,125:135,115:125] = np.array([90,20,16],dtype=np.uint8)[:,None,None]
        self.assertEqual(relation([120,130],False,panorama),"appearance_unresolved")
        self.assertEqual(relation([120,130],True,panorama),"target_supported")

    def test_requires_margin_for_actual_off_canvas_label(self):
        panorama = np.zeros((3,256,256),dtype=np.uint8)
        self.assertEqual(relation([-1,130],False,panorama),"appearance_unresolved")
        self.assertEqual(relation([-9,130],False,panorama),"target_outside_panorama")


if __name__ == "__main__":
    unittest.main()
