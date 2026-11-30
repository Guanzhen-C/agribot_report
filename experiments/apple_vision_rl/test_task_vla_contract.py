import unittest
import xml.etree.ElementTree as ET

import numpy as np

from task_vla_wire import (Action, GripFeedback, RAW_STATE_DIM, RESEARCH_SCHEMA, STATE_DIM, STATE_DIMS,
                           VIEW_SHAPE, check_action, encode_feedback, mount_overview, task_views, visual_feedback)


class WholeTaskContractTest(unittest.TestCase):
    def test_overview_depth_is_opt_in_and_preserves_rgb_calibration(self):
        standard, experiment = ET.Element("link"), ET.Element("link")
        mount_overview(standard)
        mount_overview(experiment, depth=True)
        self.assertEqual(standard.find("sensor").get("type"), "camera")
        self.assertEqual(experiment.find("sensor").get("type"), "depth")
        for field in ("pose", "camera/horizontal_fov", "camera/image/width", "plugin/camera_name"):
            self.assertEqual(standard.findtext("sensor/"+field), experiment.findtext("sensor/"+field))
        self.assertEqual(experiment.findtext("sensor/plugin/max_depth"), "3.0")

    def test_selects_either_proposal_but_cannot_move_before_selection(self):
        check_action("unselected", Action.SELECT_LEFT)
        check_action("unselected", Action.SELECT_RIGHT)
        with self.assertRaisesRegex(RuntimeError, "PREGRASP.*unselected"):
            check_action("unselected", Action.PREGRASP)

    def test_needs_contact_and_tray_before_detach_and_release(self):
        with self.assertRaisesRegex(RuntimeError, "DETACH.*at_stem"):
            check_action("at_stem", Action.DETACH)
        with self.assertRaisesRegex(RuntimeError, "RELEASE.*clear"):
            check_action("clear", Action.RELEASE)
        with self.assertRaisesRegex(RuntimeError, "FINISH.*deposited"):
            check_action("deposited", Action.FINISH)
        check_action("contact", Action.DETACH)
        check_action("over_tray", Action.RELEASE)
        check_action("stowed", Action.FINISH)

    def test_observes_phases_without_visible_stem(self):
        wrist = np.full((480, 640, 3), 40, np.uint8)
        overview = np.full_like(wrist, 90)
        depth = np.full((480, 640), np.inf, np.float32)
        encoded = task_views(wrist, depth, overview)
        self.assertEqual(encoded.shape, VIEW_SHAPE)
        self.assertEqual(encoded.dtype, np.uint8)
        self.assertTrue(np.all(encoded[0] == 40))
        self.assertTrue(np.all(encoded[1] == 0))
        self.assertTrue(np.all(encoded[2] == 90))

    def test_grip_features_follow_completed_contact_and_measured_travel(self):
        raw = np.zeros(RAW_STATE_DIM, np.float32)
        state = GripFeedback()
        self.assertEqual(state.encode(raw)[-2:].tolist(), [0., 0.])
        state.completed(Action.ADVANCE)
        self.assertEqual(state.encode(raw)[-2:].tolist(), [0., 0.])
        state.completed(Action.CLOSE)
        self.assertEqual(state.encode(raw)[-2:].tolist(), [2., 0.])
        raw[2] = .10  # TCP coordinates are scaled by 2; measured travel is 50 mm.
        self.assertAlmostEqual(state.encode(raw)[-1], .5)
        state.completed(Action.RELEASE)
        self.assertEqual(state.encode(raw)[-2], 0.)

    def test_near_stem_feedback_does_not_use_the_broad_branch(self):
        images = np.zeros(VIEW_SHAPE, np.uint8)
        images[1, :, :100, :200] = 150
        images[1, :, 100:, 96:108] = 160
        kept, features = visual_feedback(images, np.zeros(STATE_DIM, np.float32))
        self.assertEqual(features.shape, (STATE_DIM+2,))
        self.assertLess(features[-2], 0.)
        self.assertGreater(features[-1], .8)
        self.assertEqual(np.count_nonzero(kept[1, :, :100]), 0)
        self.assertGreater(np.count_nonzero(images[1, :, :100]), 0)

    def test_research_feedback_changes_with_measured_posture_and_retreat(self):
        raw = np.zeros(RAW_STATE_DIM, np.float32)
        images = np.zeros(VIEW_SHAPE, np.uint8)
        stow = np.array([0., 0., 1.57, 0., 0., 0.])
        raw[8:20] = np.r_[np.sin(stow), np.cos(stow)]
        feedback = GripFeedback()
        _, at_stow = encode_feedback(raw, images, feedback, RESEARCH_SCHEMA)
        self.assertEqual(at_stow.shape, (STATE_DIMS[RESEARCH_SCHEMA],))
        self.assertAlmostEqual(at_stow[-2], 0., places=6)
        raw[8:20] = np.r_[np.sin(stow+.4), np.cos(stow+.4)]
        feedback.completed(Action.CLOSE)
        _, before_motion = encode_feedback(raw, images, feedback, RESEARCH_SCHEMA)
        self.assertGreater(before_motion[-2], 2.)
        self.assertEqual(before_motion[-1], 0.)
        raw[2] += .10
        _, after_motion = encode_feedback(raw, images, feedback, RESEARCH_SCHEMA)
        self.assertGreater(after_motion[-1], 1.5)


if __name__ == "__main__":
    unittest.main()
