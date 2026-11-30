import unittest
from unittest.mock import patch

from .orchard_native_contact_boundary import LIVE, MENU_M, SCREEN_MM, hold, predicted_pair, replay_arrival


class NativeBoundaryTests(unittest.TestCase):
    def test_settings_are_not_admitted_without_two_supported_optical_predictions(self):
        decision = dict(frames=[], nominal=[], base=[])
        cfg = dict(trim_menu_m=[-.00018, .00018])
        one = dict(surface_mm=.12, cylinder_mm=-.06)
        two = dict(surface_mm=-.30, cylinder_mm=-.48)

        def ranked(p, *_):
            self.assertEqual(tuple(p["trim_menu_m"]), MENU_M)
            return [dict(features=one), dict(features=two)], 0

        with patch.object(LIVE, "rank", ranked):
            self.assertEqual(predicted_pair(cfg, decision, None, None)["optical_mm"], [.12, -.30])
            two["surface_mm"] = -SCREEN_MM - 1e-5
            with self.assertRaises(ValueError):
                predicted_pair(cfg, decision, None, None)
        self.assertEqual(cfg["trim_menu_m"], [-.00018, .00018])

    def test_real_stop_certificate_uses_original_speed_and_duration(self):
        pose = [1., 2., 0., 0., 0., 0., 1.]
        raw = [dict(sim_time_sec=i / 10, pose=pose, measured_twist=[.011, 0.], permitted=False,
                    drive_command=[0., 0.]) for i in range(11)]
        stop = dict(first_s=0., last_s=1., start_pose=pose, end_pose=pose)
        metrics = hold.trial.settled(raw, stop)
        native = dict(interval=stop, evidence=metrics)
        rest = dict(start_of_wait_s=0., wait_s=1., evidence=metrics)
        replay_arrival(native, rest, raw)
        raw[4]["measured_twist"] = [.0121, 0.]
        with self.assertRaises(ValueError):
            replay_arrival(native, rest, raw)
        raw[4]["measured_twist"] = [.011, 0.]
        with self.assertRaises(ValueError):
            replay_arrival(native | dict(interval=stop | dict(first_s=.1)), rest, raw)


if __name__ == "__main__":
    unittest.main()
