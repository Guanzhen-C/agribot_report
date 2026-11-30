import unittest

from .contact_protocol import before_or_at, contact_label


class ContactProtocolTest(unittest.TestCase):
    model = "orchard_1"
    t0 = 32_040_000_000

    @classmethod
    def streams(cls, pattern, step_ms=20):
        output = [[], []]
        for i in range(2):
            for dt in range(1003, 1400, step_ms):
                selected = pattern(i, dt)
                pairs = [(cls.model+"::fruit::grasp_stem", f"finger{i}")] if selected else []
                output[i].append([cls.t0+dt*1_000_000, pairs])
        return output

    def test_persistent_bilateral(self):
        raw = self.streams(lambda side, dt: True)
        result = contact_label(raw, self.t0, self.model)
        self.assertEqual(result["label"], "bilateral")
        self.assertTrue(all(min(t["messages"]) >= 2 and t["bilateral"] for t in result["bins"]))

    def test_bilateral_early_then_lost(self):
        raw = self.streams(lambda side, dt: dt < 1300)
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "partial")

    def test_single_finger_is_not_confirmation(self):
        raw = self.streams(lambda side, dt: side == 1)
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "partial")

    def test_empty_requires_live_sensors(self):
        raw = self.streams(lambda side, dt: False)
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "empty")
        raw[0] = []
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "unknown")

    def test_non_stem_contact_is_not_bilateral(self):
        raw = self.streams(lambda side, dt: True)
        raw[0][6][1].append(("orchard_10::fruit::grasp_stem", "finger0"))
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "other_contact")

    def test_duplicate_source_stamp_is_not_a_valid_negative(self):
        raw = self.streams(lambda side, dt: False)
        raw[1][1][0] = raw[1][0][0]
        self.assertEqual(contact_label(raw, self.t0, self.model)["label"], "unknown")

    def test_joint_capture_is_causal(self):
        a, b = self.t0, self.t0+50_000_000
        self.assertEqual(before_or_at([(a, "before"), (b, "after")], b-1), (a, "before"))
        with self.assertRaises(ValueError):
            before_or_at([(b, "after")], b-1)
        with self.assertRaises(ValueError):
            before_or_at([(a, "stale")], a+115_000_000)


if __name__ == "__main__":
    unittest.main()
