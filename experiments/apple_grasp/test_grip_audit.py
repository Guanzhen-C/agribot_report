import json
from pathlib import Path
import tempfile
import unittest

from grip_audit import audit


class GripAuditTest(unittest.TestCase):
    def check_motion(self, measured, commanded=lambda _: .001):
        result = {
            "grip": {"sim_s": 1.},
            "grip_hold": {"established_sim_s": 1.2, "jaws_m": [.001, .001]},
            "detach": {"sim_s": 1.4},
            "release_command_sim_s": 2.,
            "detachment_attempts": [{"mode": "axial"}],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "grip_motion.jsonl"
            with path.open("w") as stream:
                for kind, read in (("measured", measured), ("command", commanded)):
                    for i in range(20):
                        row = dict(kind=kind, t_ns=1_000_000_000 + i * 50_000_000,
                                   jaws_m=[read(i), .001])
                        stream.write(json.dumps(row) + "\n")
            return audit(path, result)

    def test_allows_one_monotone_elastic_shift(self):
        receipt = self.check_motion(lambda i: .001 if i < 8 else .0013)
        self.assertAlmostEqual(receipt["max_step_m"], .0003)
        self.assertEqual(receipt["max_reversal_m"], 0.)

    def test_rejects_alternating_simulated_finger_recoil(self):
        with self.assertRaisesRegex(ValueError, "stability limits"):
            self.check_motion(lambda i: .001 + (i % 2) * .0003)

    def test_rejects_a_second_close_command(self):
        with self.assertRaisesRegex(ValueError, "command changed"):
            self.check_motion(lambda _: .001, lambda i: .0008 if i >= 10 else .001)


if __name__ == "__main__":
    unittest.main()
