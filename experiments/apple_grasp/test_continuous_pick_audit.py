import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from continuous_pick_audit import command_timing, image_contains_stem


class ContinuousPickAuditTest(unittest.TestCase):
    def test_idle_excludes_time_already_scheduled_for_motion(self):
        commands = [(1., 3.5), (4.2, 1.2), (6., 2.), (12., 1.)]
        with TemporaryDirectory() as root:
            path = Path(root) / "commands.jsonl"
            with path.open("w") as stream:
                for time, duration in commands:
                    print(json.dumps(dict(sim_time_ns=round(time * 1e9), delays_sec=[duration, 0.])), file=stream)
            self.assertEqual(command_timing(path, 5.5), dict(max_pause_s=4., max_after_detach_s=4.))

    def test_brown_stem_is_distinct_from_green_soft_pad_and_red_apple(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "wrist.png"
            frame = Image.new("RGB", (40, 40), (20, 52, 44))
            frame.paste((85, 19, 15), (0, 21, 40, 40))
            frame.paste((46, 33, 17), (18, 10, 20, 33))
            frame.save(path)
            self.assertTrue(image_contains_stem(path, 19, 20))
            self.assertFalse(image_contains_stem(path, 11, 14))
            self.assertFalse(image_contains_stem(path, 11, 28))
