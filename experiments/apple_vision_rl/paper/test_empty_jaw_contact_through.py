import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .collect_actual_empty_jaw_recovery import contact_through


class ContactBufferTests(unittest.TestCase):
    def test_buffered_tail_is_not_equated_with_absent_contact(self):
        with TemporaryDirectory() as root:
            p = Path(root)/"contact.jsonl"
            p.write_text('{"sim_s": 1.0')
            seen = []

            def buffered():
                seen.append(1)
                p.write_text("".join(json.dumps(dict(sim_s=t,contacts=c))+"\n" for t,c in (
                    (1.,[]),(1.02,[["car::manipulator_finger1::x","harvest_apple_8::stem",1]]),(1.06,[]))))

            self.assertEqual(contact_through(p,1_030_000_000,buffered),1_020_000_000)
            self.assertEqual(seen,[1])

    def test_timeout_refuses_to_infer_a_contact_free_state(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError,"cover"):
                contact_through(Path(root)/"missing",1_000_000_000,lambda:None,timeout=.001)
