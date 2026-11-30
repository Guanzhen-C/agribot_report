from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import orchard_radius_contact_figure as figure
from .joint_stations import save


class NativeContactFigureTest(unittest.TestCase):
    def test_figure_does_not_pair_estimates_with_another_closure(self):
        with TemporaryDirectory() as d:
            one, two = (Path(d) / n for n in ("contrast.json", "replay.json"))
            first = dict(id="thick_center", contact=True, radius_mm=1.95, action=0)
            second = dict(id="thin_edge", contact=False, radius_mm=1.65, action=1)
            save(one, dict(schema=figure.experiment.SCHEMA, rows=[first, second]))
            aligned = [r | dict(scores={"paired_reliability": .72}, moved=True) for r in (second, first)]
            save(two, dict(schema=figure.transfer.SCHEMA, rows=aligned, inputs=figure.fingerprints([one])))
            self.assertEqual(["thin_edge", "thick_center"], [r["id"] for r in figure.checked_rows(one, two)])
            bad = Path(d) / "other_actions.json"
            save(bad, dict(schema=figure.transfer.SCHEMA, rows=[aligned[0] | dict(action=0), aligned[1]],
                           inputs=figure.fingerprints([one])))
            with self.assertRaisesRegex(ValueError, "different action"):
                figure.checked_rows(one, bad)
