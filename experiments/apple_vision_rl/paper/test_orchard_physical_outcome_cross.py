from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from . import orchard_physical_outcome_cross as study
from . import orchard_physical_outcome_audit as evidence
from .orchard_physical_outcome_reissue import checked_map
from .joint_stations import save


POSE = [0., 0., 0., 0., 0., 0., 1.]


class PhysicalOutcomesTests(unittest.TestCase):
    def test_complete_cross_and_counterbalanced_first_choices(self):
        rows = list(study.schedule())
        self.assertEqual(set(rows), {(tree, shape, action) for tree in study.TREES
                                     for shape in study.ROLES for action in study.ROLES})
        for tree in study.TREES:
            first, second = [r for r in rows if r[0] == tree][::2]
            self.assertNotEqual(first[1], second[1])
            self.assertNotEqual(first[2], second[2])

    def test_manifest_flags_are_used_and_not_inferred_from_map(self):
        def source(*args):
            return {"declared_pose_free": {"start": True}}, ["contacts"]

        with tempfile.TemporaryDirectory() as scratch:
            scene = Path(scratch)
            (scene / "rdk").mkdir()
            path = scene / "rdk/mission.json"
            save(path, dict(can_required_for_motion=False, hpm6750_enabled=False))
            info, topics = checked_map(source)(None, SimpleNamespace(), scene)
            self.assertIs(info["can_required_for_motion"], False)
            self.assertIs(info["hpm6750_enabled"], False)
            self.assertEqual(topics, ["contacts"])
            another = scene / "different"
            (another / "rdk").mkdir(parents=True)
            save(another / "rdk/mission.json", dict(can_required_for_motion=True, hpm6750_enabled=False))
            with self.assertRaises(RuntimeError):
                checked_map(source)(None, SimpleNamespace(), another)

    def test_unmeasured_or_mismatched_paths_cannot_create_training_pairs(self):
        first = dict(tcp=POSE, base=POSE, features={key: [] for key in study.ROLES})
        common = dict(tree=329, fixture="aimed_plus", first=first, actual_side=True)
        a = common | dict(side="aimed_minus", optical=False, contact=None, tray=False, loaded=False)
        b = common | dict(side="aimed_plus", optical=True, contact=True, tray=True, loaded=True)
        pair, = evidence.contrasts([a, b])
        self.assertTrue(pair["matched"])
        self.assertIsNone(pair["labels"]["contact"])
        self.assertEqual(pair["labels"]["loaded"], [False, True])
        not_measured, = evidence.contrasts([a | dict(actual_side=False), b])
        self.assertFalse(not_measured["matched"])
        self.assertIsNone(not_measured["labels"]["loaded"])
        shifted = first | dict(base=[.012, *POSE[1:]])
        different_pose, = evidence.contrasts([a, b | dict(first=shifted)])
        self.assertFalse(different_pose["matched"])

    def test_menu_without_observed_frame_is_not_a_negative(self):
        row = dict(side="aimed_plus")
        with tempfile.TemporaryDirectory() as scratch:
            prep = dict(event="outcome_menu", admitted=["aimed_minus"], rejected={"aimed_plus": "collision path"})
            facts = evidence.frames(Path(scratch), [prep], row, {})
            self.assertEqual(facts["stage"], "assigned_action_unavailable")
            self.assertFalse(facts["actual_side"])
            self.assertIsNone(facts["optical"])
