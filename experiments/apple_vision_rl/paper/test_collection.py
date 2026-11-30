import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..orchard_data import PAPER_OVERVIEW_POSE
from .catalog import near_pose, projection
from .collect import EVIDENCE, make_splits, save, verified_episode


class OrchardCollectionTest(unittest.TestCase):
    def test_fixed_camera_projection_matches_optical_axis(self):
        x, y, z, _, pitch, yaw = PAPER_OVERVIEW_POSE
        site = dict(socket_pose=[x+math.cos(pitch)*math.cos(yaw), y+math.cos(pitch)*math.sin(yaw),
                                z-math.sin(pitch)+.032, 0, 0, 0])
        np.testing.assert_allclose(projection(site, [0, 0, 0], 0), [320, 240])

    def test_pose_comparison_wraps_yaw(self):
        self.assertTrue(near_pose([0, 0, math.pi-.02], [.01, .03, -math.pi+.02]))
        self.assertFalse(near_pose([0, 0, 0], [.15, 0, 0]))
        self.assertFalse(near_pose([0, 0, 0], [0, 0, .3]))

    def test_exports_only_paired_training_data_and_novel_stations(self):
        match = dict(park=[.02, 0, 0], context="a2")
        novel = dict(park=[.18, 0, 0], context="a2")
        sites = [dict(site="a", tree=1, split="train", candidates=[match, novel]),
                 dict(site="a2", tree=1, split="train", candidates=[]),
                 dict(site="val", tree=2, split="validation", candidates=[]),
                 dict(site="test", tree=3, split="test_unseen_tree", candidates=[])]

        def finish(site, mode="paired"):
            return dict(status="accepted", attempts=[dict(status="accepted", mode=mode,
                        data=f"{site}.npz", actual_base_in_world=[0, 0, 0, 0, 0, 0, 1])])

        result = make_splits(dict(sites=sites), {"a": finish("a"), "a2": finish("a2", "single_site_teacher"),
                                                "val": finish("val"), "test": finish("test")})
        self.assertEqual(result["train"], ["a.npz"])
        self.assertEqual(result["validation"], ["val.npz"])
        self.assertEqual(result["test_unseen_tree"], [dict(site="test", tree=3, candidate=None)])
        self.assertEqual(result["test_unseen_pose"][0]["candidate"], novel)

    def test_capture_requires_ordered_evidence_and_raw_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = "harvest_apple_8"
            site = "background_132"
            base = [1, 2, 0, 0, 0, 0, 1]
            save(root / "mission.json", dict(status="demonstration_captured", harvested=[model],
                                            manifest=dict(paper_target_site=site, paper_context_site="background_133")))
            events = [dict(event="paper_parking_observed", base_in_world=base)]
            for event in EVIDENCE:
                events.append(dict(event=event, model=model, site=site, scripted_demonstration=True))
            events.extend([dict(event="task_policy_step", step=0, action="FINISH",
                                policy="MoveIt demonstration", accepted=True),
                           dict(event="task_action_executed", step=0, action="FINISH")])
            save(root / "harvest.json", dict(harvested=[model], events=events))
            raw = root / "whole_task/raw"
            raw.mkdir(parents=True)
            np.savez(raw.parent / "demonstration.npz", views=[1], state=[1], actions=[12], selected_site=site)
            with self.assertRaisesRegex(RuntimeError, "lack synchronized raw frames"):
                verified_episode(root, site, 0)
            np.savez(raw / "step_00.npz", wrist_rgb=[1])
            self.assertEqual(verified_episode(root, site, 0)["actual_base_in_world"], base)
            with self.assertRaisesRegex(RuntimeError, "disagrees with the catalogue target"):
                verified_episode(root, "background_1", 0)
            events[2], events[3] = events[3], events[2]
            save(root / "harvest.json", dict(harvested=[model], events=events))
            with self.assertRaisesRegex(RuntimeError, "lacks ordered evidence"):
                verified_episode(root, site, 0)


if __name__ == "__main__":
    unittest.main()
