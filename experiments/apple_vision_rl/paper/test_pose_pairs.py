import json
from pathlib import Path
import tempfile
import unittest

import torch

from task_vla_wire import ANNOTATED_INSTRUCTION, Action
from .pose_pairs import cohort_observations, flow_consistency, step_pairs


class PosePairsTest(unittest.TestCase):
    def test_pairing_keeps_physical_actions_and_excludes_steering_and_duplicate_poses(self):
        paths = [Path(f"demo_{i}.npz").resolve() for i in range(4)]
        capture = {path: dict(id=str(i), site="apple" if i < 3 else "other", split="train", park=park)
                   for i, (path, park) in enumerate(zip(paths, [(0., 0., 3.13), (.002, .002, -3.13),
                                                                 (.055, 0., 3.13), (.1, .1, 0.)], strict=True))}
        actions = [Action.PREGRASP, Action.RIGHT, Action.ADVANCE, Action.CLOSE]
        examples = [(path, (None, None, actions, [ANNOTATED_INSTRUCTION]*len(actions))) for path in paths]
        pairs, comparisons = step_pairs(examples, capture)
        self.assertEqual(pairs, [[(2, 10), (0, 8), (3, 11), (6, 10), (4, 8), (7, 11)]])
        self.assertEqual(len(comparisons), 2)
        self.assertTrue(all("RIGHT" not in row["actions"] for row in comparisons))

    def test_a_held_out_capture_cannot_be_supplied_as_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"paired_records").mkdir()
            experiment = root/"episodes/apple/pose"
            path = experiment/"whole_task/demonstration.npz"
            job = dict(id="apple_cross", site="apple", split="validation")
            protocol = dict(schema="orchard-paired-parking-episodes-v1", jobs=[job])
            (root/"paired_protocol.json").write_text(json.dumps(protocol))
            result = dict(status="accepted", data=str(path), episode=str(experiment),
                          actual_base_in_world=[0, 0, .05, 0, 0, 0, 1])
            (root/"paired_records/apple_cross.json").write_text(json.dumps(dict(job=job, result=result)))
            self.assertEqual(cohort_observations(root, [], [path])[path]["park"], (0., 0., 0.))
            with self.assertRaisesRegex(ValueError, "wrong fold"):
                cohort_observations(root, [path], [])

    def test_flow_consistency_uses_only_shared_rows_and_action_dimensions(self):
        outputs = torch.zeros(3, 1, 5, requires_grad=True)
        with torch.no_grad():
            outputs[0, 0, 0] = .5
            outputs[1, 0, 4] = 9.
            outputs[2, 0, :] = 7.
        loss = flow_consistency(outputs, torch.tensor([.8, .8, .3]), 3)
        self.assertAlmostEqual(loss.item(), (.4-.25/2)/3, places=6)
        loss.backward()
        self.assertGreater(outputs.grad[0, 0, 0].item(), 0.)
        self.assertLess(outputs.grad[1, 0, 0].item(), 0.)
        self.assertEqual(outputs.grad[1, 0, 4].item(), 0.)
        self.assertFalse(torch.any(outputs.grad[2]))


if __name__ == "__main__":
    unittest.main()
