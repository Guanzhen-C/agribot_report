from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import orchard_routed_mobile_transfer as transfer
from .joint_stations import save
from .orchard_depth_edge_control import digest
from .orchard_guarded_handoff import ACTION_SOURCE
from .orchard_mobile_transfer_verification import distinguish


class RoutedTransferTests(unittest.TestCase):
    def test_matched_roster_is_complete_and_order_is_reversed(self):
        observed = transfer.schedule()
        self.assertEqual(len(set(observed)), 6)
        self.assertEqual([r[1] for r in observed if r[0] == transfer.PARKS[0]], list(transfer.ARMS))
        self.assertEqual([r[1] for r in observed if r[0] == transfer.PARKS[1]], list(reversed(transfer.ARMS)))

    def test_transfer_phases_cannot_use_the_close_expert(self):
        for arm in transfer.ARMS:
            for phase in ("unselected", "selected", "pregrasp", "contact", "attached", "clear",
                          "over_tray", "deposited", "stowed"):
                self.assertEqual(transfer.model_for({"policy_arm": arm}, phase), "adapter")
        self.assertEqual(transfer.model_for({"policy_arm": "phase_learned"}, "at_stem"), "close_adapter")
        self.assertEqual(transfer.model_for({"policy_arm": "edge_learned"}, "at_stem"), "adapter")

    def test_exact_native_input_is_needed_to_audit_the_model(self):
        images = np.zeros((3, 3, 32, 32), dtype=np.uint8)
        images[1, 0, 10:12, 0:3] = 127
        state = np.arange(30, dtype=np.float32)
        state[26:28] = [-6.5, .15]
        opts = dict(policy_arm="phase_learned", adapter="old", close_adapter="new",
                    inputs={"old": "a", "new": "b"})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            folder = p / "whole_task"
            folder.mkdir()
            path = folder / "step.npz"
            for phase, key in (("at_stem", "close_adapter"), ("contact", "adapter")):
                coded, proof = transfer.features(key, images, state)
                self.assertEqual(coded[26:28].tolist(), state[26:28].tolist() if key == "close_adapter" else [0., 0.])
                np.savez(path, views=images, state=coded)
                sha = opts["inputs"][opts[key]]
                record = proof | dict(encoded_sha256=digest(images, coded), adapter=sha, phase=phase, step=4)
                event = dict(guard_state=phase, active_adapter_sha256=sha, active_adapter_role=key, step=4,
                             action="CLOSE" if phase == "at_stem" else "DETACH", accepted=False, margin=.08,
                             model_input=str(path.relative_to(p)))
                actual, trace = transfer.check_input(opts, event, p, [record])
                self.assertEqual(actual, path)
                self.assertFalse(trace["accepted"])
                with self.assertRaises(ValueError):
                    transfer.check_input(opts, event, p, [record | dict(encoded_sha256="altered")])
                with self.assertRaises(ValueError):
                    transfer.check_input(opts, event | dict(active_adapter_sha256="wrong"), p, [record])

    def test_displacement_is_not_custody_of_the_selected_fruit(self):
        phases = [dict(action=a, accepted=True, margin=.91) for a in transfer.REQUIRED_ACTIONS]
        events = [dict(event="task_action_executed", action="FINISH", sim_time=40)]
        binding = dict(site="fruit_5", model="a")
        cargo = dict(model="a", inside=True, sim_time=59, center_in_tray_frame=[0, 0, .25])
        row = dict(job=dict(site="fruit_5"), mobile=dict(binding=binding, cargo=cargo,
                   bilateral=[16, 14], egress=dict(travel_m=1.65)))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "whole_task").mkdir()
            (p / "whole_task/cylinder_center.jsonl").touch()
            accepted = transfer.custody(row, events, phases, p)
            self.assertEqual(accepted["loaded_travel_m"], 1.65)
            cargo["model"] = "b"
            with self.assertRaises(ValueError):
                transfer.custody(row, events, phases, p)
            cargo["model"] = "a"
            cargo["sim_time"] = 39
            with self.assertRaises(ValueError):
                transfer.custody(row, events, phases, p)

    def test_auditor_preserves_original_vote_and_denies_close_authority(self):
        event = dict(guard_state="pregrasp", step=4, model="apple", policy="CanonicalDepthGuard",
                     action_source=ACTION_SOURCE, action="ADVANCE", accepted=True, original_action="CLOSE",
                     original_margin=.42, original_model_input="whole_task/step_04.npz")
        permit = dict(event="guarded_handoff_permit", step=4, model="apple", contact_authority=False)
        trigger = dict(event="guarded_handoff_trigger", step=4, model="apple", original_action="CLOSE",
                       raw_vla=dict(policy="SmolVLA", margin=.42, accepted=True, model_input="whole_task/step_04.npz"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            save(p / "harvest.json", dict(events=[permit, trigger]))
            check = distinguish(lambda _params, raw, folder, _journal: (folder / raw["model_input"], raw))
            path, result = check({}, event, p, [])
            self.assertEqual(path, p / "whole_task/step_04.npz")
            self.assertEqual(result["original_vla_vote"]["action"], "CLOSE")
            self.assertEqual(result["original_vla_vote"]["margin"], .42)
            self.assertEqual(result["action"], "ADVANCE")
            self.assertIsNone(result["adapter"])
            for falsified in (dict(action="CLOSE"), dict(original_margin=.43), dict(active_adapter_sha256="fake")):
                with self.assertRaises(ValueError):
                    check({}, event | falsified, p, [])
