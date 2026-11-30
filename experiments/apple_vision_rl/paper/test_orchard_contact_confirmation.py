"""Check that the confirmation roster preserves assignment and vetoes."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import orchard_contact_confirmation as study
from . import orchard_confirmation_spawn_reissue as spawn
from .orchard_confirmation_dynamics import passive_window


class ConfirmationTests(unittest.TestCase):
    def test_interleaves_layouts_and_uses_each_policy_once_per_park(self):
        accepted = {f"{layout}_{i}": dict(layout=layout, tree=i)
                    for i in range(3) for layout in study.LAYOUTS}
        ordered = list(study.plan_order(accepted))
        groups = [(p, tuple(method for _, method in methods))
                  for p, methods in itertools.groupby(ordered, key=lambda v: v[0])]
        self.assertEqual([p for p, _ in groups],
                         [f"{layout}_{i}" for i in range(3) for layout in study.LAYOUTS])
        self.assertEqual({combo for _, combo in groups}, set(itertools.permutations(study.live.POLICIES)))
        self.assertEqual(len(ordered), 18)

    def test_original_route_reserve_failure_cannot_pick_another_route(self):
        park = [2., 1., 0.]
        enter = dict(path=[[0., 1., 0.], park])
        exit_ = dict(path=[park, [4., 1., 0.]])
        assigned = dict(park=park, ingress=dict(selected=enter), egress=dict(selected=exit_))
        with (patch.object(study, "footprint_rectangle", return_value=None),
              patch.object(study, "blocked_segment", return_value=None),
              patch.object(study.tolerance.parking, "reserves",
                           side_effect=lambda _, __, path: {"margin": path is enter})):
            plans, failures = study.route(assigned, dict(footprint=[], padding_m=.04), None)
        self.assertEqual(failures, ["egress"])
        self.assertEqual(plans["egress"]["chosen"], exit_)

    def test_multiple_advance_votes_are_not_a_contact_failure(self):
        votes = [dict(event="pregrasp_advance_consensus") for _ in range(2)]
        row = dict(full=False, native_ramp=False, evidence=None)
        self.assertEqual(study.stage(row, votes), "native_advance_or_early_observation")
        self.assertEqual(study.stage(row | dict(native_ramp=True), votes), "closed_no_loaded_exit")

    def test_reissue_cannot_enroll_if_the_simulator_started(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = root / "trial"
            trial.mkdir()
            claim = dict(id="an-assignment")
            study.save(root / "exit.json", dict(code=1, job=claim, inputs={}))
            (root / "run.log").write_text(spawn.ERROR + "\n")
            (trial / "gazebo.log").touch()
            with patch.object(spawn, "geometry") as geom:
                self.assertIsNone(spawn.blocked_before_spawn(root, claim))
            geom.assert_not_called()

    def test_no_future_drive_in_zero_command_drift_window(self):
        def trace(t, enabled=False, command=(0., 0.)):
            return dict(sim_time_sec=t, permitted=enabled, drive_command=list(command))

        rows = [trace(1.0, True, (.1, 0.)), trace(1.1), trace(1.2),
                trace(1.3, True, (.1, 0.)), trace(1.4)]
        self.assertEqual(passive_window(rows, 1.06, 1.51), rows[1:3])
        self.assertEqual(passive_window(rows, 1., 1.51), rows[1:3])
        with self.assertRaises(ValueError):
            passive_window([trace(3.1), trace(3.4)], 3.0, 3.5)
