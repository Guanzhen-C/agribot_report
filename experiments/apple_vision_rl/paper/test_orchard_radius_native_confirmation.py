import unittest
from unittest.mock import patch

import numpy as np

from . import orchard_live_radius_rank as live
from . import orchard_radius_adaptive_rest as stop
from . import orchard_radius_confirmation_arrivals as arrivals
from . import orchard_radius_confirmation_sites as enrollment
from . import orchard_radius_frozen_rankers as model
from . import orchard_radius_route_review as review


class RadiusNativeConfirmationTests(unittest.TestCase):
    def test_enrollment_never_uses_training_tree_or_map_veto(self):
        def row(tag, tree, risk, vetoes=()):
            return dict(park_id=tag, tree=tree, layout="open_v", terrain_demand_rad=risk, route_vetoes=vetoes)

        candidates = [row("a", 40, .03), row("b", 41, .03), row("c", 42, .2), row("d", 43, .03, ("escape",))]
        proof = {r["park_id"]: dict(parks={r["park_id"]: dict(vision_by_arrival=[.1, .9])}) for r in candidates}
        good = enrollment.admissions(candidates, proof, "open_v", {40})
        self.assertEqual([r["park_id"] for r in good], ["b"])

    def test_nominal_joint_is_only_a_passive_drive_screen(self):
        rows = [dict(id=i, evidence=dict(nominal_joint=present)) for i, present in enumerate((False, True, False))]
        self.assertEqual(arrivals.eligible(dict(rows=rows)), [rows[1]])

    def test_unregularized_choice_removes_only_radius_prior(self):
        nominal = dict(radius_mm=1.8, loss=.012)
        recovered = dict(radius_mm=1.6, loss=.015)
        profile = dict(selected=nominal, options={"1.8": nominal, "1.6": recovered})
        self.assertIs(model.selected_radius(profile, model.earlier.VISUAL), nominal)
        self.assertIs(model.selected_radius(profile, model.UNBIASED), recovered)

    def test_alternative_forward_arc_preserves_rear_axle_destination(self):
        park = [3.9, 2.1, .44]
        for k in (-.11, 0., .15):
            start = review.arc(park, k, -1.45)
            reply = dict(path=[start, park], arc_length_m=1.45, curvature_m_inv=k)
            np.testing.assert_allclose(review.path_model(reply, .67).goal, park, rtol=0, atol=1e-10)

    def test_two_early_views_are_required_for_both_competing_moves(self):
        mode = model.envelope.PAIRED
        self.assertIsNone(live.choice([dict(scores={mode: .99}), dict(features=None)], mode))
        self.assertIsNone(live.choice([dict(scores={mode: .5}), dict(scores={mode: .5})], mode))
        self.assertEqual(live.choice([dict(scores={mode: .4}), dict(scores={mode: .7})], mode), 1)

    def test_registered_radius_is_not_used_in_live_score(self):
        r = live.ranker(None, {a: (0., .08) for a in (model.earlier.VISUAL, model.UNBIASED)})
        p = dict(case=dict(selector=model.envelope.PAIRED), bias_m=0., trim_menu_m=[-.00004, .00052])
        obs = dict(cylinder_mm=.1, pad_mm=0.)
        heads = lambda samples, fit: [{k: .5 for k in (model.envelope.FIXED, *model.MODES)} for _ in samples]
        with (patch.object(live, "descriptor", return_value=(obs, dict(selected=None, options={}))),
              patch.object(model, "learned_scores", heads)):
            left = r(p | dict(radius_mm=1.65), [], [0., 0., 0., 0., 0., 0., 1.], None, None, None)
            right = r(p | dict(radius_mm=1.95), [], [0., 0., 0., 0., 0., 0., 1.], None, None, None)
        self.assertEqual(left, right)

    def test_bounded_rest_changes_only_pickup_arrival_and_keeps_independent_evidence(self):
        class Mission:
            def __init__(self):
                self.report = dict(events=[])

            def event(self, name, **fields):
                self.report["events"].append(dict(event=name, **fields))

        before, after = [1., 2., 0.], [1., 2.002, 0.]
        proof = dict(passed=True, zero_drive=True, drift_m=.002)
        window = dict(first_s=1., last_s=2., start_pose=before, end_pose=after)
        session = Mission()

        verifier = stop.observed_rest(lambda *_, **__: before)

        def check(mission, target, pose):
            self.assertEqual(pose, before)
            mission.event("adaptive_station_rest", evidence=proof)
            return window

        with patch.object(stop.hold, "rest", side_effect=check) as waiter:
            self.assertEqual(verifier(session, "mobile_with_cargo", before, []), before)
            waiter.assert_not_called()
            self.assertEqual(verifier(session, stop.hold.trial.PHASE, before, []), after)
        self.assertEqual(session.report["events"][-1]["evidence"], proof)
