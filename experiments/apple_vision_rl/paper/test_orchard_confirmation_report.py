import unittest

from .orchard_confirmation_report import POLICIES, SCHEMA, aggregate, join, observation


def case(park, policy, tree):
    return dict(id=f"{park}_{policy}", park_id=park, policy=policy, tree=tree, layout="open_v", site=f"fruit_{tree}")


def observed(row, loaded=False):
    contact = True if loaded else None
    return row | dict(full=loaded, loaded=loaded, contact=contact, native_ramp=loaded,
        run="/tmp/run", stage="loaded_custody" if loaded else "before_terminal_route", error=None,
        decision_stage="same_fruit_loaded" if loaded else "arrived_no_pregrasp",
        decision=dict(choice=0, candidates=[dict(trim_m=.00018)]) if loaded else None,
        mobility=dict(rest=dict(evidence=dict(passed=loaded)), complete=loaded,
                      mobile_with_cargo=dict(travel_m=1.6) if loaded else None))


class ConfirmationReportTest(unittest.TestCase):
    def ledger(self):
        parks = {p: dict(tree=t, layout="open_v", site=f"fruit_{t}", admission=a) for p, t, a in (
            ("a0", 1, "scheduled"), ("a1", 1, "scheduled"), ("b0", 2, "scheduled"),
            ("c0", 3, "rejected_by_qualification"))}
        cases = [case(p, method, r["tree"]) for p, r in parks.items() if r["admission"] == "scheduled"
                 for method in POLICIES]
        r = dict(schema=SCHEMA, parks=parks, cases=cases, methods=POLICIES)
        a = dict(schema=SCHEMA, parks=parks, pending=[], rows=[
            observed(c, c["tree"] == 1 and c["policy"] == POLICIES[0]) for c in cases])
        return r, a

    def test_pairs_weight_trees_instead_of_parks(self):
        r, a = self.ledger()
        summary = aggregate(r["parks"], join(r, a))
        contrast = summary["contrasts"][POLICIES[1]]
        self.assertEqual(contrast["mean_paired_tree_difference"], .5)
        self.assertEqual(contrast["leave_one_tree_out_range"], [0., 1.])
        self.assertEqual(contrast["park_counts"], {"1": 2, "0": 1})
        self.assertEqual(summary["layouts"]["open_v"]["nominated_parks"], 4)

    def test_pending_is_neither_a_failure_nor_a_complete_block(self):
        r, a = self.ledger()
        a["pending"].append(r["cases"][-1])
        a["rows"].pop()
        summary = aggregate(r["parks"], join(r, a))
        self.assertEqual(summary["full_blocks"], 2)
        row = summary["outcomes"]["b0"][POLICIES[-1]]
        self.assertIsNone(row["full"])
        self.assertIsNone(row["contact"])

    def test_missing_or_reassigned_attempt_rejected(self):
        r, a = self.ledger()
        a["rows"][0]["policy"] = POLICIES[1]
        with self.assertRaisesRegex(ValueError, "reassigned"):
            join(r, a)
        r, a = self.ledger()
        a["rows"].pop()
        with self.assertRaisesRegex(ValueError, "remain in the ledger"):
            join(r, a)

    def test_no_close_is_not_contact_miss(self):
        row = observed(case("a0", POLICIES[0], 1))
        self.assertIsNone(observation(row)["contact"])
        with self.assertRaisesRegex(ValueError, "native contact"):
            observation(row | dict(contact=False))

    def test_no_retention_cannot_be_whole_task_success(self):
        row = observed(case("a0", POLICIES[0], 1), loaded=True)
        self.assertEqual(observation(row)["stage"], "loaded")
        with self.assertRaisesRegex(ValueError, "payload evidence"):
            observation(row | dict(mobility=None))
