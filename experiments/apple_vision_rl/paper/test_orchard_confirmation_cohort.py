import unittest

from .orchard_confirmation_cohort import ROLES, STRATA, nominate


class CohortTests(unittest.TestCase):
    def test_case_order_balances_first_role_and_is_independent_of_input_order(self):
        source = [dict(tree=30_000+i,sites=[f"a{i}",f"b{i}",f"c{i}"]) for i in range(12)]
        rows = nominate(source,548191)
        self.assertEqual(nominate(source[::-1],548191),rows)
        first = [r["role_order"][0][0] for r in rows]
        self.assertEqual([first.count(role) for role in ROLES],[3]*4)
        self.assertTrue(all(set(r["strata"])==set(STRATA) and
                            r["role_order"][0][::-1]==r["role_order"][1] for r in rows))
        self.assertTrue(all(r["target"] not in r["other_fruits"] for r in rows))
