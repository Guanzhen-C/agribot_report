"""Tests for auditing legacy demonstrations and matching fine-tuning exposure."""

import unittest

from task_vla_wire import Action
from .original_orchard_bulk_fit import execution_record, schedule


class StandardBulkFitTest(unittest.TestCase):
    def test_old_commands_alone_are_not_execution_evidence(self):
        labels = [Action.PREGRASP, Action.LEFT, Action.ADVANCE, Action.CLOSE]
        phases = ["selected", "pregrasp", "pregrasp", "at_stem"]
        events = [e for i,(a,phase) in enumerate(zip(labels,phases,strict=True)) for e in
                  (dict(event="task_policy_step",step=i,action=a.name,guard_state=phase,accepted=True),
                   dict(event="stem_contacts_confirmed" if a==Action.CLOSE else "motion_execution_completed"))]
        self.assertEqual(execution_record(events,labels),"legacy_physical_events")
        self.assertIsNone(execution_record(events[2:],labels))
        self.assertIsNone(execution_record(events[:-1],labels))
        self.assertIsNone(execution_record(events[:3]+events[4:],labels))
        self.assertIsNone(execution_record(events,labels[:-1]+[Action.ADVANCE]))
        self.assertIsNone(execution_record(events+[dict(event="task_action_executed",step=0,action="LEFT")],labels))

    def test_expanded_pool_changes_examples_not_the_action_budget(self):
        small = [dict(tree=42,actions=list(Action))]
        large = small+[dict(tree=24,actions=list(reversed(Action)))]
        single, expanded = list(schedule(small,7,32)),list(schedule(large,7,32))
        self.assertEqual([r["labels"] for r in single],[r["labels"] for r in expanded])
        self.assertEqual(expanded,list(schedule(large,7,32)))
        for item in expanded:
            self.assertEqual(item["labels"],[large[i]["actions"][j] for i,j in item["indices"]])
        with self.assertRaises(ValueError):
            list(schedule([dict(tree=42,actions=[Action.CLOSE])],7,32))
