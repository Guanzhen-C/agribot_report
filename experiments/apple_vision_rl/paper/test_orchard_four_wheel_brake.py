import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from .orchard_four_wheel_audit import coast, motor_witness, paired
from .orchard_four_wheel_brake import FRONT_TORQUE_NM, mount


def trace(enabled):
    return [dict(sim_s=i*.025, front_brake=enabled and i>=40, enabled=enabled, motor_ok=True,
                 drive_seen=True, zero_cmd=i>=40, vx_cmd=.10 if i<40 else 0., received=i,
                 fmax_nm=[FRONT_TORQUE_NM if enabled and i>=40 else 0.]*2+[200.]*2,
                 target_radps=[0.]*4)
            for i in range(30, 73)]


class FourWheelBrakeTests(unittest.TestCase):
    def test_motor_witness_distinguishes_passive_and_braked_front_wheels(self):
        for enabled in (False, True):
            rec = motor_witness(trace(enabled), 1., enabled, FRONT_TORQUE_NM)
            self.assertIs(rec["applied"], enabled)
            self.assertAlmostEqual(rec["motor_delay_s"], 0.)

    def test_motor_witness_cannot_pass_if_front_brakes_engaged_while_driving(self):
        rows = trace(True)
        rows[0]["front_brake"] = True
        self.assertIsNone(motor_witness(rows, 1., True, FRONT_TORQUE_NM))

    def test_motor_witness_requires_applied_motor_state_and_fresh_receipts(self):
        rows = trace(True)
        rows[-3]["fmax_nm"][1] = 0.
        self.assertIsNone(motor_witness(rows, 1., True, FRONT_TORQUE_NM))
        rows = trace(True)[:-3]
        self.assertIsNone(motor_witness(rows, 1., True, FRONT_TORQUE_NM))

    def test_coast_does_not_count_rear_wheel_absence_as_lost_instrumentation(self):
        mission = {"events":[dict(event="registered_arc_brake", phase="mobile_to_pickup", source_stamp_sec=1.,
                                   twist=[.1, 0.], xy=[0., 0.]),
                             dict(event="mobile_leg_observed", phase="mobile_to_pickup",
                                  sim_time=2., actual_pose=[.05, 0., 0.])]}
        odom = [dict(sim_time_sec=t, drive_command=[0., 0.], permitted=False,
                     measured_twist=[vx, 0.], pose=[x, 0.])
                for t, vx, x in ((1.1, .09, .01), (1.9, .001, .05))]
        contacts = [dict(sim_ns=1_000_000_000+i*50_000_000, topic=f"/apple_rl/mobile_contact/{side}_wheel_link",
                         pairs=[["field::ground_collision", side]] if side!="rear_right" else [])
                    for i in range(16) for side in ("front_left", "front_right", "rear_left", "rear_right")]
        result = coast(mission, odom, trace(True), contacts, True, FRONT_TORQUE_NM)
        self.assertEqual(result["support"]["rear_right"], {"messages": 16, "ground": 0})
        self.assertTrue(math.isclose(result["coast_m"], .05))
        missed = [r for r in contacts if "right" not in r["topic"]]
        self.assertIsNone(coast(mission, odom, trace(True), missed, True, FRONT_TORQUE_NM))
        odom[0]["permitted"] = True
        self.assertIsNone(coast(mission, odom, trace(True), contacts, True, FRONT_TORQUE_NM))

    def test_paired_stop_rejects_different_speed_or_brake_location(self):
        rear = dict(profile="aimed_minus", stop=dict(entry_mps=.104, brake_pose=[3., 2.], coast_m=.160))
        four = dict(profile="aimed_minus", stop=dict(entry_mps=.103, brake_pose=[3.001, 2.], coast_m=.070))
        self.assertTrue(paired(rear, four)["comparable"])
        four["stop"]["entry_mps"] = .05
        self.assertFalse(paired(rear, four)["comparable"])
        self.assertIsNone(paired(rear, dict(stop=None)))

    def test_plugin_is_only_written_to_a_generated_research_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = root/"scene"
            scene.mkdir()
            private = scene/"world.sdf"
            shared = root/"shared.sdf"
            shared.write_text('<sdf><world><model name="hil_ackermann" /></world></sdf>')
            private.symlink_to(shared)
            with self.assertRaises(ValueError):
                mount(scene, "/test/lib.so", FRONT_TORQUE_NM, True)
            self.assertIsNone(ET.parse(shared).find("world/plugin"))
            private.unlink()
            private.write_text(shared.read_text())
            mount(scene, "/test/lib.so", FRONT_TORQUE_NM, True)
            plugin = ET.parse(private).find("world/plugin")
            self.assertEqual(plugin.findtext("enabled"), "true")
            self.assertEqual(plugin.findtext("command_topic"), "/apple_rl/base/cmd_vel")
            self.assertEqual(plugin.get("filename"), "/test/lib.so")


if __name__ == "__main__":
    unittest.main()
