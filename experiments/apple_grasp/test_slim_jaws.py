import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import yaml

from slim_jaws import JAW_SECTIONS, stage


URDF = "<robot>" + "".join(
    f'<link name="manipulator_finger{i}"><visual/><collision/></link>' for i in (1, 2)
) + "</robot>"
WORLD = '<sdf><world><model name="hil_ackermann">' + "".join(
    f'<link name="manipulator_finger{i}">'
    f'<visual name="manipulator_finger{i}_visual"><geometry/><material><ambient/><diffuse/></material></visual>'
    '<visual name="stem_soft_pad_visual"><geometry/><material><ambient/><diffuse/></material></visual>'
    '<collision name="finger_pad"><geometry/></collision>'
    '<collision name="stem_soft_pad_collision"><geometry/><surface/></collision>'
    '<sensor name="finger_contact"/></link>' for i in (1, 2)
) + "</model></world></sdf>"


class SlimJawsTests(unittest.TestCase):
    def test_private_trial_keeps_model_geometry_in_agreement_and_baseline_untouched(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            base_urdf, base_yaml = root / "vehicle.urdf", root / "arm_moveit.yaml"
            config = {"/**": {"ros__parameters": {"robot_description": URDF.replace("<visual/>", "")}}}
            base_urdf.write_text(URDF)
            base_yaml.write_text(yaml.safe_dump(config))
            scene = root / "scene"
            (scene / "rdk").mkdir(parents=True)
            (scene / "rdk/mission.json").write_text(json.dumps({"can_required_for_motion": False,
                                                                "hpm6750_enabled": False}))
            (scene / "vehicle.urdf").symlink_to(base_urdf)
            (scene / "rdk/arm_moveit.yaml").symlink_to(base_yaml)
            (scene / "world.sdf").write_text(WORLD)
            stage(scene)
            self.assertEqual(base_urdf.read_text(), URDF)
            self.assertEqual(yaml.safe_load(base_yaml.read_text()), config)
            self.assertFalse((scene / "vehicle.urdf").is_symlink())
            self.assertFalse((scene / "rdk/arm_moveit.yaml").is_symlink())
            sdf = ET.parse(scene / "world.sdf")
            urdf = ET.parse(scene / "vehicle.urdf").getroot()
            planned = yaml.safe_load((scene / "rdk/arm_moveit.yaml").read_text())
            self.assertEqual(ET.tostring(urdf, encoding="unicode"),
                             planned["/**"]["ros__parameters"]["robot_description"])
            for index in (1, 2):
                q = f"link[@name='manipulator_finger{index}']"
                s = sdf.find(f".//{q}")
                u = urdf.find(q)
                self.assertIsNotNone(s.find("sensor"))
                for name, size, _, _, _ in JAW_SECTIONS:
                    tag = f"collision[@name='{name}']"
                    shape = s.find(tag)
                    other = u.find(tag)
                    self.assertEqual(shape.findtext("geometry/box/size"), other.find("geometry/box").get("size"))
                    self.assertEqual(shape.findtext("geometry/box/size").split(), [f"{v:.8g}" for v in size])
                    self.assertEqual(shape.findtext("pose").split()[:3], other.find("origin").get("xyz").split())

    def test_rejects_hil_mission(self):
        with tempfile.TemporaryDirectory() as root:
            scene = Path(root)
            (scene / "rdk").mkdir()
            (scene / "rdk/mission.json").write_text(json.dumps({"can_required_for_motion": True,
                                                                "hpm6750_enabled": False}))
            with self.assertRaisesRegex(ValueError, "private software simulation"):
                stage(scene)

    def test_tapered_jaw_uses_one_geometry_and_tcp_for_both_models(self):
        for extension, expected in ((5, .076), (10, .081)):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as root:
                scene = Path(root)
                (scene / "rdk").mkdir()
                (scene / "rdk/mission.json").write_text(json.dumps({"can_required_for_motion": False,
                                                                    "hpm6750_enabled": False}))
                planning_urdf = URDF.replace("</robot>", """
                    <link name="manipulator_tcp"/>
                    <joint name="manipulator_tcp_mount" type="fixed">
                      <parent link="manipulator_gripper_shell"/><child link="manipulator_tcp"/>
                      <origin xyz="0 0 0.071" rpy="0 0 0"/>
                    </joint></robot>""")
                config = {"/**": {"ros__parameters": {"robot_description": planning_urdf}}}
                (scene / "vehicle.urdf").write_text(URDF)
                (scene / "rdk/arm_moveit.yaml").write_text(yaml.safe_dump(config))
                (scene / "world.sdf").write_text(WORLD)

                tool = stage(scene, extension_mm=extension)
                published = ET.parse(scene / "vehicle.urdf").getroot()
                planned = yaml.safe_load((scene / "rdk/arm_moveit.yaml").read_text())
                self.assertEqual(ET.canonicalize(ET.tostring(published), strip_text=True),
                                 ET.canonicalize(planned["/**"]["ros__parameters"]["robot_description"],
                                                 strip_text=True))
                frame = published.find("joint[@name='manipulator_tcp_mount']/origin")
                self.assertEqual(list(map(float, frame.get("xyz").split())), [0., 0., expected])
                self.assertEqual(tool["extension_mm"], extension)
                self.assertAlmostEqual(tool["tcp_in_shell_m"][2], expected)
                sdf = ET.parse(scene / "world.sdf")
                for index in (1, 2):
                    name = f"link[@name='manipulator_finger{index}']"
                    gazebo_finger = sdf.find(f".//{name}")
                    collisions = published.find(name).findall("collision")
                    self.assertEqual(len(collisions), 5)
                    for collision in collisions:
                        staged = gazebo_finger.find(f"collision[@name='{collision.get('name')}']")
                        origin = collision.find("origin")
                        self.assertEqual(staged.findtext("pose").split(),
                                         origin.get("xyz").split() + origin.get("rpy").split())
                        shape = collision.find("geometry")[0]
                        dimension = "size" if shape.tag == "box" else "radius"
                        self.assertEqual(staged.findtext(f"geometry/{shape.tag}/{dimension}"), shape.get(dimension))
                    self.assertIsNotNone(
                        gazebo_finger.find("collision[@name='stem_soft_pad_collision_alt']/surface"))


if __name__ == "__main__":
    unittest.main()
