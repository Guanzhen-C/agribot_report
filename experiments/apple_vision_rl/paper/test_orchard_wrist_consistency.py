import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from task_vla_wire import Action
from .orchard_close_phase_adapter import actor_factory
from .orchard_depth_edge_control import gate
from .orchard_wrist_close_channels import replace_wrist
from .orchard_wrist_consistency_fit import batches, border_baseline, boundary_variant
from .orchard_wrist_pair_reissue import camera


class WristConsistencyTests(unittest.TestCase):
    def test_edge_removal_preserves_live_images_and_other_state(self):
        images = np.zeros((3,3,256,256),np.uint8)
        images[1,0,100:127,:6] = 210
        state = np.linspace(0.,1.,30,dtype=np.float32)
        state[26:28] = [-6.5625,.16]
        raw = state.copy()
        baseline = images.copy()
        result, proof = gate(images,state)
        self.assertEqual(proof["columns"],[0,5,162])
        self.assertEqual(result[26:28].tolist(),[0.,0.])
        self.assertTrue(np.array_equal(result[:26],raw[:26]) and np.array_equal(result[28:],raw[28:]))
        self.assertTrue(np.array_equal(images,baseline) and np.array_equal(state,raw))
        self.assertTrue(np.array_equal(result,border_baseline(images,state)))
        images[1,0,120,128] = 211
        self.assertIs(gate(images,state)[0],state)
        images[1,0] = 0
        images[1,0,100:127,248:] = 210
        self.assertTrue(gate(images,state)[1]["edge_only"])

    def test_offline_wrist_substitution_does_not_change_the_overview_or_state(self):
        a,b = [dict(views=np.full((3,3,3,3),i,np.uint8),state=np.full(30,i,np.float32)) for i in (0,1)]
        result,state = replace_wrist(a,b,(1,0,0))
        self.assertTrue((result[0]==1).all() and (result[1]==0).all() and (result[2]==1).all())
        self.assertTrue((state[26:28]==0).all() and (state[:26]==1).all() and (state[28:]==1).all())

    def test_cam_pair_leaves_original_actuation_and_sensor_mount_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"world.sdf"
            node = ('<sdf><world><model name="hil_ackermann"><link name="manipulator_gripper_shell">'
                    '<sensor name="apple_rl_wrist" type="depth"><pose>0 0 0 0 0 0</pose><update_rate>40</update_rate>'
                    '<plugin name="wrist" filename="camera.so"><ros><namespace>/apple_rl</namespace></ros>'
                    '<camera_name>wrist</camera_name><frame_name>wrist_frame</frame_name></plugin></sensor>'
                    '</link></model></world></sdf>')
            path.write_text(node)
            camera(path,(.002,0.,.025))
            link=ET.parse(path).find("world/model/link")
            first,second=link.findall("sensor")
            self.assertEqual(first.findtext("plugin/camera_name"),"wrist")
            self.assertEqual(first.findtext("pose"),"0 0 0 0 0 0")
            self.assertEqual(second.findtext("plugin/camera_name"),"wrist_training_pair")
            self.assertEqual(second.findtext("plugin/ros/namespace"),"/apple_rl")
            pose=list(map(float,second.findtext("pose").split()))
            self.assertTrue(math.isclose(pose[1],.002) and math.isclose(pose[-1],.025))
            self.assertFalse(link.findall("collision"))

    def test_synthetic_feature_stress_is_labeled_and_preserves_kinematics(self):
        before = np.zeros(30,np.float32)
        v = boundary_variant(before,np.random.default_rng(21))
        self.assertGreater(abs(v[26]),6.)
        self.assertGreaterEqual(v[27],25/176.)
        self.assertTrue((v[:26]==0.).all() and (v[28:]==0.).all())
        self.assertTrue((before==0.).all())

    def test_equal_data_sampling_and_rehearsal_covers_native_actions(self):
        actions = list(Action)
        image = np.zeros((3,3,2,2),np.uint8)
        state = np.zeros(30,np.float32)
        data = [dict(x=image,y=image+1,k=state,j=state+1,action=a,tree=i,text="test")
                for i,a in enumerate((Action.ADVANCE,Action.CLOSE))]
        replay = [(np.stack([image]*len(actions)),np.stack([state]*len(actions)),np.array(actions),["test"]*len(actions))]
        a,b = (list(batches(data,replay,18,26)) for _ in range(2))
        self.assertEqual({k for x,s,t,y,info in a for k in y[2:]},set(map(int,actions)))
        self.assertEqual([(s[0].tolist(),y,info) for x,s,t,y,info in a],[(s[0].tolist(),y,info) for x,s,t,y,info in b])
        self.assertEqual(sum(r[-1][-1]=="measured" for r in a),14)

    def test_adapter_routing_does_not_change_the_physical_action_gate(self):
        baseline = SimpleNamespace(metadata={"adapter_sha256":"baseline"})
        adapted = SimpleNamespace(metadata={"adapter_sha256":"adapted"})

        class Parent:
            def __init__(self):
                self.arm = SimpleNamespace(policy=baseline)

            def request_action(self,step,images,state,suffix=""):
                return Action.CLOSE,dict(accepted=False,margin=.05)

        k = actor_factory(lambda:lambda:Parent,{"normal":baseline,"close":adapted},Path("."))()()
        obj = k()
        obj.phase = "at_stem"
        action, log = obj.request_action(2,None,None)
        self.assertEqual(action,Action.CLOSE)
        self.assertEqual(log["active_adapter_sha256"],"adapted")
        self.assertFalse(log["accepted"])
        self.assertIs(obj.arm.policy,baseline)
        obj.phase = "contact"
        _, log = obj.request_action(3,None,None)
        self.assertEqual(log["active_adapter_sha256"],"baseline")


if __name__=="__main__":
    unittest.main()
