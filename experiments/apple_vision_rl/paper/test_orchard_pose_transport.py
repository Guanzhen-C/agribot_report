import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .orchard_native_direction_pair import METHODS, case_order
from .orchard_occlusion_learning import pairs
from .orchard_pose_transport import straight_legs, transported_parks
from .orchard_wrist_occlusion import fraction_blocked,frame_for_card


class MockAisle:
    config={"resolution":.05}

    def covers_footprint(self,pose,hull):
        x=[point[0]+pose[0] for point in hull]
        return min(x)>-1.70 and max(x)<2.


class OrchardTransportTests(unittest.TestCase):
    def test_transport_preserves_the_body_relative_socket(self):
        donor=dict(socket_in_base=[.48,-.30,.57])
        s=np.array([1.2,2.3,.77])
        p=next(transported_parks(s,[donor]))
        xy=Rotation.from_euler("z",-p[2]).apply([*(s[:2]-p[:2]),0.])
        np.testing.assert_allclose(xy[:2],donor["socket_in_base"][:2])

    def test_both_planned_legs_drive_forward(self):
        f=[[-.18,-.32],[.47,-.32],[.47,.32],[-.18,.32]]
        pose=[0.,0.,0.]
        plan=straight_legs(MockAisle(),f,.045,pose)
        first,last=(plan[k]["selected"]["path"] for k in ("ingress","egress"))
        self.assertEqual(first[-1],last[0])
        self.assertTrue(all(b[0]>a[0] for a,b in zip(first,first[1:])))
        self.assertTrue(all(b[0]>a[0] for a,b in zip(last,last[1:])))

    def test_finite_opaque_mask_cannot_block_from_behind_the_fruit(self):
        eye=np.array([0.,0.,0.])
        center=np.array([.1,0.,0.])
        rays=np.array([[.2,0.,0.],[.2,0.,.03],[.04,0.,0.]])
        rot=frame_for_card(eye,center)
        self.assertAlmostEqual(fraction_blocked(eye,rays,center,rot,(.001,.007,.010)),1./3)

    def test_matched_loss_uses_equal_actions_on_the_same_fruit(self):
        action=dict(angle=[.1,-.2],points=42)
        common=dict(tree=33,site="native_fruit",cases=[action])
        x,y={**common,"intervention":"a"},{**common,"intervention":"b"}
        records,index=pairs([x,y])
        self.assertEqual(len(records),2)
        np.testing.assert_array_equal(index,[[0,1]])
        with self.assertRaises(ValueError):
            pairs([x,y|dict(cases=[action|dict(angle=[.1,-.1])])])

    def test_moving_comparison_orders_are_seeded_and_complete(self):
        options={case_order(tree) for tree in range(40)}
        self.assertEqual(options,{METHODS,METHODS[::-1]})
        self.assertEqual(case_order(52),case_order(52))


if __name__=="__main__":
    unittest.main()
