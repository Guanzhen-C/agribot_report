import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from .orchard_measured_pose_screen import coordinates, from_residual, full_stow
from .orchard_pose_conditioned_capture import MENU, OFFSETS_M, enroll, origin_at
from .orchard_pose_conditioned_evidence import events_between, measured_choice
from .orchard_pose_conditioned_fit import choice, observed, opportunity
from .route_arc_control import ForwardArc


class PoseConditionedTests(unittest.TestCase):
    def test_measured_arc_residual_roundtrip(self):
        source = ForwardArc((3.,2.,-.8),1.65,.21,1.1)
        target = ForwardArc((-3.,.2,1.1),1.65,-.4,1.1)
        expected = dict(remaining_m=.15,lateral_m=.042,heading_rad=-.06,vx=.19,wz_residual=-.13)
        for model in (source,target):
            xy,yaw,vel = from_residual(model,expected)
            measured = coordinates(model,dict(pose=[*xy,.123,*Rotation.from_euler("z",yaw).as_quat()],
                                               measured_twist=vel))
            for key,value in expected.items():
                self.assertAlmostEqual(measured[key],value,places=10)

    def test_common_stow_is_part_of_each_joint_proof(self):
        result = dict(common_direction_ids=[0],whole_nominal={"selected":[0.]},
                      arrival_rechecks=[dict(details=[dict(index=0,action=True,proof=dict(labels=[1]*4))])
                                        for _ in range(4)])
        self.assertTrue(full_stow(result))
        result["arrival_rechecks"][-1]["details"][0]["proof"]["labels"][-1] = 0
        with self.assertRaises(ValueError):
            full_stow(result)
        result["common_direction_ids"] = []
        self.assertFalse(full_stow(result))

    def test_enrollment_deterministic_by_tree_and_layout(self):
        rows = [dict(tree=t,layout=layout,park=[0,0,0],site=f"s{t}",catalogue="catalog",arm_proof="proof",
                     key=f"{t}-reserve{r}",common_stow=[0],usable_views=2,reserve_mm=r,
                     known_probe=t%10==0,status="admitted")
                for layout,base in (("central_leader",10000),("open_v",20000))
                for t in range(base,base+6) for r in (46,60)]
        jobs = enroll(rows)
        self.assertEqual(jobs,enroll(list(reversed(rows))))
        self.assertEqual(Counter(x["fold"] for x in jobs),{"train":4,"calibration":2,"test":4})
        self.assertEqual(len({j["tree"] for j in jobs}),10)
        for j in jobs:
            self.assertNotEqual(j["tree"]%10,0)
            self.assertTrue(j["key"].endswith("60"))
            self.assertEqual({c["advance_m"] for c in j["contexts"]},set(OFFSETS_M))
            self.assertTrue(all(set(c["order"])==set(MENU) for c in j["contexts"]))

    def test_challenge_moves_along_local_tool_axis(self):
        rot = Rotation.from_euler("y",np.pi/2).as_quat()
        start = np.r_[.1,.2,.3,rot]
        goal = origin_at(start,.029)
        np.testing.assert_allclose(goal[:3],[.129,.2,.3],atol=1e-9)
        np.testing.assert_array_equal(goal[3:],start[3:])

    def test_shifted_stay_needs_a_return_leg(self):
        canonical = [0.,0.,0.,0.,0.,0.,1.]
        target = origin_at(canonical,.016).tolist()
        row = dict(canonical=canonical,origin=target,body=canonical,context=dict(advance_m=.016))
        option = dict(goal=target,begin_ns=1_000_000_000,end_ns=6_000_000_000,wall_ns=3_000_000_000,
                      actual_out_tcp=target,return_tcp=canonical,planned_legs=[{}])
        with self.assertRaisesRegex(ValueError,"executed arm-controller"):
            measured_choice("stay",option,row,[],{},(600_000_000,600_000_000))
        option["return_tcp"] = target
        with self.assertRaisesRegex(ValueError,"canonical staging"):
            measured_choice("stay",option,row,[],{},(600_000_000,600_000_000))

    def test_trace_range_includes_execution_boundaries(self):
        e = [dict(event="started",sim_time=1.),dict(event="started",sim_time=1.25),
             dict(event="completed",sim_time=1.4),dict(event="started",sim_time=2.00000001)]
        self.assertEqual(events_between(e,"started",1_000_000_000,2_000_000_000),e[:2])

    def test_masks_and_time_pricing(self):
        rows = [dict(tree=1,trigger="wrong",outcomes={"stay":False,"aimed_plus":True}),
                dict(tree=2,trigger="low",outcomes={}),dict(tree=1,trigger=None,outcomes={})]
        y,m = observed(rows)
        self.assertEqual(m.sum(),2)
        self.assertTrue(m[0,0] and not y[0,0])
        self.assertFalse(m[0,1])
        self.assertEqual(opportunity(rows)["discordant_trees"],[1])
        self.assertEqual(choice([.6,.4,0,0,0,.9],[7.,3.,5.,5.,5.,8.]),"aimed_plus")
        self.assertEqual(choice([.02]*6,[2.]*6),"stop")
        with self.assertRaises(ValueError):
            choice([np.nan]*6,[1.]*6)

    def test_networks_fit_all_six_descriptors(self):
        from . import orchard_pose_conditioned_fit as policy

        rows = [dict(tree=i,features=np.array([float(i),1],dtype=np.float32),
                     outcomes={"stay":i%2==0,"aimed_plus":i%2==1}) for i in range(1,7)]
        with (
            patch.object(policy,"inputs",side_effect=lambda r,_:r["features"]),
            patch.object(policy,"SEEDS",(1,)),
            patch.object(policy,"STEPS",2),
        ):
            trained = policy.fit_networks(rows,"scores_only")
            p = policy.forecast(trained,rows,"scores_only",1.)
        self.assertEqual(p.shape,(6,len(MENU)))
        self.assertTrue(np.all((p>0)&(p<1)))


if __name__=="__main__":
    unittest.main()
