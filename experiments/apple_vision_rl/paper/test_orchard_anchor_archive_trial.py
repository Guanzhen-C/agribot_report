import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from .orchard_anchor_archive_trial import POLICIES, budget_receipts, order, raw_receipts, timed_snapshot


class ArchiveTests(unittest.TestCase):
    def test_order_is_counterbalanced_for_each_policy(self):
        jobs = list(order())
        self.assertEqual(len(set(jobs)),8)
        for p in POLICIES:
            self.assertEqual([m for b,k,m in jobs if b==1 and k==p],
                             [m for b,k,m in jobs if b==2 and k==p][::-1])

    def test_same_acquisition_produces_identical_array_bytes_and_clock(self):
        from .approach_trial import OPEN_M, snapshot

        camera = np.arange(18,dtype=np.uint8).reshape(2,3,3)
        depth = np.array([[.1,.3,np.nan],[.5,np.inf,0.]],np.float32)
        pos = SimpleNamespace(x=.6,y=.3,z=.9)
        rot = SimpleNamespace(x=0.,y=0.,z=0.,w=1.)
        measured = dict(base_in_world=[1.,2.,3.,0.,0.,0.,1.],base_speed=0.,base_yaw_rate=0.)
        t = 1_010_000_000
        phases = []

        def event(name,**keys):
            phases.append(dict(event=name,**keys))

        def new_rgbd(filter_stamp):
            self.assertFalse(filter_stamp(t-10))
            self.assertTrue(filter_stamp(t))
            return camera,depth,t

        arm = SimpleNamespace(wait_observation=lambda:measured, fresh_wrist=new_rgbd,
            recent_joints=[(t-2_000_000,[0.]*6+[OPEN_M]*2)],
            rgb=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nanosec=10_000_000))),
            fk=lambda s:SimpleNamespace(position=pos,orientation=rot), state=lambda joints:joints,event=event)
        pick = SimpleNamespace(arm=arm,matched_overview=None, overview_frame=lambda msg:(camera.copy(),t),
                               overview_matches=lambda stamp,after: stamp>after)
        with tempfile.TemporaryDirectory() as f:
            root = Path(f)
            observations = []
            for mode in ("deflated","stored"):
                trial = root/mode
                trial.mkdir()
                phases.clear()
                path = trial/"anchor_0.npz"
                timed_snapshot(snapshot,trial,mode)(pick,path,[.6,.3,.9],(t-9,t-9))
                self.assertEqual(len(raw_receipts(trial,phases,mode)),1)
                with self.assertRaises(ValueError):
                    raw_receipts(trial,phases,"stored" if mode=="deflated" else "deflated")
                with np.load(path,allow_pickle=False) as data:
                    observations.append({k:(data[k].dtype,data[k].shape,data[k].tobytes()) for k in data.files})
            self.assertEqual(*observations)

    def test_native_budget_is_derived_and_does_not_admit_negative_slack(self):
        events = [dict(event="native_observation_budget",segment=s,elapsed_s=e,reserve_s=r,slack_s=8-e-r)
                  for s,e,r in ((-1,0,7.2),(0,0,7.2),(1,4.,3.9),(2,6.,2.07))]
        self.assertLess(budget_receipts(events)[-1]["slack_s"],0)
        with self.assertRaises(ValueError):
            budget_receipts([*events[:-1],events[-1]|dict(slack_s=.1)])
        with self.assertRaises(ValueError):
            budget_receipts([*events,dict(event="tolerance_terminal_goal",horizon_ns=8_100_000_000)])


if __name__ == "__main__":
    unittest.main()
