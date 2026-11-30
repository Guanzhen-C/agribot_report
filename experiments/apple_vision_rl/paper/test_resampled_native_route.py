import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .. import bounded_native_sampling_wire as wire
from . import resampled_native_route as retry
from .joint_stations import read,save


def denial():
    return (dict(selected=None,count=8,reserve_axes=[6],joint_observation=dict(stamp_ns=10),
                 collision=[dict(rejected="Native candidate exhausts the arm joint reserve")]),
            dict(issued=False,error=retry.NO_ACTION,stamp_ns=10))


class ResampledRouteTest(unittest.TestCase):
    def test_rejects_other_errors_and_already_colliding_state(self):
        a,b=denial()
        error=RuntimeError(retry.NO_ACTION)
        self.assertEqual(retry.watched_refusal(error,a,b),(6,))
        for batch,chunk in ((a|dict(selected=1),b),(a,b|dict(issued=True)),
                            (a,b|dict(stamp_ns=11)),(a|dict(collision=[]),b),
                            (a|dict(kinematic=[dict(rejected="The measured starting state is in collision")]),b)):
            self.assertEqual(retry.watched_refusal(error,batch,chunk),())
        self.assertEqual(retry.watched_refusal(RuntimeError("lost ROS"),a,b),())

    def test_refuses_trading_one_guarded_axis_for_another(self):
        lower=-np.ones(8)
        upper=np.ones(8)
        start=np.array([0,0,0,0,.96,.97,0,0])
        better=start.copy()
        better[4:6]-=.003
        self.assertTrue(retry.inward(SimpleNamespace(samples=np.stack([start,better])),(lower,upper),(5,6)))
        better[5]=.971
        self.assertFalse(retry.inward(SimpleNamespace(samples=np.stack([start,better])),(lower,upper),(5,6)))
        excursion=better.copy()
        excursion[5]=.999
        better[5]=.966
        self.assertFalse(retry.inward(SimpleNamespace(samples=np.stack([start,excursion,better])),(lower,upper),(5,6)))

    def test_once_only_fresh_bank_archives_refusal_without_synthetic_command(self):
        action,retry_clock=[],[]
        def sample(_rgb,_state,_language,count,sigma,**kw):
            self.assertEqual((count,sigma),(6,1.35))
            self.assertGreater(kw["timeout"],0.)
            batch=[object() for _ in range(count)]
            action.extend(batch)
            return batch

        def fake_run(obj,arm,previous,record):
            retry_clock.append(previous)
            ledger=record.with_name(record.stem+"_candidates.json")
            if len(retry_clock)==1:
                a,b=denial()
                save(ledger,a)
                save(record,b)
                record.with_suffix(".npz").touch()
                (record.parent/"panorama_sources/10.npz").touch()
                raise RuntimeError(retry.NO_ACTION)
            images,state,language=np.zeros(1),np.ones(14),"instruction"
            results=[obj.actor(images,state,language) for _ in range(retry.ensemble.CANDIDATES)]
            self.assertEqual(results,action)
            path=SimpleNamespace(samples=np.array([[0,0,0,0,0,.96,0,0],[0,0,0,0,0,.957,0,0]]))
            index,proof=retry.ensemble.select(results,lambda c,native_collision:path)
            self.assertEqual(proof["baseline_frame_ns"],10)
            self.assertEqual(index,0)
            save(ledger,dict(selected=index,count=len(results)))
            save(record,dict(issued=True,finished=True,stamp_ns=11))
            return 11,True

        def stock_select(chunks,compile):
            compile(chunks[0],native_collision=False)
            compile(chunks[0],native_collision=True)
            return 0,{}

        with tempfile.TemporaryDirectory() as folder,patch.object(retry.stop.RouteStopActions,"run_chunk",fake_run), \
                patch.object(retry.ensemble,"select",stock_select):
            path=Path(folder)
            (path/"panorama_sources").mkdir()
            obj=object.__new__(retry.WiderStopActions)
            obj.bounds=(-np.ones(8),np.ones(8))
            obj.actor=SimpleNamespace(bank=sample)
            record=path/"chunk_0000.json"
            self.assertEqual(obj.run_chunk(None,4,record),(11,True))
            self.assertEqual(retry_clock,[4,10])
            receipt=read(path/"resampling/chunk_0000/receipt.json")
            self.assertEqual(receipt["model_samples"],48)
            self.assertTrue(receipt["issued"])
            self.assertFalse(read(path/"resampling/chunk_0000/chunk_0000.json")["issued"])
            retry.require_hashes(receipt["inputs"])

    def test_sampler_options_are_bounded(self):
        self.assertEqual(wire.settings(1,1.),(1,1.))
        self.assertEqual(wire.settings(6,1.35),(6,1.35))
        for options in ((True,1.),(6,1.5),(48,1.35),(0,1.35),(1,1.35),(6,float("nan"))):
            with self.assertRaises(ValueError):
                wire.settings(*options)


if __name__=="__main__":
    unittest.main()
